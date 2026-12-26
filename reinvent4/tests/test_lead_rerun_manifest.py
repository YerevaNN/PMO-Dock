"""The repair list for the truncated lead-validation cells, and the launcher that reads it.

reinvent4/slurm/lead_rerun_truncated.slurm redoes 33 cells that `max_steps` cut short.
It is driven by a hand-carried manifest rather than by a range of grid indices, because
the cells are sparse -- 33 runs over 14 of the 48 arms -- and re-running whole arms would
mean 252 runs to repair 33.

That design buys cheapness at the price of a new failure mode: the manifest names arms by
INDEX, and `--search_range` resolves an index against `expand_hparams()`. Nothing at run
time checks that index 30 is the arm the manifest calls `512/32/99999/0.8/25`. Get it
wrong and the job runs happily, spends its budget, writes a plausible tree -- and repairs
a cell nobody asked about while leaving the truncated one truncated. The directory names
would not give it away either: `exp-N` is a per-date counter, not the grid index
(benchmark/experiment_utils.py:16).

So the index-to-arm mapping is pinned here, against the same expansion the runner uses.
"""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess

import pytest

from benchmark.splits import LEAD_SEEDS, LEAD_VALIDATION_TASKS, is_test_task
from reinvent4.runner_common import SEEDED_MAX_STEPS_SLACK, expand_hparams

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MANIFEST = os.path.join(REPO, "reinvent4", "lead", "rerun_truncated_cells.tsv")
LAUNCHER = os.path.join(REPO, "reinvent4", "slurm", "lead_rerun_truncated.slurm")
BUDGET = 1000
AXES = ("sigma", "batch_size", "distance_threshold", "temperature", "bucket_size")


def _grid_key(cfg: dict) -> tuple:
    """The five grid axes, read back out of an expanded config.

    The same reduction the coverage audit (job 474346) used to key 891 finished runs, so
    a manifest row and a finished run are compared on identical terms.
    """
    flat: dict = {}

    def walk(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key in AXES and not isinstance(value, (dict, list)):
                    flat.setdefault(key, value)
                walk(value)
        elif isinstance(obj, list):
            for value in obj:
                walk(value)

    walk(cfg)
    return tuple(flat.get(axis) for axis in AXES)


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    with open(MANIFEST, encoding="utf-8") as fh:
        body = [line for line in fh if not line.startswith("#")]
    return list(csv.DictReader(body, delimiter="\t"))


@pytest.fixture(scope="module")
def combos() -> list[dict]:
    with open(os.path.join(REPO, "reinvent4", "configs", "lead_m2m.json"), encoding="utf-8") as fh:
        base = json.load(fh)
    return expand_hparams(base, os.path.join(REPO, "reinvent4", "lead", "hparams.yaml"))


def test_every_grid_index_resolves_to_the_arm_the_manifest_names(rows, combos):
    """The load-bearing one. See the module docstring for what a mismatch would do."""
    assert len(combos) == 48, len(combos)
    for row in rows:
        key = _grid_key(combos[int(row["grid_idx"])])
        assert "/".join(str(x) for x in key) == row["arm"], (
            f"grid index {row['grid_idx']} is {key}, manifest calls it {row['arm']}"
        )


def test_every_cell_is_a_lead_validation_task(rows):
    """A redo that reached into the test split would invalidate the leaderboard row as
    surely as the original sweep would have. The launcher sources the shared pair-wise
    guard, but it hands it the UNION of targets and molecules -- a superset. This checks
    the pairs themselves."""
    for row in rows:
        pair = (row["target"], int(row["start_mol"]))
        assert not is_test_task("lead", target=pair[0], seed_mol=pair[1]), pair
        assert pair in LEAD_VALIDATION_TASKS, pair
        assert int(row["seed"]) in LEAD_SEEDS, row["seed"]


def test_no_cell_appears_twice(rows):
    """The same cell was short in more than one sweep job, so the manifest is built by
    de-duplicating. A duplicate here would burn a GPU slot repairing a cell already
    queued in another shard."""
    cells = [(r["grid_idx"], r["target"], r["start_mol"], r["seed"]) for r in rows]
    assert len(set(cells)) == len(cells)


def test_the_starved_corner_is_excluded(rows):
    """sigma=128 / batch_size=32 is reported as measured-infeasible, not repaired: 156
    runs at 342 GPU-hours under the most optimistic extrapolation and 10,523 under the
    realistic one (job 475083). A row from that corner slipping in would put a cell in a
    shard that cannot finish it inside any submittable walltime."""
    for row in rows:
        sigma, batch = row["arm"].split("/")[:2]
        assert not (sigma == "128" and batch == "32"), row["arm"]


def test_the_raised_ceiling_clears_every_cells_requirement(rows, combos):
    """The launcher's slack has to beat the worst extrapolated requirement in the
    manifest, or a repaired cell truncates a second time at a new ceiling."""
    slack = int(
        subprocess.run(
            ["bash", "-c", f'source <(grep "^MAX_STEPS_SLACK=" {LAUNCHER!r}); echo "$MAX_STEPS_SLACK"'],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    )
    assert slack > SEEDED_MAX_STEPS_SLACK, "the override must raise the ceiling, not lower it"
    for row in rows:
        batch_size = combos[int(row["grid_idx"])]["parameters"]["batch_size"]
        ceiling = math.ceil(BUDGET / batch_size) * slack
        assert ceiling > int(row["need_steps"]), (
            f"{row['arm']} {row['target']} m{row['start_mol']} s{row['seed']}: "
            f"needs ~{row['need_steps']} steps, new ceiling is {ceiling}"
        )


def test_the_shards_partition_the_manifest(rows):
    """Run the launcher's OWN selection pipeline for each shard, rather than a Python
    re-implementation of it: an off-by-one in the awk stride would drop a cell from every
    shard and the job would still exit 0."""
    n_shards = int(
        subprocess.run(
            ["bash", "-c", f'source <(grep "^N_SHARDS=" {LAUNCHER!r}); echo "$N_SHARDS"'],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    )
    select = (
        "grep -v '^#' {m} | tail -n +2 | awk -v s={{s}} -v n={n} 'NF && (NR-1)%n==s'"
    ).format(m=MANIFEST, n=n_shards)

    seen: list[str] = []
    sizes: list[int] = []
    for shard in range(n_shards):
        out = subprocess.run(
            ["bash", "-c", select.format(s=shard)], capture_output=True, text=True, check=True
        ).stdout.splitlines()
        assert out, f"shard {shard} got no cells"
        seen += out
        sizes.append(len(out))

    with open(MANIFEST, encoding="utf-8") as fh:
        body = [line.rstrip("\n") for line in fh if not line.startswith("#")][1:]
    expected = [line for line in body if line.strip()]
    assert sorted(seen) == sorted(expected)
    assert len(seen) == len(set(seen)) == len(expected)
    # Balanced to within one cell, or one shard holds the walltime hostage.
    assert max(sizes) - min(sizes) <= 1, sizes


def test_the_manifest_is_sorted_longest_first(rows):
    """The stride only spreads the expensive cells if the list is ordered by cost. A
    manifest re-sorted by arm would pile the four 20,000-step cells into one shard."""
    need = [int(r["need_steps"]) for r in rows]
    assert need == sorted(need, reverse=True)
