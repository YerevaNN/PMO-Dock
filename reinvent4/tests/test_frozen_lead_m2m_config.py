"""The frozen Phase 2 Mol2Mol lead configuration: config, launcher and table must agree.

Frozen 2026-12-19 from the complete 48-combination grid (jobs `453185` + `461750` +
`461916`, 864 runs at budget 1000), scored by job `463949` under the rule the user
specified that day: top-1 docking among molecules satisfying QED [0.60, 1.00], SA
[1.00, 4.00] and similarity >= 0.60, with the seed's docking score as a floor.

**None of these five values is claimed to be optimal.** Seventeen of the 48 arms tie
with this one at one standard error, and the ranking moves a mean of 12.6 places of 48
if the similarity constraint is dropped from the filter. `sigma=512` is pinned on
FEASIBILITY -- at `sigma=128` / `batch_size=32` the budget fails in 59.7 % of runs
against 3.2 % at `sigma=512` -- not on score, where it is null. `temperature=1.0` is the
one level that is best under both scoring rules. See
`reports/2026-12-08-yerevann-port/29-the-qed-sa-top1-metric.md` and BEST_HPARAMS.md
note para-pilcrow.

The point of this file is the same as `test_frozen_hit_config.py`'s: the config, the
launcher's runtime guard and `BEST_HPARAMS.md` must say ONE thing, and changing any of
them must be deliberate. That trio drifted apart once already on the hit row, which is
why that file exists.
"""

from __future__ import annotations

import json
import os
import re

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CONFIG_NAME = "lead_m2m_frozen.json"
LAUNCHER = "phase2_lead_m2m.slurm"

# The frozen row. See the module docstring for provenance.
FROZEN = {
    "sigma": 512,
    "batch_size": 32,
    "distance_threshold": 99999,
    "temperature": 1.0,
    "bucket_size": 1000,
}


def _config() -> dict:
    path = os.path.join(PROJECT_ROOT, "reinvent4", "configs", CONFIG_NAME)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _launcher_source() -> str:
    path = os.path.join(PROJECT_ROOT, "reinvent4", "slurm", LAUNCHER)
    if not os.path.exists(path):
        pytest.skip(f"{LAUNCHER} is not present")
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def test_config_holds_every_frozen_axis():
    """All five axes, read where `run_staged_learning` actually reads them."""
    cfg = _config()
    got = {
        "sigma": cfg["learning_strategy"]["sigma"],
        "batch_size": cfg["parameters"]["batch_size"],
        "distance_threshold": cfg["parameters"]["distance_threshold"],
        "temperature": cfg["parameters"]["temperature"],
        "bucket_size": cfg["diversity_filter"]["bucket_size"],
    }
    assert got == FROZEN, (
        f"reinvent4/configs/{CONFIG_NAME} drifts from the frozen Mol2Mol lead row. "
        f"config has {got}, BEST_HPARAMS.md says {FROZEN}."
    )


def test_config_is_not_the_sweep_base():
    """The frozen file must be its own file, not an edit of the grid's base config.

    `lead_m2m.json` is what `lead_sweep_array.slurm` starts from and overwrites per
    combination. Freezing by editing it in place would make the 864-run grid
    irreproducible from the repo.
    """
    base_path = os.path.join(PROJECT_ROOT, "reinvent4", "configs", "lead_m2m.json")
    with open(base_path, encoding="utf-8") as fh:
        base = json.load(fh)
    assert base["learning_strategy"]["sigma"] == 128, (
        "lead_m2m.json is the sweep base and must keep its shipped defaults; "
        "the frozen pick belongs in lead_m2m_frozen.json."
    )


def test_launcher_defaults_to_the_frozen_config():
    source = _launcher_source()
    assert f"reinvent4/configs/{CONFIG_NAME}" in source, (
        f"{LAUNCHER} does not default CONFIG to {CONFIG_NAME}; a Phase 2 job could run "
        "the sweep base and mint a leaderboard row at unfrozen settings."
    )


def test_launcher_guard_pins_sigma_batch_and_bucket():
    """`p2_assert_frozen_config`'s three positional arguments, read as a reviewer would.

    The arguments are `${LEAD_SIGMA:-512}` style, so the DEFAULT is what the regex takes:
    that is the value a plain submission asserts.
    """
    source = _launcher_source()
    calls = re.findall(
        r"^\s*p2_assert_frozen_config\s+\"\$CONFIG\"\s+(\S+)\s+(\S+)\s+(\S+)\s*$",
        source,
        re.M,
    )
    assert calls, f"{LAUNCHER} never calls p2_assert_frozen_config -- it could run anything"
    for sigma, batch, bucket in calls:
        got = {}
        for key, word in (("sigma", sigma), ("batch_size", batch), ("bucket_size", bucket)):
            m = re.fullmatch(r'"?\$\{[A-Z_]+:-([^}]+)\}"?', word) or re.fullmatch(r'"?([^"]+)"?', word)
            got[key] = m.group(1)
            assert got[key] != "-", (
                f"{LAUNCHER} leaves {key} unpinned. The lead row is frozen; '-' was only "
                "correct while it was pending."
            )
            assert got[key] == str(FROZEN[key]), (
                f"{LAUNCHER} asserts {key}={got[key]}, but BEST_HPARAMS.md and "
                f"reinvent4/configs/{CONFIG_NAME} say {FROZEN[key]}. A Phase 2 job would "
                "abort at this guard."
            )


def test_launcher_also_pins_distance_threshold_and_temperature():
    """`p2_assert_frozen_config` knows only three axes; the grid froze five.

    The launcher carries its own inline check for the other two. Without it, two of the
    five frozen axes would be unguarded at runtime.
    """
    source = _launcher_source()
    for key in ("distance_threshold", "temperature"):
        assert key in source, (
            f"{LAUNCHER} does not mention {key}, so that frozen axis is unguarded at "
            "runtime even though BEST_HPARAMS.md pins it."
        )
    assert re.search(r'\$\{LEAD_DIST:-99999\}', source), (
        f"{LAUNCHER} does not assert distance_threshold=99999"
    )
    assert re.search(r'\$\{LEAD_TEMP:-1\.0\}', source), (
        f"{LAUNCHER} does not assert temperature=1.0"
    )


def test_best_hparams_row_names_every_frozen_axis():
    """The table a reader cites must carry the same five values as the config."""
    path = os.path.join(PROJECT_ROOT, "BEST_HPARAMS.md")
    with open(path, encoding="utf-8") as fh:
        rows = [ln for ln in fh if ln.startswith("| REINVENT4 | Lead") and "Mol2Mol" in ln]
    assert len(rows) == 1, (
        "BEST_HPARAMS.md should carry exactly one REINVENT4 lead Mol2Mol row; "
        f"found {len(rows)}."
    )
    row = rows[0]
    for key, want in FROZEN.items():
        token = f"`{key}={want}`"
        assert token in row, f"BEST_HPARAMS.md's Mol2Mol lead row does not name {token}: {row!r}"


def test_phase2_lead_m2m_still_refuses_without_the_frozen_flag():
    """Freezing the row must not have removed the guard itself."""
    source = _launcher_source()
    assert 'PHASE2_LEAD_CONFIG_FROZEN:-0}" != "1"' in source, (
        f"{LAUNCHER} no longer refuses to start without PHASE2_LEAD_CONFIG_FROZEN=1"
    )
