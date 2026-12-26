"""The frozen hit/spec configuration, and the guards on the tools that chose it.

The configuration below is frozen on *absence* of evidence on **all three** axes. It was
re-confirmed on 2026-12-09 from the completed hit validation sweep (`426193` parp1,
`426194` fa7, `426195` 5ht1b -- 360 runs, 12 combinations x 3 targets x seeds 0-9, budget
3000), analysed as job `428498`. A blocked ANOVA on log hit rate over 30 blocks found
nothing significant: `sigma` F=0.48 p=0.618, `batch_size` F=3.49 p=0.0625, `bucket_size`
F=0.93 p=0.336. See `reports/2026-12-08-yerevann-port/07-hit-sweep-at-ten-seeds.md`.

**The values did not change; their justification did.** An earlier 3-seed sweep
(`500294`+`500310`, `500367`, `500382` -- 108 runs) found `batch_size` the one supported
axis, F=4.73 p=0.032, worth 1.041x *for 32 over 64*, and that is why 32 is in FROZEN. At
ten seeds the effect reversed sign (1.019x for 64) and lost significance. 32 is kept
because nothing distinguishes it from 64 and churning a leaderboard-gating config has a
cost -- not because it is better. If you are tempted to flip this to 64 on the new point
estimate, re-read that sentence: that is the same move, in the other direction, on weaker
evidence.

These tests exist because the configuration drifted from the table once already: the
shipped configs carried `batch_size: 64` while `BEST_HPARAMS.md` named 32, so a Phase 2
launched that day would have produced leaderboard rows at a configuration the table did
not name. The point is not that these values are optimal -- none of the three is claimed
to be -- but that the file and the table say the same thing, and that changing either is
deliberate.
"""

from __future__ import annotations

import json
import os

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# (sigma, batch_size, bucket_size) as frozen. See the module docstring for provenance.
FROZEN = {"sigma": 128, "batch_size": 32, "bucket_size": 3000}


def _load(name: str) -> dict:
    with open(os.path.join(PROJECT_ROOT, "reinvent4", "configs", name), encoding="utf-8") as fh:
        return json.load(fh)


@pytest.mark.parametrize("name", ["hit.json", "spec.json"])
def test_shipped_config_matches_the_frozen_selection(name):
    """spec inherits hit's configuration -- a cost decision, not a sweep.

    Recorded in `reports/2026-12-04-arubani-port/07-validation-to-leaderboard.md`. Spec's
    own validation antitargets (`7uyt`, `5ut5`) were never swept, because at 14.7x hit's
    per-call cost a 12-combination spec sweep costs more than the entire Phase 2. Since
    2026-12-09 spec inherits a *default* rather than a selection -- hit has no measured
    optimum to pass on. If that is ever revisited, this test changes with it.
    """
    cfg = _load(name)
    stage = (cfg.get("stage") or [{}])[0]

    assert cfg["parameters"]["batch_size"] == FROZEN["batch_size"]
    assert (cfg.get("learning_strategy") or stage.get("learning_strategy"))["sigma"] == FROZEN["sigma"]

    df = cfg.get("diversity_filter") or stage.get("diversity_filter") or {}
    assert df.get("bucket_size") == FROZEN["bucket_size"]


@pytest.mark.parametrize("name", ["hit.json", "spec.json"])
def test_bucket_size_is_at_least_the_budget_so_the_filter_stays_inert(name):
    """bucket_size 3000 == the hit/spec budget, so the Murcko bucket can never fill.

    This is the *reason* the null on `bucket_size` is safe to act on: at 3000 the
    diversity filter is inert by construction, so freezing it costs nothing even though
    the sweep could not distinguish it from 25. A value below the budget would make the
    filter live again and silently reintroduce the hazard the first sweep was blind to.
    """
    from benchmark.splits import HIT_BUDGET, SPEC_BUDGET

    cfg = _load(name)
    stage = (cfg.get("stage") or [{}])[0]
    df = cfg.get("diversity_filter") or stage.get("diversity_filter") or {}
    budget = HIT_BUDGET if name == "hit.json" else SPEC_BUDGET
    assert df.get("bucket_size") >= budget


def test_selection_tool_refuses_a_held_out_target():
    """`select_hit_config.py` must refuse `braf`/`jak2` rather than warn.

    Selecting a configuration on a held-out target leaks the test set, and the leak would
    be invisible in the output -- the table would simply have a fourth column.
    """
    import subprocess
    import sys

    from benchmark.splits import HIT_TEST_TARGETS

    for target in HIT_TEST_TARGETS:
        proc = subprocess.run(
            [sys.executable, "reinvent4/tools/select_hit_config.py", "--target", target, "/tmp"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 2, f"{target}: expected refusal, got {proc.returncode}"
        assert "HELD-OUT TEST target" in proc.stderr, proc.stderr


def test_anova_tool_refuses_a_held_out_target():
    import subprocess
    import sys

    from benchmark.splits import HIT_TEST_TARGETS

    for target in HIT_TEST_TARGETS:
        proc = subprocess.run(
            [sys.executable, "reinvent4/tools/anova_hit_sweep.py", "--target", target, "/tmp"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 2, f"{target}: expected refusal, got {proc.returncode}"
        assert "not a hit validation target" in proc.stderr, proc.stderr


# --------------------------------------------------------------------------------------
# Added 2026-12-09. Both Phase 2 launchers carried
# `p2_assert_frozen_config "$CONFIG" 128 32 25` while the configs held bucket_size 3000,
# so every Phase 2 job would have aborted at its own guard, seconds in, with a message
# accusing the config of being wrong. The tests above pin the configs to FROZEN and the
# launchers assert the same thing at runtime -- but nothing checked that the two agreed,
# which is how a stale literal survived four days and two machines.
#
# This greps the launchers rather than running them: the assertion's arguments are
# positional shell words, and reading them is exactly what a reviewer would do.
LAUNCHERS = (
    "phase2_hit.slurm",
    "phase2_spec.slurm",
    "validate_spec.slurm",
)


@pytest.mark.parametrize("name", LAUNCHERS)
def test_launcher_asserts_the_frozen_configuration(name):
    """The frozen row, the configs and every launcher's guard must say one thing."""
    import re

    path = os.path.join(PROJECT_ROOT, "reinvent4", "slurm", name)
    if not os.path.exists(path):
        pytest.skip(f"{name} is not present")
    with open(path, encoding="utf-8") as fh:
        source = fh.read()

    calls = re.findall(
        r'^\s*p2_assert_frozen_config\s+"\$CONFIG"\s+(\S+)\s+(\S+)\s+(\S+)\s*$',
        source,
        re.M,
    )
    assert calls, f"{name} never calls p2_assert_frozen_config -- it could run any configuration"

    for sigma, batch, bucket in calls:
        got = {"sigma": sigma, "batch_size": batch, "bucket_size": bucket}
        for key, want in FROZEN.items():
            if got[key] == "-":
                continue  # the launcher deliberately leaves this field unpinned
            assert got[key] == str(want), (
                f"{name} asserts {key}={got[key]}, but BEST_HPARAMS.md and "
                f"reinvent4/configs/ say {want}. A Phase 2 job would abort at this guard."
            )
