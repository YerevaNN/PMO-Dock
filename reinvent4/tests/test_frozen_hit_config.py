"""The frozen hit/spec configuration, and the guards on the tools that chose it.

The configuration below was selected on 2026-12-05 from the three hit validation
sweeps (`500294`+`500310` parp1, `500367` fa7, `500382` 5ht1b -- 108 runs, 12
combinations x 3 targets x 3 seeds, budget 3000). A blocked ANOVA on log hit rate found
`batch_size` the only axis with support (F=4.73, p=0.032), worth 1.041x; `sigma`
(p=0.741) and `bucket_size` (p=0.411) were null.

These tests exist because the configuration drifted from the table once already: the
shipped configs carried `batch_size: 64` while `BEST_HPARAMS.md` named 32, so a Phase 2
launched that day would have produced leaderboard rows at a configuration the table did
not name. The point is not that these values are optimal -- two of the three are
explicitly chosen on *absence* of evidence -- but that the file and the table say the
same thing, and that changing either is deliberate.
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
    """spec inherits hit's configuration -- a decision recorded in report 07, not a sweep.

    Spec's own validation antitargets (`7uyt`, `5ut5`) were never swept, because at 14.7x
    hit's per-call cost a 12-combination spec sweep costs more than the entire Phase 2.
    If that is ever revisited, this test changes with it.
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
    filter live again and silently reintroduce the hazard job 500292 was blind to.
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
