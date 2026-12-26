"""A run must spend its whole oracle budget, and a run that does not must say so.

Job 500401 screened the six lead validation tasks at budget 1000 and **every run stopped
early**: 164, 194, 320, 409, 517 and 543 oracle calls against the 1000 the benchmark
specifies -- 16% to 54%, varying 3.3x between tasks. All six exited 0. Nothing in the
runner, the logs or `history.csv` said anything was wrong; the files simply had fewer rows
than they should.

The cause is `max_steps`, which `set_budget` sets to
``ceil(budget / batch_size) * MAX_STEPS_SLACK``. That is a safety net against an agent
collapsing onto cached molecules, and at slack 20 it is generous for a de-novo generator
-- the 108 runs of the hit validation sweep all reached 3000 calls inside it. Mol2Mol is
different in kind: it samples analogues of ONE start molecule, so it revisits the same
molecules constantly, and a cached molecule costs a *step* without costing *budget*. The
net became the binding constraint.

**Why this mattered more than a short run.** `temperature` and `distance_threshold` are
two of the lead grid's five axes, and both change exactly how often the generator repeats
itself. So the effective budget would have varied *with the hyperparameters being
compared*, and the sweep would have measured a confound tracking its own independent
variable. The metric is "best docking among constraint-passers", which rises
monotonically with the number of calls -- an arm with 543 calls beats an arm with 164 on
budget alone.

These tests fix both halves: the slack large enough that the measured worst case fits, and
the check that refuses to call a short run successful.
"""

from __future__ import annotations

import math
import os
import tempfile

import pytest

from reinvent4.runner_common import (
    MAX_STEPS_SLACK,
    SEEDED_MAX_STEPS_SLACK,
    check_budget_spent,
    set_budget,
)

# Unique molecules per sampled batch, measured per task on job 500401 at batch_size 32,
# temperature 0.8, distance_threshold 100 -- the most duplication-prone corner of the grid.
MEASURED_UNIQUE_PER_STEP = {
    "parp1 mol 0": 543 / 640,
    "parp1 mol 1": 194 / 640,
    "fa7 mol 0": 409 / 640,
    "fa7 mol 1": 517 / 640,
    "5ht1b mol 0": 320 / 640,
    "5ht1b mol 1": 164 / 640,
}


def _config(batch_size: int = 32) -> dict:
    return {
        "parameters": {"batch_size": batch_size},
        "stage": [
            {
                "max_steps": 1_000_000,
                "scoring": {"component": [{"PMODock": {"endpoint": [{"params": {}}]}}]},
            }
        ],
    }


def test_default_slack_is_what_the_hit_sweep_ran_under():
    cfg = _config(batch_size=32)
    set_budget(cfg, 3000)
    assert cfg["stage"][-1]["max_steps"] == math.ceil(3000 / 32) * MAX_STEPS_SLACK
    for endpoint in cfg["stage"][0]["scoring"]["component"][0]["PMODock"]["endpoint"]:
        assert endpoint["params"]["budget"] == 3000


@pytest.mark.parametrize("task,rate", sorted(MEASURED_UNIQUE_PER_STEP.items()))
def test_seeded_slack_covers_every_measured_lead_task(task, rate):
    """The ceiling must not bind before 1000 calls on any task job 500401 measured."""
    cfg = _config(batch_size=32)
    set_budget(cfg, 1000, steps_slack=SEEDED_MAX_STEPS_SLACK)
    steps_available = cfg["stage"][-1]["max_steps"]
    steps_needed = 1000 / rate
    assert steps_available > steps_needed, (
        f"{task}: {steps_available} steps available, {steps_needed:.0f} needed at the "
        f"measured {rate:.3f} unique molecules per step"
    )


def test_the_old_default_would_have_failed_every_one_of_them():
    """A regression test is only worth having if it fails on the bug it describes."""
    cfg = _config(batch_size=32)
    set_budget(cfg, 1000)  # the old behaviour: default slack
    assert cfg["stage"][-1]["max_steps"] == 640
    for task, rate in MEASURED_UNIQUE_PER_STEP.items():
        assert 640 < 1000 / rate, f"{task} would have completed; the measurement is wrong"


def test_check_budget_spent_is_silent_on_a_full_run():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "history.csv")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("smiles,score\n" + "".join(f"C,{i}\n" for i in range(1000)))
        assert check_budget_spent(path, 1000) is None


def test_check_budget_spent_complains_about_a_short_run():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "history.csv")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("smiles,score\n" + "".join(f"C,{i}\n" for i in range(164)))
        complaint = check_budget_spent(path, 1000)
        assert complaint is not None
        assert "164 oracle calls" in complaint
        assert "expected 1000" in complaint
        assert "16%" in complaint


def test_check_budget_spent_complains_about_a_missing_history():
    assert "missing" in (check_budget_spent("/nonexistent/history.csv", 1000) or "")


def test_lead_runner_asks_for_both_slacks_and_checks_the_budget():
    """The constants exist only if the lead runner actually passes them.

    Both, since 2026-12-08: `--generator reinvent` is de novo and takes the default
    slack, while mol2mol and libinvent are seeded and take the larger one. This is a
    source grep and cannot tell which generator gets which -- test_lead_reinvent_
    generator.py drives the runner and asserts the resulting `max_steps` for each.
    """
    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "reinvent_lead_runner.py",
    )
    with open(path, encoding="utf-8") as fh:
        source = fh.read()
    assert "SEEDED_MAX_STEPS_SLACK" in source
    assert "MAX_STEPS_SLACK" in source
    assert "check_budget_spent" in source
