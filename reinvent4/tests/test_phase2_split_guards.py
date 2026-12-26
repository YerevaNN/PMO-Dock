"""Phase 2 must refuse validation tasks, and the sweeps must refuse test tasks.

All three Phase 2 scripts were written documenting `--array=0-4`, one array index per
target or antitarget pair. For every category that range spans the *validation* tasks
the configuration was tuned on:

    hit   0-2 = parp1, fa7, 5ht1b   (test: braf, jak2)
    lead  mols 0,1 of parp1/fa7/5ht1b (test: mol 2 of those, all of braf and jak2)
    spec  0-1 = 7uyt, 5ut5          (test: 4l00, 5khw, 7uyw)

Reporting a tuned-on task as a test number is a leak that leaves no trace in the output
-- the results table simply has more columns than it should. So the guard is a refusal at
job start, and these tests check the refusal rather than the documentation.

The two directions are deliberately mirrored: `p2_assert_test_task` refuses anything that
is not held out, the sweep scripts refuse anything that is. Between them a run cannot
land on the wrong side of the split without a job exiting non-zero.
"""

from __future__ import annotations

import os
import subprocess

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COMMON = os.path.join(PROJECT_ROOT, "reinvent4", "slurm", "_phase2_common.sh")


def _guard(*args: str) -> subprocess.CompletedProcess:
    """Run p2_assert_test_task with the repo's python, outside SLURM."""
    script = f'''
set -euo pipefail
PROJECT_ROOT={PROJECT_ROOT!r}
export PYTHONPATH="$PROJECT_ROOT"
REINVENT_PY="$(command -v python3)"
source {COMMON!r}
p2_assert_test_task {" ".join(repr(a) for a in args)}
'''
    return subprocess.run(
        ["bash", "-c", script], cwd=PROJECT_ROOT, capture_output=True, text=True
    )


@pytest.mark.parametrize("target", ["braf", "jak2"])
def test_hit_guard_accepts_held_out_targets(target):
    proc = _guard("hit", "--target", target)
    assert proc.returncode == 0, proc.stderr
    assert "held-out test task" in proc.stdout


@pytest.mark.parametrize("target", ["parp1", "fa7", "5ht1b"])
def test_hit_guard_refuses_validation_targets(target):
    proc = _guard("hit", "--target", target)
    assert proc.returncode != 0, f"{target} was accepted; it is a tuning target"
    assert "VALIDATION" in proc.stderr


@pytest.mark.parametrize("antitarget", ["4l00", "5khw", "7uyw"])
def test_spec_guard_accepts_held_out_antitargets(antitarget):
    assert _guard("spec", "--antitarget", antitarget).returncode == 0


@pytest.mark.parametrize("antitarget", ["7uyt", "5ut5"])
def test_spec_guard_refuses_validation_antitargets(antitarget):
    proc = _guard("spec", "--antitarget", antitarget)
    assert proc.returncode != 0, f"{antitarget} was accepted; it is a tuning antitarget"
    assert "VALIDATION" in proc.stderr


def test_lead_guard_is_keyed_on_the_pair_not_the_target():
    """The trap this benchmark sets: parp1 is a validation TARGET but parp1 mol 2 is a
    held-out TASK. A guard keyed on the target alone gets both of these wrong."""
    assert _guard("lead", "--target", "parp1", "--seed-mols", "2").returncode == 0
    assert _guard("lead", "--target", "braf", "--seed-mols", "0 1 2").returncode == 0

    refused = _guard("lead", "--target", "parp1", "--seed-mols", "0 1")
    assert refused.returncode != 0
    assert "VALIDATION" in refused.stderr


def test_lead_guard_refuses_a_mixed_batch():
    """mol 2 is held out and mols 0,1 are not; the whole invocation must be refused."""
    proc = _guard("lead", "--target", "fa7", "--seed-mols", "0 1 2")
    assert proc.returncode != 0
    assert "fa7 mol 0" in proc.stderr and "fa7 mol 1" in proc.stderr
    assert "fa7 mol 2" not in proc.stderr


@pytest.mark.parametrize(
    "script,documented",
    [
        ("phase2_hit.slurm", "--array=3-4"),
        ("phase2_spec.slurm", "--array=2-4"),
    ],
)
def test_phase2_scripts_document_only_held_out_array_indices(script, documented):
    """The usage line is what a person copies, so it has to be the correct range."""
    with open(os.path.join(PROJECT_ROOT, "reinvent4", "slurm", script), encoding="utf-8") as fh:
        text = fh.read()
    assert documented in text
    assert f"sbatch --array=0-4 reinvent4/slurm/{script}" not in text


def test_lead_phase2_runs_delta_06_only():
    """0.4 is appendix F.3's transfer study and goes in no leaderboard column."""
    path = os.path.join(PROJECT_ROOT, "reinvent4", "slurm", "phase2_lead_reinvent.slurm")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    assert 'SIM_THRESHOLDS="${SIM_THRESHOLDS:-0.6}"' in text
    assert "0.4 0.6" not in text
