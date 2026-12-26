"""Guards on `reinvent4/tools/score_phase2.py`, the tool that turns Phase 2 trees into
the numbers a leaderboard row is made of.

Only two things about this tool can go wrong in a way the output would not reveal, and
both are tested here:

1. **Scoring the wrong side of the split.** A table that mixed validation and test tasks
   would look exactly like a correct one -- it would simply have more columns. This is
   the error `benchmark/splits.py` exists to make impossible, and the tool must refuse
   rather than warn.
2. **Scoring a truncated run.** `metric_hit_rate` divides by the BUDGET, not by the rows
   present, so a half-written history scores as a low hit rate rather than as missing
   data. The tool must not emit a mean that quietly includes one.

The arithmetic itself is not re-tested here: it comes from
`benchmark/metrics/task_metrics.py` through the same `constraints_for()` the rest of the
repo uses, and duplicating those thresholds in a test is the mistake that file's
docstring warns about.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join("reinvent4", "tools", "score_phase2.py")


def _run(root, category, split, budget=3000, extra=()):
    return subprocess.run(
        [sys.executable, TOOL, "--category", category, "--split", split,
         "--root", str(root), "--budget", str(budget), *extra],
        cwd=PROJECT_ROOT, capture_output=True, text=True,
    )


def _history(path, rows, *, spec=False):
    """A minimal history.csv with the columns verify_phase0.HISTORY_TO_METRIC renames."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = ["smiles", "raw_vina", "qed", "raw_sa"] + (["raw_vina_antitarget"] if spec else [])
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(",".join(cols) + "\n")
        for i in range(rows):
            vals = ["C", "5.0", "0.7", "3.0"] + (["1.0"] if spec else [])
            fh.write(",".join(vals) + "\n")


@pytest.mark.parametrize(
    "category,split,shard",
    [
        ("hit", "test", "parp1"),        # a hit VALIDATION target
        ("hit", "validation", "braf"),   # a hit TEST target
        ("spec", "test", "6nzp_7uyt"),   # a spec VALIDATION antitarget
        ("spec", "validation", "6nzp_4l00"),  # a spec TEST antitarget
    ],
)
def test_refuses_the_wrong_side_of_the_split(tmp_path, category, split, shard):
    _history(tmp_path / shard / "seed-0" / "history.csv", 3, spec=(category == "spec"))
    proc = _run(tmp_path, category, split, budget=3)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "REFUSING" in proc.stderr, proc.stderr
    assert shard in proc.stderr


def test_refuses_a_name_it_does_not_recognise(tmp_path):
    """A typo must not pass. The check is positive membership, not `not is_test_task`."""
    _history(tmp_path / "braf2" / "seed-0" / "history.csv", 3)
    proc = _run(tmp_path, "hit", "test", budget=3)
    assert proc.returncode == 2, proc.stdout
    assert "REFUSING" in proc.stderr


def test_a_short_history_is_excluded_and_fails_the_run(tmp_path):
    """The budget is the denominator, so a short run is wrong data, not less data."""
    _history(tmp_path / "braf" / "seed-0" / "history.csv", 3)
    _history(tmp_path / "braf" / "seed-1" / "history.csv", 2)  # short
    proc = _run(tmp_path, "hit", "test", budget=3)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "2 rows (expected 3)" in proc.stderr
    assert "NOT a leaderboard row" in proc.stderr
    # the full run is still reported, but as one seed, not two
    assert "braf" in proc.stdout


def test_a_complete_test_tree_scores_without_complaint(tmp_path):
    for seed in (0, 1):
        _history(tmp_path / "braf" / f"seed-{seed}" / "history.csv", 3)
    proc = _run(tmp_path, "hit", "test", budget=3)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "hit test" in proc.stdout
    assert "braf" in proc.stdout


def test_spec_uses_the_margin_metric_not_a_hit_rate(tmp_path):
    """Spec reports a top-10 margin; a spec tree must never print a hit rate."""
    for seed in (0, 1, 2):
        _history(tmp_path / "6nzp_4l00" / f"seed-{seed}" / "history.csv", 3, spec=True)
    proc = _run(tmp_path, "spec", "test", budget=3)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "top-10 margin" in proc.stdout
    assert "hit rate" not in proc.stdout
    # raw_vina 5.0 - raw_vina_antitarget 1.0 = 4.0 for every row
    assert "4.000" in proc.stdout
