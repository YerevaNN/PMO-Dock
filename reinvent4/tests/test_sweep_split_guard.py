"""The sweep launcher must refuse to tune on a held-out task.

Sweeping a TEST target or antitarget silently invalidates that leaderboard row: the
numbers still look exactly like valid numbers, and nothing downstream can tell. Until
2026-12-09 the guard in sweep_array.slurm read

    if [[ -n "${ORACLE_NAME_OVERRIDE:-}" && "$TASK" == "hit" ]]; then

which checked nothing at all for spec, and nothing for either category unless an override
happened to be set. `ORACLE_NAME_OVERRIDE=6nzp_5khw sbatch ... spec` would have swept a
held-out antitarget without a word in the logs.

These tests execute the guard's own Python, extracted from the launcher, so they pin
behaviour rather than wording.
"""
import os
import re
import subprocess
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAUNCHER = os.path.join(PROJECT_ROOT, "reinvent4", "slurm", "sweep_array.slurm")


def _guard_source():
    with open(LAUNCHER, encoding="utf-8") as fh:
        source = fh.read()
    m = re.search(r"<<'PYCHECK'[^\n]*\n(.*?)\nPYCHECK\n", source, re.S)
    assert m, "sweep_array.slurm no longer contains a PYCHECK guard body"
    return m.group(1)


def _run_guard(category, name):
    proc = subprocess.run(
        [sys.executable, "-c", _guard_source(), category, name],
        cwd=PROJECT_ROOT, capture_output=True, text=True,
    )
    return proc


def _code_lines():
    """The launcher's executable lines only.

    Comments are excluded deliberately: the block that fixed this defect *quotes* the
    broken condition so the next reader knows what went wrong, and a naive substring
    search over the whole file would match that quotation and fail forever.
    """
    with open(LAUNCHER, encoding="utf-8") as fh:
        return "\n".join(
            line for line in fh.read().splitlines() if not line.lstrip().startswith("#")
        )


def test_the_guard_runs_unconditionally():
    """The regression itself: neither category nor override may gate the split check."""
    code = _code_lines()
    assert '"$TASK" == "hit"' not in code, (
        "the split check is gated on the category again -- spec would go unchecked"
    )
    guard = re.search(r'^(.*)\n\s*"\$REINVENT_PY" - "\$TASK" "\$ORACLE_NAME" <<', code, re.M)
    assert guard, "the guard no longer invokes REINVENT_PY with category and oracle name"
    assert not guard.group(1).strip().endswith("then"), (
        "the split check sits inside an if-block again; it must run on every submission, "
        "including ones that take the built-in default oracle"
    )


@pytest.mark.parametrize("category,name", [
    ("hit", "parp1"),
    ("hit", "fa7"),
    ("hit", "5ht1b"),
    ("spec", "6nzp_7uyt"),
    ("spec", "6nzp_5ut5"),
])
def test_validation_tasks_are_accepted(category, name):
    proc = _run_guard(category, name)
    assert proc.returncode == 0, f"{category} {name} was refused:\n{proc.stderr}"
    assert "OK" in proc.stdout


@pytest.mark.parametrize("category,name", [
    ("hit", "braf"),
    ("hit", "jak2"),
    ("spec", "6nzp_4l00"),
    ("spec", "6nzp_5khw"),
    ("spec", "6nzp_7uyw"),
])
def test_held_out_test_tasks_are_refused(category, name):
    """This is the case that costs a leaderboard row if it ever passes."""
    proc = _run_guard(category, name)
    assert proc.returncode != 0, (
        f"{category} {name} is a HELD-OUT TEST task and the guard accepted it"
    )
    assert "HELD-OUT TEST" in proc.stderr


@pytest.mark.parametrize("category,name", [
    ("spec", "6nzp_7uytt"),       # typo in the antitarget
    ("spec", "7uyt"),             # missing the target prefix -> splits on nothing
    ("hit", "parp"),              # typo in the target
    ("hit", "6nzp_7uyt"),         # spec name passed to the hit category
    ("lead", "parp1"),            # a category the guard does not handle
])
def test_names_the_splits_do_not_know_are_refused(category, name):
    """A negated check would wave these through; positive membership does not."""
    proc = _run_guard(category, name)
    assert proc.returncode != 0, (
        f"{category} {name!r} is not a known validation task but the guard accepted it"
    )
