"""The PMO-Dock validation / test split — the one thing no experiment may get wrong.

Source: the PMO-Dock paper, arXiv:2610.19011. The split is drawn in its Figure 1 and
enumerated by the columns of its test leaderboard (Figure 2,
``evaluation_performance_table.png``), which name all fourteen test tasks explicitly:

    Hit braf | Hit jak2
    Lead 5ht1b seed2 | Lead braf seed0 | Lead braf seed1 | Lead braf seed2 |
    Lead fa7 seed2 | Lead jak2 seed0 | Lead jak2 seed1 | Lead jak2 seed2 |
    Lead parp1 seed2
    Spec 6nzp 4l00 | Spec 6nzp 5khw | Spec 6nzp 7uyw

25 tasks in all: 5 hit + 15 lead (5 targets x 3 seed molecules) + 5 spec, of which 14
are test and 11 are validation.

**Why this file exists.** The protocol separates development from evaluation:

    "validation tasks are used for hyperparameter tuning, and test tasks are held out
     for final evaluation and are not used during development."

and selection is explicitly a *mean over validation tasks*, not over one task:

    "For a validation task, each configuration is scored by its mean performance on the
     other validation tasks in the same category, and the configuration with the highest
     mean is selected. That configuration is then used for every test task in the
     category. Test scores are not used in the selection."

Nothing in this repo encoded any of that. `reports/2026-10-30-reinvent4-integration/
04-experiment-plan.md` planned its "Phase 2 headline runs" as hit over **five** proteins
x 10 seeds, which would have evaluated on three validation tasks and reported them as
test numbers. That is the mistake this module exists to make impossible.
"""

from __future__ import annotations

import sys

# ---- hit ---------------------------------------------------------------------------
HIT_VALIDATION_TARGETS = ("parp1", "fa7", "5ht1b")
HIT_TEST_TARGETS = ("braf", "jak2")

# ---- lead --------------------------------------------------------------------------
# A lead task is a (target, seed-molecule index) pair. The split is NOT by target: seed
# molecule 2 of every validation target is held out, and all three seeds of braf and
# jak2 are held out.
LEAD_VALIDATION_TASKS = (
    ("parp1", 0), ("parp1", 1),
    ("fa7", 0), ("fa7", 1),
    ("5ht1b", 0), ("5ht1b", 1),
)
LEAD_TEST_TASKS = (
    ("parp1", 2), ("fa7", 2), ("5ht1b", 2),
    ("braf", 0), ("braf", 1), ("braf", 2),
    ("jak2", 0), ("jak2", 1), ("jak2", 2),
)

# ---- spec --------------------------------------------------------------------------
# All spec tasks dock against 6nzp (TYK2 JH2); the task is which antitarget is penalised.
SPEC_VALIDATION_ANTITARGETS = ("7uyt", "5ut5")
SPEC_TEST_ANTITARGETS = ("4l00", "5khw", "7uyw")

# ---- evaluation protocol -----------------------------------------------------------
# Budgets and seed counts, from the paper's task definitions (sections 2.1-2.3).
HIT_BUDGET = 3000
LEAD_BUDGET = 1000
SPEC_BUDGET = 3000

# RENAMED 2026-12-06 from HIT_TEST_SEEDS / LEAD_TEST_SEEDS / SPEC_TEST_SEEDS, because the
# old names caused a real protocol error. The paper fixes the seed count in the TASK
# DEFINITION, not in the evaluation protocol: section 2.1 ends "We run each algorithm with
# ten random seeds and report the average metric", and sections 2.2 and 2.3 say three. It
# never says a sweep may use fewer. The `_TEST_` infix implied these bound test runs only,
# so reinvent4's hit validation sweep defaulted to three seeds (jobs 500294/500310/500367/
# 500382, 108 runs) and selected a configuration on a statistic the leaderboard will not
# use. Appendix E.1's |S|=10 / |S|=3 is the same number restated for the bootstrap, not a
# separate test-only rule.
HIT_SEEDS = tuple(range(10))   # "We run each algorithm with ten random seeds"
LEAD_SEEDS = (0, 1, 2)         # "three random seeds" (section 2.2)
SPEC_SEEDS = (0, 1, 2)         # "three random seeds" (section 2.3)

# The similarity threshold of the headline lead tasks. The paper also studies delta=0.4,
# but only as a transfer/sensitivity study (Appendix F.3, which reports that settings
# tuned at 0.4 do NOT reliably transfer to 0.6) -- it is not the leaderboard setting.
LEAD_SIM_THRESHOLD = 0.6


def is_test_task(category: str, *, target: str | None = None, seed_mol: int | None = None,
                 antitarget: str | None = None) -> bool:
    """True if this task is held out for final evaluation.

    Raises on an unknown category rather than returning False, so a typo cannot silently
    mark a test task as safe to tune on.
    """
    cat = category.lower()
    if cat == "hit":
        return target in HIT_TEST_TARGETS
    if cat == "lead":
        return (target, seed_mol) in LEAD_TEST_TASKS
    if cat == "spec":
        return antitarget in SPEC_TEST_ANTITARGETS
    raise ValueError(f"unknown task category {category!r}; expected hit, lead or spec")


# ---- per-task defaults -------------------------------------------------------------
# Every launcher in this repo used to carry the seed list and the budget as hand-written
# literals, and each copy was a chance to get them wrong. One did: reinvent4's hit
# validation sweep ran three seeds against the paper's ten (jobs 500294/500310/500367/
# 500382). `genetic_chemllama/slurm/run_genetic_vllm.slurm` carried a third variant --
# five seeds starting at 1, and a 3000-call budget for every category including lead,
# whose budget is 1000. Launchers ask for these instead of restating them.

_CATEGORY_DEFAULTS = {
    "hit": (HIT_SEEDS, HIT_BUDGET),
    "lead": (LEAD_SEEDS, LEAD_BUDGET),
    "spec": (SPEC_SEEDS, SPEC_BUDGET),
}


def task_category(task_name: str) -> str:
    """``'hit.parp1'`` -> ``'hit'``. Raises on anything that is not a task name.

    Task names are built as ``<category>.<rest>`` throughout the repo: ``hit.braf``,
    ``lead.jak2_06_0``, ``spec.6nzp_7uyt``. Raising on an unknown prefix is the point --
    a launcher that mistypes a category must not silently fall back to a default.
    """
    if not isinstance(task_name, str) or "." not in task_name:
        raise ValueError(f"not a task name: {task_name!r} (expected '<category>.<rest>')")
    cat = task_name.split(".", 1)[0].strip().lower()
    if cat not in _CATEGORY_DEFAULTS:
        raise ValueError(f"unknown task category {cat!r} in {task_name!r}; expected hit, lead or spec")
    return cat


def task_seeds(task_name: str) -> tuple[int, ...]:
    """The random seeds the paper fixes for this task's category."""
    return _CATEGORY_DEFAULTS[task_category(task_name)][0]


def task_budget(task_name: str) -> int:
    """The oracle-call budget the paper fixes for this task's category."""
    return _CATEGORY_DEFAULTS[task_category(task_name)][1]


def _main(argv: list[str]) -> int:
    """``python -m benchmark.splits seeds hit.parp1`` -> ``0 1 2 3 4 5 6 7 8 9``.

    A CLI exists so shell launchers can read these values instead of restating them.
    Output is bare and space-separated, ready for ``SEEDS="$(...)"``. Errors go to
    stderr with a non-zero exit, so a launcher under ``set -e`` stops rather than
    running with a wrong seed count.
    """
    if len(argv) != 2 or argv[0] not in ("seeds", "budget"):
        print("usage: python -m benchmark.splits {seeds|budget} <task_name>", file=sys.stderr)
        return 2
    what, task_name = argv
    try:
        if what == "seeds":
            print(" ".join(str(s) for s in task_seeds(task_name)))
        else:
            print(task_budget(task_name))
    except ValueError as exc:
        print(f"benchmark.splits: {exc}", file=sys.stderr)
        return 1
    return 0


__all__ = [
    "HIT_VALIDATION_TARGETS", "HIT_TEST_TARGETS",
    "LEAD_VALIDATION_TASKS", "LEAD_TEST_TASKS",
    "SPEC_VALIDATION_ANTITARGETS", "SPEC_TEST_ANTITARGETS",
    "HIT_BUDGET", "LEAD_BUDGET", "SPEC_BUDGET",
    "HIT_SEEDS", "LEAD_SEEDS", "SPEC_SEEDS",
    "LEAD_SIM_THRESHOLD", "is_test_task",
    "task_category", "task_seeds", "task_budget",
]


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
