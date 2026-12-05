"""The validation/test split is a protocol commitment, so it gets tests.

These pin the split against the PMO-Dock paper (arXiv:2610.19011) so that a later edit
cannot quietly move a task across the line. The counts are the paper's own: 25 tasks,
of which the leaderboard reports fourteen (two hit, nine lead, three specificity) --
"For every non-aggregate test block (two hit, nine lead, three specificity)".
"""

from __future__ import annotations

import pytest

from benchmark.splits import (
    HIT_TEST_SEEDS,
    HIT_TEST_TARGETS,
    HIT_VALIDATION_TARGETS,
    LEAD_SIM_THRESHOLD,
    LEAD_TEST_TASKS,
    LEAD_VALIDATION_TASKS,
    SPEC_TEST_ANTITARGETS,
    SPEC_VALIDATION_ANTITARGETS,
    is_test_task,
)
from benchmark.tasks import HIT_DOCKING_THRESHOLDS


def test_block_sizes_match_the_paper():
    """'two hit, nine lead, three specificity' -- fourteen test blocks."""
    assert len(HIT_TEST_TARGETS) == 2
    assert len(LEAD_TEST_TASKS) == 9
    assert len(SPEC_TEST_ANTITARGETS) == 3
    assert len(HIT_TEST_TARGETS) + len(LEAD_TEST_TASKS) + len(SPEC_TEST_ANTITARGETS) == 14


def test_twenty_five_tasks_in_total():
    """5 hit + 15 lead + 5 spec, every one on exactly one side of the split."""
    assert len(HIT_VALIDATION_TARGETS) + len(HIT_TEST_TARGETS) == 5
    assert len(LEAD_VALIDATION_TASKS) + len(LEAD_TEST_TASKS) == 15
    assert len(SPEC_VALIDATION_ANTITARGETS) + len(SPEC_TEST_ANTITARGETS) == 5


@pytest.mark.parametrize(
    "val,test",
    [
        (HIT_VALIDATION_TARGETS, HIT_TEST_TARGETS),
        (LEAD_VALIDATION_TASKS, LEAD_TEST_TASKS),
        (SPEC_VALIDATION_ANTITARGETS, SPEC_TEST_ANTITARGETS),
    ],
)
def test_no_task_is_both_validation_and_test(val, test):
    """The whole point of a held-out split."""
    assert not (set(val) & set(test))


def test_hit_split_covers_exactly_the_five_benchmark_targets():
    """The split may not invent a target or drop one."""
    assert set(HIT_VALIDATION_TARGETS) | set(HIT_TEST_TARGETS) == set(HIT_DOCKING_THRESHOLDS)


def test_lead_split_uses_three_seed_molecules_per_target():
    every = set(LEAD_VALIDATION_TASKS) | set(LEAD_TEST_TASKS)
    for target in HIT_DOCKING_THRESHOLDS:
        assert {m for t, m in every if t == target} == {0, 1, 2}, target


def test_lead_test_set_is_seed2_everywhere_plus_all_of_braf_and_jak2():
    """The split is by (target, seed molecule), not by target -- the easy thing to get wrong."""
    assert ("parp1", 2) in LEAD_TEST_TASKS and ("parp1", 0) not in LEAD_TEST_TASKS
    for seed_mol in (0, 1, 2):
        assert ("braf", seed_mol) in LEAD_TEST_TASKS
        assert ("jak2", seed_mol) in LEAD_TEST_TASKS


def test_hit_test_runs_ten_seeds():
    """'We run each algorithm with ten random seeds' -- 0..9 inclusive."""
    assert HIT_TEST_SEEDS == tuple(range(10))


def test_lead_headline_threshold_is_point_six():
    """delta=0.4 is a sensitivity study in Appendix F.3, not the leaderboard setting."""
    assert LEAD_SIM_THRESHOLD == 0.6


def test_is_test_task_agrees_with_the_tables():
    assert is_test_task("hit", target="braf")
    assert not is_test_task("hit", target="parp1")
    assert is_test_task("lead", target="parp1", seed_mol=2)
    assert not is_test_task("lead", target="parp1", seed_mol=0)
    assert is_test_task("spec", antitarget="4l00")
    assert not is_test_task("spec", antitarget="7uyt")


def test_is_test_task_rejects_an_unknown_category():
    """A typo must raise, never return False -- that would mark a test task tunable."""
    with pytest.raises(ValueError):
        is_test_task("hits", target="braf")
