"""Every constant the PMO-Dock paper fixes, pinned against the paper.

Source: arXiv:2610.19011. Quotes below are from the paper's own text, read from the
article HTML with the MathML annotations stripped -- see the note on exhaustiveness.

**Why this file exists.** On 2026-12-05 a subagent's text extraction of the paper's HTML
reported that hit and lead dock at "exhaustiveness 11" while this oracle used 1, and that
claim was repeated to the user as a finding that invalidated the hit sweep. It was false.
The HTML renders every number twice -- once as MathML presentation markup, once as a TeX
``<annotation>`` -- so naive tag-stripping turns "exhaustiveness 1" into "11" and
"exhaustiveness 8" into "88". The raw markup reads:

    with low exhaustiveness ( 1</mn
    score computed at exhaustiveness 1
    scores from three independent runs at exhaustiveness 8

and Appendix H.1 is titled "Limited scoring-function precision at exhaustiveness 1",
with Table 1 comparing "Hit rate (ex = 1)" against "Hit rate (ex = 8)".

The oracle was correct all along. These tests exist so that the next person to wonder
gets an answer from the suite in five seconds instead of re-deriving it from a PDF, and
so that a change to any of these constants has to be deliberate.
"""

from __future__ import annotations

import pytest

from benchmark.docking_oracle.docking import (
    ANTITARGET_RECEPTORS,
    DEFAULT_ANTITARGET_DOCK_REPEATS,
    DEFAULT_HIT_EXHAUSTIVENESS,
    DEFAULT_SPEC_EXHAUSTIVENESS,
    default_exhaustiveness,
)
from benchmark.spec_tasks import SPEC_TARGET_RECEPTOR, SPEC_TASK_CONSTRAINTS
from benchmark.splits import (
    HIT_BUDGET,
    HIT_SEEDS,
    LEAD_BUDGET,
    LEAD_SEEDS,
    SPEC_BUDGET,
    SPEC_SEEDS,
)
from benchmark.tasks import HIT_DOCKING_THRESHOLDS, lead_constraints, task_name2constraints


# --------------------------------------------------------------------------- docking
def test_hit_and_lead_dock_at_exhaustiveness_one():
    """'score computed at exhaustiveness 1'. NOT 11 -- see this module's docstring."""
    assert DEFAULT_HIT_EXHAUSTIVENESS == 1
    for target in HIT_DOCKING_THRESHOLDS:
        assert default_exhaustiveness(target) == 1, target


def test_specificity_docks_three_times_at_exhaustiveness_eight():
    """'three independent runs at exhaustiveness 8' -- replication, not higher exhaustiveness.

    The paper chose this deliberately: 3xex8 'produced more stable results than a single
    run with exhaustiveness 16', and is 'much cheaper than three runs at exhaustiveness 16'.
    """
    assert DEFAULT_SPEC_EXHAUSTIVENESS == 8
    assert DEFAULT_ANTITARGET_DOCK_REPEATS == 3
    assert default_exhaustiveness(SPEC_TARGET_RECEPTOR) == 8
    for antitarget in ANTITARGET_RECEPTORS:
        assert default_exhaustiveness(antitarget) == 8, antitarget


# --------------------------------------------------------------------------- budgets
def test_oracle_budgets():
    """B = 3000 for hit and specificity, B = 1000 for lead."""
    assert HIT_BUDGET == 3000
    assert SPEC_BUDGET == 3000
    assert LEAD_BUDGET == 1000


# --------------------------------------------------------------------------- seeds
# ADDED 2026-12-06. This file claimed to pin "every constant the paper fixes", but it had
# no seed-count assertion, and that gap is how reinvent4's hit validation sweep came to
# run three seeds against the paper's ten (jobs 500294/500310/500367/500382). The suite
# passed the whole time. A budget test without a seed test checks half of "B calls x S
# seeds".
def test_seed_counts():
    """Ten seeds for hit, three for lead and specificity.

    Section 2.1: "We run each algorithm with ten random seeds and report the average
    metric." Sections 2.2 and 2.3 say "three random seeds" in the same position.

    Read where the sentence sits: it closes each task's *definition*, beside the oracle
    budget, not the evaluation section. The paper nowhere licenses a smaller seed count
    for tuning -- Appendix I.1 says only that sweeps were "independent ... on every
    validation task" and leaves the per-run protocol to section 2. Appendix E.1's
    |S| = 10 / |S| = 3 restates the same counts for the bootstrap.
    """
    assert HIT_SEEDS == tuple(range(10))
    assert LEAD_SEEDS == (0, 1, 2)
    assert SPEC_SEEDS == (0, 1, 2)


def test_sweep_scripts_default_to_the_paper_seed_count():
    """The grid sweep is a run of the task, so it carries the task's seed count.

    Pinned at the submission layer because that is where it broke: the Python constants
    were right and the `#SBATCH` script's own default was three.
    """
    import pathlib
    import re

    script = pathlib.Path(__file__).resolve().parents[2] / "reinvent4/slurm/sweep_array.slurm"
    text = script.read_text()
    defaults = dict(re.findall(r'^\s*(hit|spec)\)\s+.*SEEDS="([^"]+)"', text, re.M))
    assert defaults, f"no per-task SEEDS default found in {script}"
    assert tuple(int(s) for s in defaults["hit"].split()) == HIT_SEEDS
    assert tuple(int(s) for s in defaults["spec"].split()) == SPEC_SEEDS


# ------------------------------------------------------------------------ thresholds
@pytest.mark.parametrize(
    "target,s_min",
    [("parp1", 10.0), ("fa7", 8.50), ("5ht1b", 8.7845), ("braf", 10.30), ("jak2", 9.10)],
)
def test_per_target_docking_floors(target, s_min):
    """Appendix I.2.1: s_min(PARP1)=10.0, s_min(FA7)=8.50, s_min(5HT1B)=8.7845,
    s_min(BRAF)=10.30, s_min(JAK2)=9.10."""
    assert HIT_DOCKING_THRESHOLDS[target][0] == pytest.approx(s_min)


# ------------------------------------------------------------------- constraint sets
@pytest.mark.parametrize("target", sorted(HIT_DOCKING_THRESHOLDS))
def test_hit_constraints(target):
    """H = 1 iff QED in [0.5, 1.0] and SA in [1.0, 5.0] and s >= s_min."""
    c = task_name2constraints(f"hit.{target}")
    assert c["qed_score"][0] == pytest.approx(0.50)
    assert c["sa_score"] == pytest.approx([1.00, 5.00])
    assert c["docking_score"][0] == pytest.approx(HIT_DOCKING_THRESHOLDS[target][0])


@pytest.mark.parametrize("target", sorted(HIT_DOCKING_THRESHOLDS))
def test_lead_constraints_include_the_docking_floor(target):
    """H = 1 iff QED in [0.6, 1.0] and SA in [1.0, 4.0] and s >= s_min and sim >= 0.6.

    The docking floor is one of FOUR hard constraints, not the free objective. This is
    the distinction that `genetic_chemllama/utils/compute_metrics.py` gets wrong -- its
    lead entries carry similarity, QED and SAS and no docking floor -- and the reason
    `task_name2constraints('lead.sim_06')` is documented as returning tier-only keys.
    Scoring a lead run without the floor reads 89.67% where the truth is 0.00%.
    """
    c = lead_constraints(target, "06")
    assert c["qed_score"] == pytest.approx([0.60, 1.00])
    assert c["sa_score"] == pytest.approx([1.00, 4.00])
    assert c["similarity_score"][0] == pytest.approx(0.60)
    assert c["docking_score"][0] == pytest.approx(HIT_DOCKING_THRESHOLDS[target][0])


def test_spec_constraints():
    """H = 1 iff QED in [0.4, 1.0] and SA in [1.0, 4.0] and s(6NZP) >= s_ref = 10.67.

    Appendix I.2.2: s_ref is the QuickVina score of Deucravacitinib (BMS-986165) against
    TYK2 JH2. Note the QED floor is 0.4 here, against hit's 0.5 and lead's 0.6.
    """
    assert SPEC_TASK_CONSTRAINTS["qed_score"] == pytest.approx([0.40, 1.00])
    assert SPEC_TASK_CONSTRAINTS["sa_score"] == pytest.approx([1.00, 4.00])
    assert SPEC_TASK_CONSTRAINTS["docking_score"][0] == pytest.approx(10.67)
    assert SPEC_TASK_CONSTRAINTS["antitarget_docking_score"][0] == pytest.approx(0.00)


def test_spec_target_and_antitargets():
    """6NZP (TYK2 JH2) on target; five off-target pockets."""
    assert SPEC_TARGET_RECEPTOR == "6nzp"
    assert ANTITARGET_RECEPTORS == frozenset({"7uyt", "4l00", "5ut5", "5khw", "7uyw"})


# ----------------------------------------------------------------------- the metrics
def test_lead_metric_is_top_one():
    """'The reported score is the highest docking score among generated molecules that
    satisfy every constraint in H' -- a max, so k = 1."""
    import inspect

    from benchmark.metrics.task_metrics import metric_lead_topk_mean

    assert inspect.signature(metric_lead_topk_mean).parameters["k"].default == 1


def test_spec_metric_k_is_ten_and_this_is_a_known_tension():
    """Pins k=10, which the repo declares to be the leaderboard convention.

    `task_metrics.py` states: "Paper / leaderboard reporting uses k=10 (mean top-10
    margin) with oracle budget B=3000." The paper's section 2.3 formal objective is a
    MAX over the budget of L(x)H(x), i.e. top-1, while its Figure 19 plots "mean top-10
    specificity score (delta)".

    So the formal objective and the reported statistic differ, and the repo follows the
    reported statistic. This test does not assert which is right -- it fixes the current
    behaviour so that a change is deliberate and reviewed, because this constant alone
    decides every specificity number that reaches the leaderboard.
    """
    import inspect

    from benchmark.metrics.task_metrics import metric_spec_margin_topk_mean

    assert inspect.signature(metric_spec_margin_topk_mean).parameters["k"].default == 10
