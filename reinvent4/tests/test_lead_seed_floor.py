"""The alternative docking floor, and the guarantee that it stays alternative.

`score_run` grew a `floor` argument so the lead grid can be scored against the seed's own
docking score instead of the hit-derived per-target floor. The benchmark metric is the
hit floor and nothing else; the whole risk of adding a second rule is that the two get
confused in a later report. The first test here is therefore the important one: the
default behaviour must be bit-for-bit what it was before the argument existed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from benchmark.splits import LEAD_TEST_TASKS, LEAD_VALIDATION_TASKS  # noqa: E402
from benchmark.tasks import lead_constraints  # noqa: E402
from reinvent4.tools.analyze_lead_screen import FLOOR_HIT, FLOOR_SEED, score_run  # noqa: E402

TOOL = os.path.join(REPO, "reinvent4", "tools", "score_lead_floors.py")


def _run_dir(root, *, task, seed=0, rows, shard=0):
    target, idx = task
    d = os.path.join(root, f"shard-{shard}-{shard}", "x", "exp-0", "sim_thr-0.6",
                     f"start_mol_idx-{idx}", target, f"seed-{seed}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as fh:
        json.dump({"learning_strategy": {"sigma": 128}, "parameters": {"batch_size": 32},
                   "diversity_filter": {"bucket_size": 1000}}, fh)
    lines = ["oracle_calls,smiles,scaffold,reward,raw_vina,qed,raw_sa,"
             "aggregated_reward,raw_similarity"]
    for i, (smi, vina, qed, sa, sim) in enumerate(rows, 1):
        lines.append(f"{i},{smi},{smi},0.1,{vina},{qed},{sa},0.1,{sim}")
    with open(os.path.join(d, "history.csv"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return os.path.join(d, "history.csv")


def _between_floors(task):
    """A docking score above the seed's own but below the target's hit floor."""
    from benchmark.actives_loader import lead_seed_ds

    target, idx = task
    hit_floor = lead_constraints(target, "06")["docking_score"][0]
    seed = float(lead_seed_ds(target, idx))
    assert seed < hit_floor, f"{target}-{idx}: seed already clears the hit floor"
    return seed, hit_floor, (seed + hit_floor) / 2.0


def test_the_default_floor_is_still_the_benchmarks(tmp_path):
    """Adding the argument must not have changed one existing number.

    Every caller -- select_lead_config, score_lead_phase2, analyze_lead_screen -- calls
    score_run positionally. If the default moved, the leaderboard numbers would move with
    it and nothing would say so.
    """
    pytest.importorskip("pandas")
    task = ("fa7", 0)
    assert task in set(LEAD_VALIDATION_TASKS)
    _seed, _floor, mid = _between_floors(task)
    h = _run_dir(str(tmp_path / "t"), task=task,
                 rows=[("CCN", mid, 0.8, 2.5, 0.9), ("CCC", 1.0, 0.8, 2.5, 0.1)])
    assert score_run(h, *task) == score_run(h, *task, floor=FLOOR_HIT)


def test_a_molecule_between_the_two_floors_separates_them(tmp_path):
    """The whole point of the diagnostic, on one molecule.

    `fa7`-0's seed docks at 6.40 and its hit floor is 8.50, so a molecule in between has
    improved on the seed and still fails the benchmark. It must count under one rule and
    not the other, or the second rule is measuring nothing new.
    """
    pytest.importorskip("pandas")
    task = ("fa7", 0)
    seed, _floor, mid = _between_floors(task)
    h = _run_dir(str(tmp_path / "t"), task=task, rows=[("CCN", mid, 0.8, 2.5, 0.9)])

    score_hit, fb_hit, n_hit, _ = score_run(h, *task, floor=FLOOR_HIT)
    score_seed, fb_seed, n_seed, _ = score_run(h, *task, floor=FLOOR_SEED)

    assert (fb_hit, n_hit) == (True, 0)
    assert score_hit == pytest.approx(seed), "the hit floor must fall back to the seed"
    assert (fb_seed, n_seed) == (False, 1)
    assert score_seed == pytest.approx(mid)


def test_the_seed_floor_is_per_task_not_a_single_number(tmp_path):
    """Each (target, molecule) pair has its own seed, so each has its own floor.

    `parp1`-0's seed docks higher than `fa7`-0's. One pooled floor would quietly pass
    molecules on the harder task and fail them on the easier one.
    """
    pytest.importorskip("pandas")
    from benchmark.actives_loader import lead_seed_ds

    easy, hard = ("fa7", 0), ("parp1", 0)
    ds_easy, ds_hard = float(lead_seed_ds(*easy)), float(lead_seed_ds(*hard))
    assert ds_easy < ds_hard
    mid = (ds_easy + ds_hard) / 2.0

    h_easy = _run_dir(str(tmp_path / "a"), task=easy, rows=[("CCN", mid, 0.8, 2.5, 0.9)])
    h_hard = _run_dir(str(tmp_path / "b"), task=hard, rows=[("CCN", mid, 0.8, 2.5, 0.9)])

    assert score_run(h_easy, *easy, floor=FLOOR_SEED)[2] == 1
    assert score_run(h_hard, *hard, floor=FLOOR_SEED)[2] == 0


def test_the_seed_floor_relaxes_docking_only(tmp_path):
    """QED, SA and the similarity floor are untouched.

    A diagnostic that quietly relaxed similarity too would report the lead family as
    solved, since similarity is the constraint that actually fails.
    """
    pytest.importorskip("pandas")
    task = ("fa7", 0)
    _seed, _floor, mid = _between_floors(task)
    h = _run_dir(str(tmp_path / "t"), task=task, rows=[
        ("CCN", mid, 0.8, 2.5, 0.1),     # over the seed floor, nowhere near similar
        ("CCC", mid, 0.1, 2.5, 0.9),     # over the seed floor, fails QED
        ("CCO", mid, 0.8, 9.0, 0.9),     # over the seed floor, fails SA
    ])
    _score, fallback, n_pass, _rows = score_run(h, *task, floor=FLOOR_SEED)
    assert (fallback, n_pass) == (True, 0)


def test_an_unknown_floor_is_refused():
    """A typo must not silently fall through to the benchmark rule."""
    with pytest.raises(ValueError, match="floor must be"):
        score_run("/nonexistent/history.csv", "fa7", 0, floor="hit_floor")


def test_the_two_floor_tool_refuses_a_held_out_task(tmp_path):
    """Same guard as every other tool in this family: the split is BY PAIR."""
    pytest.importorskip("rdkit")
    pytest.importorskip("pandas")
    held_out = LEAD_TEST_TASKS[0]
    assert held_out not in set(LEAD_VALIDATION_TASKS)
    root = str(tmp_path / "t")
    _run_dir(root, task=held_out, rows=[("CCN", 9.0, 0.8, 2.5, 0.2)])
    r = subprocess.run(
        [sys.executable, TOOL, "--roots", os.path.join(root, "shard-*"), "--budget", "1"],
        cwd=REPO, capture_output=True, text=True, timeout=600,
    )
    assert r.returncode == 2
    assert "NOT lead validation tasks" in r.stderr


# --- the fallback comparison ------------------------------------------------------
#
# The paper says the seed's score is reported when the best constrained score is "worse
# than" the seed's. `score_run` read that as `best < seed_ds`, so an exact tie counted as
# a win. `strict=True` reads it as "not HIGHER than", so a tie falls back. These pin the
# one property that makes the flag safe to add: it moves no score.


def test_strict_changes_the_fallback_flag_but_never_the_score(tmp_path):
    """A tie reports the seed's number under both rules -- only the bookkeeping moves.

    This is what makes `strict` safe to turn on in a report that cites older numbers:
    the mean cannot shift, only the count of runs that are honestly described as
    'found nothing better'.
    """
    pytest.importorskip("pandas")
    from benchmark.actives_loader import lead_seed_ds

    task = ("fa7", 0)
    seed = float(lead_seed_ds(*task))
    # One molecule that is NOT the lead, satisfying QED/SA/similarity, docking exactly
    # equal to the seed's.
    h = _run_dir(str(tmp_path / "tie"), task=task,
                 rows=[("CCN", seed, 0.8, 2.5, 0.9)])

    loose = score_run(h, *task, floor=FLOOR_SEED)
    tight = score_run(h, *task, floor=FLOOR_SEED, strict=True)

    assert loose[0] == tight[0] == pytest.approx(seed), "a tie must report the seed's score"
    assert loose[1] is False, "the loose rule counts a tie as a win"
    assert tight[1] is True, "the strict rule counts a tie as a fallback"


def test_strict_alone_defuses_the_lead_as_its_own_passer(tmp_path):
    """The seed floor's artefact, caught without needing to recognise the lead's SMILES.

    Under `floor="seed"` the lead sits in the passer set at exactly the floor: its
    docking score IS the floor and its self-similarity is 1.0. `exclude_lead` removes it
    by matching its SMILES, which fails if the model spells it in a form `lead_forms`
    does not generate. `strict` catches the same artefact by arithmetic instead, so the
    two guards do not share a failure mode.
    """
    pytest.importorskip("pandas")
    from benchmark.actives_loader import lead_seed_ds, lead_seed_smiles

    task = ("fa7", 0)
    seed = float(lead_seed_ds(*task))
    lead = lead_seed_smiles(*task)
    h = _run_dir(str(tmp_path / "lead"), task=task,
                 rows=[(lead, seed, 0.8, 2.5, 1.0), ("CCC", 1.0, 0.8, 2.5, 0.1)])

    assert score_run(h, *task, floor=FLOOR_SEED)[1] is False, (
        "without a guard the resampled lead reads as a successful optimisation")
    assert score_run(h, *task, floor=FLOOR_SEED, strict=True)[1] is True
    assert score_run(h, *task, floor=FLOOR_SEED, exclude_lead=True)[1] is True


def test_strict_still_reports_a_genuine_improvement(tmp_path):
    """The guard must not swallow the result it exists to protect."""
    pytest.importorskip("pandas")
    from benchmark.actives_loader import lead_seed_ds

    task = ("fa7", 0)
    seed = float(lead_seed_ds(*task))
    h = _run_dir(str(tmp_path / "win"), task=task,
                 rows=[("CCN", seed + 1.5, 0.8, 2.5, 0.9)])

    score, fb, n_pass, _ = score_run(h, *task, floor=FLOOR_SEED, strict=True)
    assert fb is False and score == pytest.approx(seed + 1.5) and n_pass == 1


def test_strict_defaults_off_so_recorded_numbers_are_untouched(tmp_path):
    """Same guarantee the floor argument carries: the default path is the old path."""
    pytest.importorskip("pandas")
    task = ("fa7", 0)
    _seed, _floor, mid = _between_floors(task)
    h = _run_dir(str(tmp_path / "d"), task=task,
                 rows=[("CCN", mid, 0.8, 2.5, 0.9), ("CCC", 1.0, 0.8, 2.5, 0.1)])
    assert score_run(h, *task) == score_run(h, *task, strict=False)
