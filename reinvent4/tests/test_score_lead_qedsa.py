"""`score_lead_qedsa.py`: the filter it applies, and the leak guard that protects it.

This file scores the rule the user specified on 2026-12-19 -- top-1 docking among
molecules satisfying QED, SA and similarity, with the per-target hit DOCKING floor
deliberately dropped and the seed's own docking score as a floor. Two things about it
can go wrong silently and are pinned here.

1. THE FILTER. The thresholds must come from `benchmark.tasks.lead_constraints` by
   SELECTING keys, never by restating a number. A restated 0.60 would drift the day the
   benchmark's own constraint moves, and the drift would show up as a better score. The
   tests below assert the selected sets rather than the values, and separately that
   `docking_score` is absent -- the whole point of the rule -- while QED, SA and
   similarity are present.

2. THE GUARD. This file was written for validation sweeps, and on 2026-12-19 it was
   pointed at a Phase 2 root as well (job 464226). Without `--require-test-split` it
   will happily average a validation task into a held-out number. That flag is the
   mirror of `score_lead_phase2.py`'s guard and must refuse, not warn.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(PROJECT_ROOT, "reinvent4", "tools", "score_lead_qedsa.py")

sys.path.insert(0, PROJECT_ROOT)


def _mod():
    import importlib
    return importlib.import_module("reinvent4.tools.score_lead_qedsa")


def test_the_docking_floor_is_absent_and_the_other_three_are_present():
    """The rule is defined by what it drops. If the floor comes back, 53 % of runs
    revert to reporting their seed and the number silently becomes the benchmark's."""
    m = _mod()
    assert "docking_score" not in m.KEEP_SIM
    assert set(m.KEEP_SIM) == {"qed_score", "sa_score", "similarity_score"}
    assert set(m.KEEP_BASE) == {"qed_score", "sa_score"}


def test_every_kept_key_exists_in_the_benchmarks_own_constraints():
    """Selection, not restatement: each kept key must be a real key of the constraint
    dict for every lead target, or the filter silently drops a constraint."""
    from benchmark.splits import LEAD_TEST_TASKS, LEAD_VALIDATION_TASKS
    from reinvent4.tools.verify_phase0 import constraints_for

    m = _mod()
    targets = {t for t, _ in LEAD_VALIDATION_TASKS} | {t for t, _ in LEAD_TEST_TASKS}
    for target in sorted(targets):
        full = constraints_for("lead.sim_06", target)
        for key in m.KEEP_SIM:
            assert key in full, f"{target}: {key} is not a lead constraint"
        assert "docking_score" in full, (
            f"{target}: the benchmark rule has no docking floor to drop -- this file's "
            "whole premise has changed"
        )


def test_the_similarity_floor_is_the_benchmarks_not_a_literal():
    """`sim(top1)` is claimed to be >= 0.60 by construction. That claim is only true if
    the number comes from the benchmark; pin that the two agree."""
    from benchmark.splits import LEAD_SIM_THRESHOLD
    from reinvent4.tools.verify_phase0 import constraints_for

    lo, _hi = constraints_for("lead.sim_06", "parp1")["similarity_score"]
    assert float(lo) == pytest.approx(float(LEAD_SIM_THRESHOLD))


def test_grid_key_reads_all_five_axes_from_the_config():
    m = _mod()
    cfg = {
        "learning_strategy": {"sigma": 512},
        "parameters": {"batch_size": 32, "distance_threshold": 99999, "temperature": 1.0},
        "diversity_filter": {"bucket_size": 1000},
    }
    assert m.grid_key(cfg) == (512, 32, 99999, 1.0, 1000)
    assert len(m.AXES) == 5


def test_a_missing_axis_is_none_rather_than_a_default():
    """A config that does not carry an axis must not be silently pooled with one that
    does -- `main` drops such runs, which only works if `grid_key` reports None."""
    m = _mod()
    assert m.grid_key({"parameters": {"batch_size": 32}})[0] is None


def _run(*args):
    env = dict(os.environ)
    env["PYTHONPATH"] = PROJECT_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, TOOL, *args], capture_output=True, text=True,
                          env=env, cwd=PROJECT_ROOT)


def _fake_run(tmp_path, target, start_idx, seed):
    """A minimal run directory the tool's RUN_RE and config reader will accept."""
    import json

    d = (tmp_path / f"start_mol_idx-{start_idx}" / target / f"seed-{seed}")
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({
        "learning_strategy": {"sigma": 512},
        "parameters": {"batch_size": 32, "distance_threshold": 99999, "temperature": 1.0},
        "diversity_filter": {"bucket_size": 1000},
    }))
    (d / "history.csv").write_text(
        "oracle_calls,smiles,scaffold,reward,raw_vina,qed,raw_sa,"
        "aggregated_reward,raw_similarity\n"
        "1,CCO,,0.5,9.9,0.80,2.0,0.5,0.95\n"
    )
    return d


def test_require_test_split_refuses_a_validation_task(tmp_path):
    """`parp1` mol 0 is a VALIDATION task. Scoring it as a held-out number is exactly
    the leak benchmark/splits.py exists to prevent, so this must exit nonzero and name
    the offender -- not warn and carry on."""
    _fake_run(tmp_path, "parp1", 0, 0)
    out = _run("--roots", str(tmp_path), "--require-test-split")
    assert out.returncode == 2, out.stdout + out.stderr
    assert "parp1 mol 0" in out.stderr
    assert "REFUSING" in out.stderr


def test_require_test_split_accepts_a_test_task(tmp_path):
    """The mirror: `parp1` mol 2 IS held out. The guard keys on the (target, molecule)
    pair, so a target-level check would get this backwards."""
    from benchmark.splits import LEAD_TEST_TASKS, LEAD_VALIDATION_TASKS

    assert ("parp1", 2) in LEAD_TEST_TASKS
    assert ("parp1", 0) in LEAD_VALIDATION_TASKS

    _fake_run(tmp_path, "parp1", 2, 0)
    out = _run("--roots", str(tmp_path), "--require-test-split", "--by-task")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "REFUSING" not in out.stderr


def test_without_the_flag_a_validation_task_is_scored(tmp_path):
    """The guard is opt-in because this tool's first job is the validation grid. Pin
    that, so nobody 'fixes' the default and silently empties the grid table."""
    _fake_run(tmp_path, "parp1", 0, 0)
    out = _run("--roots", str(tmp_path))
    assert out.returncode == 0, out.stdout + out.stderr


def test_by_task_prints_a_row_per_task_and_the_mean_over_tasks(tmp_path):
    _fake_run(tmp_path, "parp1", 2, 0)
    _fake_run(tmp_path, "braf", 0, 0)
    # --budget 1: the fixture writes one row, and the summary line averages only runs
    # that spent their budget. A short run must not be averaged into a held-out number.
    out = _run("--roots", str(tmp_path), "--budget", "1", "--by-task", "--require-test-split")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "per task" in out.stdout
    assert "mean over the 2 task(s)" in out.stdout


def test_a_short_run_is_counted_but_never_averaged(tmp_path):
    """The fixture's one-row history is short against budget 1000. It must appear in
    `short` and be absent from the mean -- scoring a truncated run as if it had spent
    its budget is how 162 budget-short grid runs would have quietly become results."""
    _fake_run(tmp_path, "braf", 0, 0)
    out = _run("--roots", str(tmp_path), "--budget", "1000", "--by-task",
               "--require-test-split")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "mean over the" not in out.stdout


def test_one_configuration_is_told_that_centred_is_meaningless(tmp_path):
    """With a single config the centring subtracts the arm's own task mean, so the
    column is identically zero. Printing +0.000 without saying why invites it being
    read as 'this arm is exactly average'."""
    _fake_run(tmp_path, "braf", 0, 0)
    out = _run("--roots", str(tmp_path), "--require-test-split")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "identically zero" in out.stdout


def test_seed_qualifies_agrees_with_the_constraint_table():
    """`seed_qualifies` is what marks a task's fallback as invalid in the by-task table.
    It must read the same constraint dict the scorer filters on, not a copy."""
    from benchmark.lead_seed_vs_constraints import (FILTER_KEYS, seed_properties,
                                                    seed_qualifies)
    from benchmark.splits import LEAD_TEST_TASKS
    from reinvent4.tools.verify_phase0 import constraints_for

    for target, idx in LEAD_TEST_TASKS:
        ok, failed = seed_qualifies(target, idx)
        props = seed_properties(target, idx)
        full = constraints_for("lead.sim_06", target)
        expect = [k for k in FILTER_KEYS
                  if not float(full[k][0]) <= props[k] <= float(full[k][1])]
        assert failed == expect, f"{target} [{idx}]"
        assert ok == (not expect)


def test_the_filter_keys_match_what_the_scorer_actually_applies():
    """Two modules name the filter. If they drift, the by-task table would mark the
    wrong tasks -- saying a fallback is valid when the scorer rejected that molecule."""
    from benchmark.lead_seed_vs_constraints import FILTER_KEYS

    m = _mod()
    # similarity is in the scorer's filter but cannot fail for a seed, so it is
    # deliberately absent from FILTER_KEYS; everything else must line up.
    assert set(FILTER_KEYS) | {"similarity_score"} == set(m.KEEP_SIM)


def test_seed_qualifies_is_false_for_a_known_low_qed_seed():
    """`fa7` [2]'s seed has QED 0.156 against a 0.60 minimum (job 471622). A regression
    that silently passed every seed would make the caveat disappear from every table."""
    from benchmark.lead_seed_vs_constraints import seed_qualifies

    ok, failed = seed_qualifies("fa7", 2)
    assert ok is False
    assert "qed_score" in failed


def test_by_task_marks_a_task_whose_seed_fails_the_filter(tmp_path):
    """The caveat must appear in the output, not only in a report someone may not read."""
    _fake_run(tmp_path, "fa7", 2, 0)
    out = _run("--roots", str(tmp_path), "--budget", "1", "--by-task",
               "--require-test-split")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "seed ok?" in out.stdout
    assert "SEED THAT FAILS THE FILTER" in out.stdout
    assert "fa7 [2]: seed fails qed_score" in out.stdout


# --- attributing the win, added 2026-12-24 -------------------------------------------
#
# Job 487250 found that all 42 "improvements" the REINVENT RNN records on lead -- 37 on
# the validation grid, 3 and 2 on the two Phase 2 roots -- are the SEED re-docking above
# its stored reference score, and none is a molecule the RNN generated. Before that the
# table printed only `no-improve`, whose complement reads as "the model found something"
# and did not mean that. These pin the distinction so it cannot regress into a single
# count again.


def _seed_row(target, start_idx, raw_vina):
    """A history row holding the task's own seed molecule at a chosen docking score."""
    from benchmark.actives_loader import lead_seed_smiles

    smi = lead_seed_smiles(target, start_idx)
    return f"1,{smi},,0.5,{raw_vina},0.80,2.0,0.5,1.0\n"


def _history(d, rows):
    (d / "history.csv").write_text(
        "oracle_calls,smiles,scaffold,reward,raw_vina,qed,raw_sa,"
        "aggregated_reward,raw_similarity\n" + "".join(rows)
    )


def test_a_win_by_a_generated_molecule_is_earned(tmp_path):
    """`CCO` is not the seed, passes the filter and beats it: the one case in which the
    reported number says something about the generator."""
    from benchmark.actives_loader import lead_seed_ds

    d = _fake_run(tmp_path, "braf", 0, 0)
    _history(d, [f"1,CCO,,0.5,{lead_seed_ds('braf', 0) + 1.0},0.80,2.0,0.5,0.95\n"])
    out = _run("--roots", str(tmp_path), "--budget", "1", "--require-test-split")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "earned" in out.stdout
    assert "earned = 0" not in out.stdout


def test_a_win_by_the_seed_itself_is_not_earned(tmp_path):
    """The seed, resampled from replay and re-docked 0.5 above its reference. The score
    beats `seed_ds` so the run is `improved`, but nothing was generated -- this is the
    shape of all 42 RNN improvements in job 487250, and it must not read as a result."""
    from benchmark.actives_loader import lead_seed_ds

    d = _fake_run(tmp_path, "braf", 0, 0)
    _history(d, [_seed_row("braf", 0, lead_seed_ds("braf", 0) + 0.5)])
    out = _run("--roots", str(tmp_path), "--budget", "1", "--require-test-split")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "earned = 0" in out.stdout, out.stdout
    assert "measure the starting molecules" in out.stdout


def test_the_three_counts_partition_the_runs(tmp_path):
    """runs = earned + seed-win + no-improve, with one run of each kind present."""
    from benchmark.actives_loader import lead_seed_ds

    ds = lead_seed_ds("braf", 0)
    _history(_fake_run(tmp_path, "braf", 0, 0),
             [f"1,CCO,,0.5,{ds + 1.0},0.80,2.0,0.5,0.95\n"])          # earned
    _history(_fake_run(tmp_path, "braf", 0, 1), [_seed_row("braf", 0, ds + 0.5)])  # seed-win
    _history(_fake_run(tmp_path, "braf", 0, 2),
             [f"1,CCO,,0.5,{ds - 1.0},0.80,2.0,0.5,0.95\n"])          # no-improve

    out = _run("--roots", str(tmp_path), "--budget", "1", "--require-test-split")
    assert out.returncode == 0, out.stdout + out.stderr
    row = [ln for ln in out.stdout.splitlines() if ln.strip().startswith("1 ")][0]
    left, right = row.split("|")[4], row.split("|")[5]
    earned, seedwin, noimp = left.split()
    assert (int(earned), int(seedwin), noimp) == (1, 1, "1/3"), row
    assert "earned = 0" not in out.stdout


def test_a_seed_win_is_not_silently_called_an_improvement(tmp_path):
    """The regression this whole column exists to prevent: a run scored by the seed
    must never be countable as the model having improved on it."""
    from benchmark.actives_loader import lead_seed_ds
    from reinvent4.tools.score_lead_qedsa import score_run_qedsa

    d = _fake_run(tmp_path, "braf", 0, 0)
    _history(d, [_seed_row("braf", 0, lead_seed_ds("braf", 0) + 0.5)])
    score, improved, _n, _rows, _sim, winner_is_seed = score_run_qedsa(
        str(d / "history.csv"), "braf", 0
    )
    assert improved is True, "the raw comparison still fires -- that is not the bug"
    assert winner_is_seed is True, "the winner IS the seed and must be reported as such"
    assert score > lead_seed_ds("braf", 0)


def test_a_fallback_reports_no_winner_at_all(tmp_path):
    """Nothing passed the filter, so there is no molecule to attribute. `None` rather
    than False: False would mean 'a generated molecule won', which is not what happened."""
    from reinvent4.tools.score_lead_qedsa import score_run_qedsa

    d = _fake_run(tmp_path, "braf", 0, 0)
    _history(d, ["1,CCO,,0.5,9.9,0.10,2.0,0.5,0.95\n"])  # QED 0.10 fails the filter
    _score, improved, n_pass, _rows, _sim, winner_is_seed = score_run_qedsa(
        str(d / "history.csv"), "braf", 0
    )
    assert (improved, n_pass, winner_is_seed) == (False, 0, None)
