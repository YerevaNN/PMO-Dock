"""Guards on the lead validation grid's selection step.

The tool's job is as much to REFUSE as to choose. Three of the four tests below pin a
refusal, because on lead the headline metric saturates: when no molecule clears the
similarity floor, every arm reports the seed's own docking score and an argmax over the
resulting tie is the index of a coin flip.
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
from reinvent4.tools.select_lead_config import arm_of, lead_forms, similarity_of  # noqa: E402

TOOL = os.path.join(REPO, "reinvent4", "tools", "select_lead_config.py")


def test_the_arm_is_the_grids_own_axes_not_the_mechanism_screens():
    """analyze_lead_screen.arm_of returns (warmup, gate, bucket).

    Under that grouping all twelve grid combinations collapse into one row -- which is
    what happened on job 435270 and is the reason this tool exists.
    """
    cfg = {"learning_strategy": {"sigma": 256}, "parameters": {"batch_size": 16},
           "diversity_filter": {"bucket_size": 25}}
    assert arm_of(cfg) == (256, 16, 25)


def test_bucket_size_is_part_of_the_arm():
    """The two halves of the grid (jobs 435534 and 436257) differ ONLY in bucket_size.

    Leaving it out of the arm pools them into the same twelve rows and the axis vanishes
    into the average -- the same class of mistake as grouping this grid by the mechanism
    screen's axes.
    """
    a = arm_of({"learning_strategy": {"sigma": 128}, "parameters": {"batch_size": 8},
                "diversity_filter": {"bucket_size": 25}})
    b = arm_of({"learning_strategy": {"sigma": 128}, "parameters": {"batch_size": 8},
                "diversity_filter": {"bucket_size": 1000}})
    assert a != b


def _history(tmp_path, rows, lead="CCO"):
    p = tmp_path / "history.csv"
    lines = ["oracle_calls,smiles,raw_similarity"]
    for i, (smi, sim) in enumerate(rows, 1):
        lines.append(f"{i},{smi},{sim}")
    p.write_text("\n".join(lines) + "\n")
    return str(p)


def test_the_lead_molecule_is_excluded_from_the_similarity_table(tmp_path):
    """It is scored at call 1 with similarity 1.0 by construction.

    Counting it would report every arm as having produced a perfect match to the lead,
    which is the single most misleading number this table could print.
    """
    pytest.importorskip("pandas")
    h = _history(tmp_path, [("CCO", 1.0), ("CCN", 0.2), ("CCC", 0.3)])
    best, mean, n06, n04, first, last, n = similarity_of(h, "CCO")
    assert n == 2, "the lead itself must not be counted"
    assert best == pytest.approx(0.3)
    assert n06 == 0


def test_the_lead_is_excluded_in_whatever_canonical_form_it_comes_back_as(tmp_path):
    """The history stores REINVENT's canonical SMILES, not the actives file's string.

    A raw string comparison silently fails here, and it fails ONLY for seeded runs --
    which made the artefact look like an effect of inception seeding. Job 436060 showed
    exactly 12 of 18 runs per arm with a 1.000 similarity 'passer', and 12 is precisely
    the number of runs that have inception.
    """
    pytest.importorskip("rdkit")
    pytest.importorskip("pandas")
    non_canonical = "OCC"           # same molecule as "CCO", written differently
    h = _history(tmp_path, [(non_canonical, 1.0), ("CCN", 0.2)])
    _best, _mean, _n06, _n04, _f, _l, n = similarity_of(h, "CCO")
    assert n == 1, "the lead must be excluded however it is spelled"


def test_the_stereo_stripped_lead_counts_as_the_lead():
    """An inception-seeded run may be seeded with the stripped form and resample THAT."""
    pytest.importorskip("rdkit")
    forms = lead_forms("C[C@H](N)CO")
    from rdkit import Chem
    assert Chem.MolToSmiles(Chem.MolFromSmiles("CC(N)CO")) in forms
    assert Chem.MolToSmiles(Chem.MolFromSmiles("C[C@H](N)CO")) in forms


def test_without_a_lead_nothing_is_excluded(tmp_path):
    """The exclusion is by SMILES match, not by position, so it must be opt-in."""
    pytest.importorskip("pandas")
    h = _history(tmp_path, [("CCO", 1.0), ("CCN", 0.2)])
    _best, _mean, _n06, _n04, _f, _l, n = similarity_of(h, None)
    assert n == 2


def _tree(root, *, sigma, batch, task, seed, rows, shard=0):
    """One run directory shaped the way the lead runner writes it.

    `shard` must differ between arms. On the cluster each grid combination lands in its
    own `shard-N-N` tree; collapsing them here would make each arm overwrite the last and
    the tool would correctly report that no combination covered every task.
    """
    target, idx = task
    d = os.path.join(root, f"shard-{shard}-{shard}", "x", "y", "z", "exp-0", "sim_thr-0.6",
                     f"start_mol_idx-{idx}", target, f"seed-{seed}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as fh:
        json.dump({"learning_strategy": {"sigma": sigma},
                   "parameters": {"batch_size": batch},
                   "diversity_filter": {"bucket_size": 1000}}, fh)
    # The REAL column set the runner writes. score_run applies the full H constraint, so
    # a history missing qed/raw_sa/raw_vina raises rather than scoring -- the fixture has
    # to be a real history, not a similarity column with a header on it.
    lines = ["oracle_calls,smiles,scaffold,reward,raw_vina,qed,raw_sa,"
             "aggregated_reward,raw_similarity"]
    for i, (smi, sim) in enumerate(rows, 1):
        # qed and SA deliberately inside their H windows: similarity is the only
        # constraint these fixtures are allowed to fail, so a fallback in a test means
        # "nothing was similar enough", exactly as it does on the cluster.
        lines.append(f"{i},{smi},{smi},0.1,-9.0,0.8,2.5,0.1,{sim}")
    with open(os.path.join(d, "history.csv"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return d


def _run(root):
    return subprocess.run(
        [sys.executable, TOOL, "--roots", os.path.join(root, "shard-*"), "--budget", "3"],
        cwd=REPO, capture_output=True, text=True, timeout=300,
    )


def test_a_held_out_lead_task_is_refused(tmp_path):
    """The lead split is BY (target, start molecule) PAIR.

    `parp1` is a validation target at molecules 0 and 1 and a TEST target at molecule 2,
    so a target-level check would wave this through. Selecting on it would tune against
    the held-out set -- the exact failure benchmark/splits.py encodes.
    """
    root = str(tmp_path / "lead-reinvent-1")
    held_out = LEAD_TEST_TASKS[0]
    assert held_out not in set(LEAD_VALIDATION_TASKS)
    _tree(root, sigma=128, batch=32, task=held_out, seed=0,
          rows=[("CCO", 1.0), ("CCN", 0.1), ("CCC", 0.1)])
    r = _run(root)
    assert r.returncode == 2
    assert "NOT lead validation tasks" in r.stderr
    assert f"{held_out[0]} mol {held_out[1]}" in r.stderr


def test_everything_falling_back_refuses_to_select(tmp_path):
    """The outcome the RNN pilot predicts, and the one an argmax would misreport.

    With no molecule above the 0.6 floor every arm ties at the seed's score. The tool
    must say so rather than crown whichever index sorts first.
    """
    root = str(tmp_path / "lead-reinvent-2")
    for shard, sigma in enumerate((128, 256)):
        for task in LEAD_VALIDATION_TASKS:
            _tree(root, sigma=sigma, batch=32, task=task, seed=0, shard=shard,
                  rows=[("CCO", 1.0), ("CCN", 0.05), ("CCC", 0.05)])
    r = _run(root)
    assert r.returncode == 0, r.stderr
    assert "NO SELECTION IS POSSIBLE ON THE HEADLINE METRIC" in r.stdout
    # No winner is announced. Matching the selection LINE, not the word "argmax",
    # which the refusal text itself uses to explain what it is declining to do.
    assert "argmax: sigma=" not in r.stdout


def test_a_combination_missing_a_task_is_excluded_not_averaged(tmp_path):
    """Its mean would be over a different set of tasks than its neighbours'."""
    root = str(tmp_path / "lead-reinvent-3")
    for task in LEAD_VALIDATION_TASKS:
        _tree(root, sigma=128, batch=32, task=task, seed=0, shard=0,
              rows=[("CCO", 1.0), ("CCN", 0.05), ("CCC", 0.05)])
    # sigma=512 ran on only one task.
    _tree(root, sigma=512, batch=32, task=LEAD_VALIDATION_TASKS[0], seed=0, shard=1,
          rows=[("CCO", 1.0), ("CCN", 0.05), ("CCC", 0.05)])
    r = _run(root)
    assert r.returncode == 0, r.stderr
    assert "did not run on every task" in r.stdout
    assert "sigma=512" in r.stdout


def test_the_anova_unit_label_is_not_the_spec_one_for_lead():
    """Job 436625 printed the lead gap as 'kcal/mol of top-10 margin'.

    The lead ANOVA's response is a Tanimoto, not a docking margin. The numbers were
    right and only the label was wrong, which is exactly the kind of defect that gets
    copied into a report and then into a paper.
    """
    src = open(os.path.join(REPO, "reinvent4", "tools", "anova_sweep.py"),
               encoding="utf-8").read()
    i = src.index("unit_note =")
    block = src[i:i + 300]
    assert '"Tanimoto to the lead"' in block
    assert 'category == "lead"' in block
