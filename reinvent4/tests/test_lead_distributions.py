"""Guards on the lead validation grid's distribution figures.

A figure is a claim, and these are the claims that would be expensive to get wrong:
that the thresholds drawn on the plots are the benchmark's own, that the "passes
everything" count is a real joint rather than a product of marginals, that the per-target
docking floor is applied per target, and that the lead molecule is not sitting in the
right-hand bin of the similarity histogram pretending to be a success.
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

TOOL = os.path.join(REPO, "reinvent4", "tools", "lead_distributions.py")

# (raw_vina, qed, raw_sa, raw_similarity) well inside every H window, so a fixture row
# fails only the constraint a test deliberately breaks.
PASSING = (12.0, 0.8, 2.5, 0.9)


def _tree(root, *, task, seed=0, rows, sigma=128, batch=32, bucket=1000, shard=0):
    """One run directory shaped the way the lead runner writes it."""
    target, idx = task
    d = os.path.join(root, f"shard-{shard}-{shard}", "x", "exp-0", "sim_thr-0.6",
                     f"start_mol_idx-{idx}", target, f"seed-{seed}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as fh:
        json.dump({"learning_strategy": {"sigma": sigma},
                   "parameters": {"batch_size": batch},
                   "diversity_filter": {"bucket_size": bucket}}, fh)
    lines = ["oracle_calls,smiles,scaffold,reward,raw_vina,qed,raw_sa,"
             "aggregated_reward,raw_similarity"]
    for i, (smi, vina, qed, sa, sim) in enumerate(rows, 1):
        lines.append(f"{i},{smi},{smi},0.1,{vina},{qed},{sa},0.1,{sim}")
    with open(os.path.join(d, "history.csv"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return d


def _run(root, tmp_path, budget=4):
    out = str(tmp_path / "figures.json")
    r = subprocess.run(
        [sys.executable, TOOL, "--roots", os.path.join(root, "shard-*"),
         "--budget", str(budget), "--out", out],
        cwd=REPO, capture_output=True, text=True, timeout=600,
    )
    data = None
    if os.path.exists(out):
        with open(out, encoding="utf-8") as fh:
            data = json.load(fh)
    return r, data


def test_the_fast_lead_exclusion_matches_the_exhaustive_one(tmp_path):
    """This tool canonicalises only rows at similarity >= 0.999; the selector does all.

    The shortcut is sound because a molecule identical to the lead has Tanimoto exactly
    1.0 -- but "sound because" is an argument, and an argument is what a differential
    test is for. If `select_lead_config` ever changes what counts as the lead (it already
    grew the stereo-stripped form once), this fails instead of the two tools quietly
    reporting different molecule counts for the same tree.
    """
    pytest.importorskip("rdkit")
    pytest.importorskip("pandas")
    from benchmark.actives_loader import lead_seed_smiles
    from reinvent4.tools.lead_distributions import read_run
    from reinvent4.tools.select_lead_config import similarity_of

    target, idx = LEAD_VALIDATION_TASKS[0]
    lead = lead_seed_smiles(target, idx)
    d = _tree(str(tmp_path / "t"), task=(target, idx),
              rows=[(lead, 12.0, 0.8, 2.5, 1.0),
                    ("CCN", 12.0, 0.8, 2.5, 0.2),
                    ("CCC", 12.0, 0.8, 2.5, 0.3)])
    h = os.path.join(d, "history.csv")

    kept, dropped = read_run(h, lead)
    exhaustive = similarity_of(h, lead)
    assert dropped == 1
    assert len(kept) == exhaustive[-1], "the two tools disagree about what the lead is"


def test_the_lead_is_excluded_however_it_is_spelled(tmp_path):
    """The history stores REINVENT's canonical SMILES, not the actives file's string.

    This is the artefact of job 436060 in its own right: matching raw strings leaves the
    lead in, at similarity 1.0, in exactly the runs that have inception.
    """
    pytest.importorskip("rdkit")
    pytest.importorskip("pandas")
    from rdkit import Chem

    from benchmark.actives_loader import lead_seed_smiles
    from reinvent4.tools.lead_distributions import read_run

    target, idx = LEAD_VALIDATION_TASKS[0]
    lead = lead_seed_smiles(target, idx)
    # A different, equally valid spelling of the same molecule.
    respelled = Chem.MolToSmiles(Chem.MolFromSmiles(lead), canonical=False)
    d = _tree(str(tmp_path / "t"), task=(target, idx),
              rows=[(respelled, 12.0, 0.8, 2.5, 1.0), ("CCN", 12.0, 0.8, 2.5, 0.2)])
    kept, dropped = read_run(os.path.join(d, "history.csv"), lead)
    assert dropped == 1
    assert len(kept) == 1


def test_the_thresholds_drawn_are_the_benchmarks_own(tmp_path):
    """Every line on every plot has to come from `constraints_for`.

    A figure with a hand-typed 0.6 on it is a figure that keeps saying 0.6 after the
    benchmark changes. `verify_phase0.constraints_for` exists because the tier-only
    constraint dict silently omits the docking floor and scored a pilot at 89.67 %
    instead of 0 %.
    """
    pytest.importorskip("rdkit")
    pytest.importorskip("pandas")
    target, idx = LEAD_VALIDATION_TASKS[0]
    root = str(tmp_path / "t")
    _tree(root, task=(target, idx), rows=[("CCN", *PASSING[:3], 0.2)] * 1)
    r, data = _run(root, tmp_path)
    assert r.returncode == 0, r.stderr
    want = lead_constraints(target, "06")
    got = data["constraints"][f"{target}-{idx}"]
    for key, (lo, hi) in want.items():
        assert got[key] == [float(lo), float(hi)], key


def test_the_cascade_is_the_joint_not_the_product_of_the_marginals(tmp_path):
    """Four marginals at 75 % multiply to 32 %. The real joint here is zero.

    On lead the constraints are strongly anti-correlated -- the molecules that dock well
    are not the ones that look like the seed -- so a reader who multiplies the marginals
    gets a number that is wrong in the direction of optimism. The cascade has to be
    computed on the real joint mask.
    """
    pytest.importorskip("rdkit")
    pytest.importorskip("pandas")
    target, idx = ("fa7", 0)
    assert (target, idx) in set(LEAD_VALIDATION_TASKS)
    root = str(tmp_path / "t")
    _tree(root, task=(target, idx), rows=[
        ("CCN", 12.0, 0.8, 2.5, 0.1),    # fails similarity only
        ("CCC", 1.0, 0.8, 2.5, 0.9),     # fails docking only
        ("CCO", 12.0, 0.1, 2.5, 0.9),    # fails QED only
        ("CCCC", 12.0, 0.8, 8.0, 0.9),   # fails SA only
    ])
    r, data = _run(root, tmp_path)
    assert r.returncode == 0, r.stderr
    assert data["marginal"] == {"qed_score": 3, "sa_score": 3,
                                "docking_score": 3, "similarity_score": 3}
    assert data["n_all_pass"] == 0
    assert data["cascade"][-1]["n"] == 0


def test_the_docking_floor_is_applied_per_target(tmp_path):
    """`parp1` needs 10.00 and `fa7` needs 8.50. One floor for both is a wrong plot.

    Pooling the targets under a single floor is the easiest mistake available here, and
    it moves the number in whichever direction the mix of targets happens to go.
    """
    pytest.importorskip("rdkit")
    pytest.importorskip("pandas")
    assert lead_constraints("parp1", "06")["docking_score"][0] == 10.00
    assert lead_constraints("fa7", "06")["docking_score"][0] == 8.50
    root = str(tmp_path / "t")
    # The identical molecule, at a score between the two floors, on both targets.
    rows = [("CCN", 9.0, 0.8, 2.5, 0.2), ("CCC", 9.0, 0.8, 2.5, 0.2)]
    _tree(root, task=("parp1", 0), rows=rows, shard=0)
    _tree(root, task=("fa7", 0), rows=rows, shard=1)
    r, data = _run(root, tmp_path, budget=2)
    assert r.returncode == 0, r.stderr
    assert data["marginal"]["docking_score"] == 2, "only the fa7 rows clear their floor"


def test_a_held_out_lead_task_is_refused(tmp_path):
    """The lead split is BY (target, start molecule) PAIR.

    A plot of the held-out set is how a test set stops being held out: you look at it,
    and then you cannot unsee it when choosing the next configuration.
    """
    pytest.importorskip("rdkit")
    pytest.importorskip("pandas")
    held_out = LEAD_TEST_TASKS[0]
    assert held_out not in set(LEAD_VALIDATION_TASKS)
    root = str(tmp_path / "t")
    _tree(root, task=held_out, rows=[("CCN", *PASSING[:3], 0.2)])
    r, _data = _run(root, tmp_path)
    assert r.returncode == 2
    assert "NOT lead validation tasks" in r.stderr
    assert f"{held_out[0]} mol {held_out[1]}" in r.stderr
