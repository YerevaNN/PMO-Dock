"""The per-task similarity breakdown, and the three ways it could lie.

A breakdown is more dangerous than a pooled number: it has 144 cells, each of which
looks authoritative, and a mis-grouped cell is invisible. These pin the groupings that
would be wrong rather than empty.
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

TOOL = os.path.join(REPO, "reinvent4", "tools", "lead_similarity_by_task.py")
RENDER = os.path.join(REPO, "reinvent4", "tools", "render_lead_similarity.py")


def _run_dir(root, *, task, arm, seed=0, rows, shard=0):
    """One run tree: config.json carrying `arm`, history.csv carrying `rows`."""
    target, idx = task
    sigma, batch, bucket = arm
    d = os.path.join(root, f"shard-{shard}-{shard}", "x", f"exp-{seed}", "sim_thr-0.6",
                     f"start_mol_idx-{idx}", target, f"seed-{seed}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as fh:
        json.dump({"learning_strategy": {"sigma": sigma},
                   "parameters": {"batch_size": batch},
                   "diversity_filter": {"bucket_size": bucket}}, fh)
    lines = ["oracle_calls,smiles,scaffold,reward,raw_vina,qed,raw_sa,"
             "aggregated_reward,raw_similarity"]
    for i, (smi, sim) in enumerate(rows, 1):
        lines.append(f"{i},{smi},{smi},0.1,5.0,0.8,2.5,0.1,{sim}")
    with open(os.path.join(d, "history.csv"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return d


def _figures(tmp_path, roots):
    out = str(tmp_path / "figures.json")
    r = subprocess.run([sys.executable, TOOL, "--roots", *roots, "--out", out,
                        "--budget", "1"],
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0, r.stderr
    with open(out, encoding="utf-8") as fh:
        return json.load(fh)


def test_the_two_splits_are_never_pooled(tmp_path):
    """A validation task and a test task must not land in the same distribution.

    The lead split is BY PAIR and `parp1` is in both, so the easiest way to corrupt this
    page is to group by target. If that happened, the validation branch's molecule count
    would include the test rows.
    """
    pytest.importorskip("pandas")
    pytest.importorskip("numpy")
    root = str(tmp_path / "t")
    val = LEAD_VALIDATION_TASKS[0]
    test = next(t for t in LEAD_TEST_TASKS if t[0] == val[0])   # same target, held out
    assert val[1] != test[1]
    _run_dir(root, task=val, arm=(128, 8, 25), rows=[("CCN", 0.2), ("CCC", 0.3)])
    _run_dir(root, task=test, arm=(128, 8, 25), seed=1,
             rows=[("CCO", 0.9), ("CCCC", 0.95)])

    fig = _figures(tmp_path, [root + "/shard-*"])
    v, t = fig["splits"]["validation"], fig["splits"]["test"]
    assert v["all"]["n"] == 2 and t["all"]["n"] == 2
    assert v["all"]["max"] == pytest.approx(0.3)
    assert t["all"]["max"] == pytest.approx(0.95)


def test_a_task_in_neither_split_is_refused(tmp_path):
    """Not silently dropped and not a third bucket -- `splits.py` is the authority."""
    pytest.importorskip("pandas")
    root = str(tmp_path / "t")
    _run_dir(root, task=("parp1", 97), arm=(128, 8, 25), rows=[("CCN", 0.2)])
    r = subprocess.run([sys.executable, TOOL, "--roots", root + "/shard-*",
                        "--out", str(tmp_path / "f.json"), "--budget", "1"],
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 2
    assert "neither lead split" in r.stderr


def test_cells_are_keyed_by_task_and_arm_together(tmp_path):
    """Two combinations on one task, and one combination on two tasks, stay four cells.

    Collapsing either half of the key is the failure this page exists to avoid: it is
    what `analyze_lead_screen.py` does when pointed at this grid, and it produced one
    row where there were twelve.
    """
    pytest.importorskip("pandas")
    pytest.importorskip("numpy")
    root = str(tmp_path / "t")
    t0, t1 = LEAD_VALIDATION_TASKS[0], LEAD_VALIDATION_TASKS[1]
    a0, a1 = (128, 8, 25), (512, 64, 1000)
    for i, (task, arm) in enumerate([(t0, a0), (t0, a1), (t1, a0), (t1, a1)]):
        _run_dir(root, task=task, arm=arm, seed=i, rows=[("CCN", 0.1 * (i + 1))])

    v = _figures(tmp_path, [root + "/shard-*"])["splits"]["validation"]
    assert len(v["cells"]) == 4, sorted(v["cells"])
    assert len(v["by_task"]) == 2 and len(v["by_arm"]) == 2
    # Each marginal must sum back to the whole, or the groupings disagree.
    assert sum(c["n"] for c in v["cells"].values()) == v["all"]["n"] == 4
    assert sum(c["n"] for c in v["by_task"].values()) == 4
    assert sum(c["n"] for c in v["by_arm"].values()) == 4


def test_the_lead_molecule_is_excluded_however_it_is_spelled(tmp_path):
    """The artefact of job 436060, in the one place it would be least visible.

    A seeded run resamples the lead at similarity 1.0. Counted, every seeded task gets a
    spike at the right edge -- and only the seeded ones, so it reads as an effect of
    inception rather than as a bug.
    """
    pytest.importorskip("pandas")
    pytest.importorskip("numpy")
    from benchmark.actives_loader import lead_seed_smiles
    from reinvent4.inception_seed import canonical

    task = LEAD_VALIDATION_TASKS[0]
    lead = lead_seed_smiles(*task)
    root = str(tmp_path / "t")
    _run_dir(root, task=task, arm=(128, 8, 25),
             rows=[(lead, 1.0), (canonical(lead), 1.0), ("CCN", 0.25)])

    v = _figures(tmp_path, [root + "/shard-*"])["splits"]["validation"]
    assert v["all"]["n"] == 1, "both spellings of the lead must be dropped"
    assert v["all"]["max"] == pytest.approx(0.25)


def test_a_genuine_molecule_at_high_similarity_survives(tmp_path):
    """The exclusion must not swallow a real near-match, which is the whole result."""
    pytest.importorskip("pandas")
    pytest.importorskip("numpy")
    root = str(tmp_path / "t")
    _run_dir(root, task=LEAD_VALIDATION_TASKS[0], arm=(128, 8, 25),
             rows=[("CCNCCO", 0.999), ("CCN", 0.2)])
    v = _figures(tmp_path, [root + "/shard-*"])["splits"]["validation"]
    assert v["all"]["n"] == 2
    assert v["all"]["n_ge_06"] == 1


def test_histograms_use_one_fixed_binning(tmp_path):
    """Panels are compared by eye across 144 cells; different bins would make that a lie."""
    pytest.importorskip("pandas")
    pytest.importorskip("numpy")
    root = str(tmp_path / "t")
    t0, t1 = LEAD_VALIDATION_TASKS[0], LEAD_VALIDATION_TASKS[1]
    _run_dir(root, task=t0, arm=(128, 8, 25), rows=[("CCN", 0.02), ("CCC", 0.04)])
    _run_dir(root, task=t1, arm=(128, 8, 25), seed=1, rows=[("CCO", 0.9)])
    fig = _figures(tmp_path, [root + "/shard-*"])
    v = fig["splits"]["validation"]
    widths = {len(c["hist"]) for c in v["cells"].values()}
    assert widths == {fig["provenance"]["bins"]}
    assert len(fig["edges"]) == fig["provenance"]["bins"] + 1


def test_the_page_renders_and_states_its_provenance(tmp_path):
    """A figure page that does not name the jobs it read is how `report.html` went wrong."""
    pytest.importorskip("pandas")
    pytest.importorskip("numpy")
    root = str(tmp_path / "t")
    for i, task in enumerate(LEAD_VALIDATION_TASKS[:2]):
        _run_dir(root, task=task, arm=(128, 8, 25), seed=i,
                 rows=[("CCN", 0.1), ("CCC", 0.3)])
    figs = str(tmp_path / "figures.json")
    subprocess.run([sys.executable, TOOL, "--roots", root + "/shard-*", "--out", figs,
                    "--budget", "1"], check=True, capture_output=True, cwd=REPO)
    page = str(tmp_path / "page.html")
    r = subprocess.run([sys.executable, RENDER, "--figures", figs, "--out", page,
                        "--jobs", "111111", "--render-job", "222222"],
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0, r.stderr
    html = open(page, encoding="utf-8").read()
    assert "111111" in html and "222222" in html
    assert "<!doctype html>" in html.lower()
    assert os.path.exists(os.path.splitext(page)[0] + "-provenance.json")
