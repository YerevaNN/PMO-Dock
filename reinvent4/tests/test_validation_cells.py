"""Guards on the hit and spec validation grids' per-cell tables.

The tool only presents numbers other tools already compute, so these tests are about the
ways a presentation layer goes wrong: showing a cell that should not be in the table at
all, showing cells side by side that are not comparable with each other, and -- the one
that would be silent -- scoring a category with the wrong metric.

Two tests re-score a fixture through `score_phase2.score_run` and demand the cell mean
match. The moment this tool computes its own hit rate or its own margin there are two
definitions of the score in the repo and the reports stop being checkable.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

TOOL = os.path.join(REPO, "reinvent4", "tools", "validation_cells.py")

# hit constraints are QED [0.50, 1.00], SA [1.00, 5.00], docking >= the target floor
# (parp1 10.00, fa7 8.50, 5ht1b 8.7845) -- benchmark/tasks.py.
HIT_PASS = "0.80,3.00,12.00"
HIT_FAIL = "0.80,3.00,1.00"


def _config(d, combo):
    (d / "config.json").write_text(json.dumps({
        "learning_strategy": {"sigma": combo[0]},
        "parameters": {"batch_size": combo[1]},
        "diversity_filter": {"bucket_size": combo[2]},
    }))


def _hit_run(tmp_path, task, combo, seed, n_pass, n_rows=10):
    d = tmp_path / task / f"exp-{combo[0]}-{combo[1]}-{combo[2]}" / f"seed-{seed}"
    d.mkdir(parents=True, exist_ok=True)
    lines = ["oracle_calls,smiles,qed,raw_sa,raw_vina"]
    for i in range(1, n_rows + 1):
        lines.append(f"{i},CCO,{HIT_PASS if i <= n_pass else HIT_FAIL}")
    (d / "history.csv").write_text("\n".join(lines) + "\n")
    _config(d, combo)
    return d


def _spec_run(tmp_path, task, combo, seed, margin, n_rows=10):
    d = tmp_path / task / f"exp-{combo[0]}-{combo[1]}-{combo[2]}" / f"seed-{seed}"
    d.mkdir(parents=True, exist_ok=True)
    lines = ["oracle_calls,smiles,qed,raw_sa,raw_vina,raw_vina_antitarget"]
    for i in range(1, n_rows + 1):
        lines.append(f"{i},CCO,0.80,3.00,10.00,{10.00 - margin:.2f}")
    (d / "history.csv").write_text("\n".join(lines) + "\n")
    _config(d, combo)
    return d


COMBOS = ((128, 32, 3000), (256, 64, 25))


def _hit_grid(tmp_path, tasks=("parp1", "fa7", "5ht1b"), seeds=(0, 1, 2), n_pass=5):
    for t in tasks:
        for c in COMBOS:
            for s in seeds:
                _hit_run(tmp_path, t, c, s, n_pass)
    return {t: str(tmp_path / t) for t in tasks}


def _spec_grid(tmp_path, tasks=("6nzp_7uyt", "6nzp_5ut5"), seeds=(0, 1, 2), margin=3.0):
    for t in tasks:
        for c in COMBOS:
            for s in seeds:
                _spec_run(tmp_path, t, c, s, margin)
    return {t: str(tmp_path / t) for t in tasks}


def _invoke(tmp_path, category, roots, extra=(), budget=10):
    args = [sys.executable, TOOL, "--category", category, "--budget", str(budget),
            "--json", str(tmp_path / "out.json")]
    for name, root in roots.items():
        args += ["--task", name, root]
    return subprocess.run(args + list(extra), capture_output=True, text=True, cwd=REPO)


# --------------------------------------------------------------------- hit


def test_a_held_out_hit_target_is_refused(tmp_path):
    """braf and jak2 are the hit TEST split.

    Printed in the same table as the validation targets, a test number is one careless
    copy away from being quoted as a validation one.
    """
    pytest.importorskip("pandas")
    roots = _hit_grid(tmp_path)
    roots["braf"] = str(tmp_path / "parp1")
    r = _invoke(tmp_path, "hit", roots)
    assert r.returncode == 2, r.stdout
    assert "HELD-OUT TEST task" in r.stderr


def test_a_partial_hit_validation_set_is_refused(tmp_path):
    """Two targets of three is not the validation grid."""
    pytest.importorskip("pandas")
    r = _invoke(tmp_path, "hit", _hit_grid(tmp_path, tasks=("parp1", "fa7")))
    assert r.returncode == 2, r.stdout
    assert "5ht1b" in r.stderr


def test_cells_over_different_seed_sets_are_refused(tmp_path):
    """Each cell complete, the grid still ragged.

    A cell averaged over three seeds beside one averaged over two prints two sds that
    cannot be compared, and nothing in the table would say so.
    """
    pytest.importorskip("pandas")
    roots = _hit_grid(tmp_path)
    os.rename(str(tmp_path / "fa7" / "exp-256-64-25" / "seed-2"),
              str(tmp_path / "fa7" / "exp-256-64-25" / "gone-2"))
    r = _invoke(tmp_path, "hit", roots)
    assert r.returncode == 2, r.stdout
    assert "seed set" in r.stderr


def test_a_run_short_of_its_budget_is_refused(tmp_path):
    """A history with fewer rows than the budget did not spend it.

    `metric_hit_rate` divides by the BUDGET, so a short run silently depresses its cell
    instead of failing -- the same rule `score_phase2.py` applies to Phase 2 trees.
    """
    pytest.importorskip("pandas")
    roots = _hit_grid(tmp_path)
    _hit_run(tmp_path, "parp1", COMBOS[0], 1, n_pass=3, n_rows=7)
    r = _invoke(tmp_path, "hit", roots)
    assert r.returncode == 2, r.stdout
    assert "did not" in r.stderr and "budget" in r.stderr


def test_the_frozen_row_is_read_from_the_config_not_hardcoded(tmp_path):
    """Point --frozen-config at a different combination and the mark must move."""
    pytest.importorskip("pandas")
    roots = _hit_grid(tmp_path)
    cfg = tmp_path / "other.json"
    cfg.write_text(json.dumps({
        "learning_strategy": {"sigma": 256},
        "parameters": {"batch_size": 64},
        "diversity_filter": {"bucket_size": 25},
    }))
    r = _invoke(tmp_path, "hit", roots, extra=("--frozen-config", str(cfg)))
    assert r.returncode == 0, r.stderr
    rows = json.loads((tmp_path / "out.json").read_text())["rows"]
    frozen = [row for row in rows if row["frozen"]]
    assert len(frozen) == 1
    assert (frozen[0]["sigma"], frozen[0]["batch_size"], frozen[0]["bucket_size"]) == (256, 64, 25)


def test_every_cell_carries_its_own_n_and_sd(tmp_path):
    """One cell per (task, configuration), and the row mean is over the cell means."""
    pytest.importorskip("pandas")
    r = _invoke(tmp_path, "hit", _hit_grid(tmp_path))
    assert r.returncode == 0, r.stderr
    payload = json.loads((tmp_path / "out.json").read_text())
    assert len(payload["rows"]) == 2
    for row in payload["rows"]:
        assert set(row["per_task"]) == {"parp1", "fa7", "5ht1b"}
        for t, cell in row["per_task"].items():
            assert cell["n"] == 3, t
            assert cell["seeds"] == [0, 1, 2]
        want = sum(c["mean"] for c in row["per_task"].values()) / 3
        assert row["mean_over_tasks"] == pytest.approx(want)


def test_the_hit_cell_mean_is_the_same_number_score_phase2_prints(tmp_path):
    """The differential check for hit: five of ten rows pass, budget 10 -> 50 %."""
    pytest.importorskip("pandas")
    from reinvent4.tools.score_phase2 import score_run

    r = _invoke(tmp_path, "hit", _hit_grid(tmp_path, n_pass=5), budget=10)
    assert r.returncode == 0, r.stderr
    rows = json.loads((tmp_path / "out.json").read_text())["rows"]

    direct, n_rows = score_run(
        str(tmp_path / "parp1" / "exp-128-32-3000" / "seed-0" / "history.csv"),
        "hit", "parp1", 10,
    )
    assert (direct, n_rows) == (pytest.approx(50.0), 10)
    row = next(x for x in rows if (x["sigma"], x["batch_size"], x["bucket_size"]) == (128, 32, 3000))
    assert row["per_task"]["parp1"]["mean"] == pytest.approx(direct)


# -------------------------------------------------------------------- spec


def test_a_held_out_spec_task_is_refused(tmp_path):
    """4l00, 5khw and 7uyw are the spec TEST antitargets."""
    pytest.importorskip("pandas")
    roots = _spec_grid(tmp_path)
    roots["6nzp_4l00"] = str(tmp_path / "6nzp_7uyt")
    r = _invoke(tmp_path, "spec", roots)
    assert r.returncode == 2, r.stdout
    assert "HELD-OUT TEST task" in r.stderr


def test_the_spec_split_is_read_from_the_antitarget_not_the_whole_name(tmp_path):
    """A spec task is `<target>_<antitarget>` and the split is a property of the latter.

    Matching on the whole name would tie the guard to the `6nzp` prefix, so changing the
    spec target would turn every validation task into an unrecognised one.
    """
    pytest.importorskip("pandas")
    from reinvent4.tools.validation_cells import split_key

    assert split_key("spec", "6nzp_7uyt") == "7uyt"
    assert split_key("hit", "parp1") == "parp1"
    roots = _spec_grid(tmp_path, tasks=("1abc_7uyt", "1abc_5ut5"))
    r = _invoke(tmp_path, "spec", roots)
    assert r.returncode == 0, r.stderr


def test_spec_is_scored_by_the_margin_not_a_hit_rate(tmp_path):
    """The silent failure this guards: scoring spec with hit's metric.

    Every molecule here docks at 10.0 against the target and 7.0 against the antitarget,
    so the top-10 margin is exactly 3.0. A hit rate would report a percent instead, and
    nothing in the table's shape would look wrong.
    """
    pytest.importorskip("pandas")
    from reinvent4.tools.score_phase2 import score_run

    r = _invoke(tmp_path, "spec", _spec_grid(tmp_path, margin=3.0))
    assert r.returncode == 0, r.stderr
    payload = json.loads((tmp_path / "out.json").read_text())
    assert "margin" in payload["metric"]

    direct, _ = score_run(
        str(tmp_path / "6nzp_7uyt" / "exp-128-32-3000" / "seed-0" / "history.csv"),
        "spec", "7uyt", 10,
    )
    assert direct == pytest.approx(3.0)
    for row in payload["rows"]:
        assert row["per_task"]["6nzp_7uyt"]["mean"] == pytest.approx(3.0)


def test_the_spec_grid_needs_both_validation_antitargets(tmp_path):
    """One of two is not the spec validation grid."""
    pytest.importorskip("pandas")
    r = _invoke(tmp_path, "spec", _spec_grid(tmp_path, tasks=("6nzp_7uyt",)))
    assert r.returncode == 2, r.stdout
    assert "5ut5" in r.stderr
