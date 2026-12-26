"""Guards on the three paper tables and the page that renders them.

The tool presents numbers other tools already compute, so almost nothing here is about
arithmetic. It is about the three ways a table like this is wrong in a way the reader
cannot see:

* **The wrong selection rule.** Figures 2 and 4 differ ONLY in which tasks choose the
  configuration -- the others, or the task itself. Implement one where the other belongs
  and every cell still looks plausible. Two tests build a grid where the two rules must
  disagree and demand that they do.
* **A leak.** A held-out task scored into a validation grid, or a validation task scored
  into the leaderboard row. On lead the split is by (target, start molecule) PAIR, so a
  glob that catches `parp1` catches its held-out molecule 2 as well.
* **A test tree that was not run at the selected configuration.** That is the whole
  content of "hyperparameters selected per Section 3.3", and it is the one claim in this
  tool that is not arithmetic.

Two further tests pin the units (hit is a fraction here and a percent in
`metric_hit_rate`) and the honesty of the lead row (every configuration ties, and the
output has to say so).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

TOOL = os.path.join(REPO, "reinvent4", "tools", "paper_tables.py")
RENDER = os.path.join(REPO, "reinvent4", "tools", "render_paper_tables.py")
PAPER_ROWS = os.path.join(REPO, "benchmark", "paper_figure_rows.json")

A = (128, 32, 3000)
B = (256, 64, 25)
SEEDS = (0, 1)
N_ROWS = 10

# hit: QED [0.50,1.00], SA [1.00,5.00], docking >= the target floor (parp1 10.00).
HIT_PASS = "0.80,3.00,12.00"
HIT_FAIL = "0.80,3.00,1.00"


def _cfg(d, combo):
    (d / "config.json").write_text(json.dumps({
        "learning_strategy": {"sigma": combo[0]},
        "parameters": {"batch_size": combo[1]},
        "diversity_filter": {"bucket_size": combo[2]},
    }))


def _write(d, header, rows, combo):
    d.mkdir(parents=True, exist_ok=True)
    (d / "history.csv").write_text("\n".join([header] + rows) + "\n")
    _cfg(d, combo)


def _hit_run(root, task, combo, seed, n_pass, n_rows=N_ROWS):
    d = root / task / f"exp-{combo[0]}-{combo[1]}-{combo[2]}" / f"seed-{seed}"
    rows = [f"{i},CCO,{HIT_PASS if i <= n_pass else HIT_FAIL}" for i in range(1, n_rows + 1)]
    _write(d, "oracle_calls,smiles,qed,raw_sa,raw_vina", rows, combo)


def _spec_run(root, task, combo, seed, margin, n_rows=N_ROWS):
    d = root / task / f"exp-{combo[0]}-{combo[1]}-{combo[2]}" / f"seed-{seed}"
    rows = [f"{i},CCO,0.80,3.00,10.00,{10.00 - margin:.2f}" for i in range(1, n_rows + 1)]
    _write(d, "oracle_calls,smiles,qed,raw_sa,raw_vina,raw_vina_antitarget", rows, combo)


def _lead_run(root, target, idx, combo, seed, dock=1.00, sim=0.90, n_rows=N_ROWS):
    d = (root / f"exp-{combo[0]}-{combo[1]}-{combo[2]}" / "sim_thr-0.6"
         / f"start_mol_idx-{idx}" / target / f"seed-{seed}")
    rows = [f"{i},CCO,0.80,3.00,{dock:.2f},{sim:.2f}" for i in range(1, n_rows + 1)]
    _write(d, "oracle_calls,smiles,qed,raw_sa,raw_vina,raw_similarity", rows, combo)


# The grid the selection tests turn on. A wins parp1; B wins fa7 and 5ht1b, and so wins
# the category mean. Figure 4's parp1 cell must therefore come from A and Figure 2's
# from B, and Figure 3 must select B.
HIT_PASSERS = {
    "parp1": {A: 5, B: 2},
    "fa7": {A: 1, B: 6},
    "5ht1b": {A: 1, B: 6},
}
LEAD_VALIDATION = (("parp1", 0), ("parp1", 1), ("fa7", 0), ("fa7", 1),
                   ("5ht1b", 0), ("5ht1b", 1))
LEAD_TEST = (("parp1", 2), ("fa7", 2), ("5ht1b", 2), ("braf", 0), ("braf", 1),
             ("braf", 2), ("jak2", 0), ("jak2", 1), ("jak2", 2))


def build(tmp_path, *, hit_test_combo=B, spec_test_combo=B, lead_test_combo=B,
          hit_val_tasks=("parp1", "fa7", "5ht1b"), extra_lead_validation=(),
          extra_hit_test=(), short_run=False, ragged=False):
    p = {name: tmp_path / name for name in
         ("hitval", "specval", "leadval", "hittest", "spectest", "leadtest")}

    for t in hit_val_tasks:
        for c in (A, B):
            for s in SEEDS:
                n = HIT_PASSERS.get(t, {}).get(c, 3)
                _hit_run(p["hitval"], t, c, s, n)
    if ragged:
        _hit_run(p["hitval"], "parp1", A, 7, 5)
    for t in ("6nzp_7uyt", "6nzp_5ut5"):
        for c in (A, B):
            for s in SEEDS:
                _spec_run(p["specval"], t, c, s, 3.0)
    for target, idx in tuple(LEAD_VALIDATION) + tuple(extra_lead_validation):
        for c in (A, B):
            for s in SEEDS:
                _lead_run(p["leadval"], target, idx, c, s)

    for t in ("braf", "jak2") + tuple(extra_hit_test):
        for s in SEEDS:
            _hit_run(p["hittest"], t, hit_test_combo, s, 4,
                     n_rows=N_ROWS - 1 if short_run and t == "braf" else N_ROWS)
    for t in ("6nzp_4l00", "6nzp_5khw", "6nzp_7uyw"):
        for s in SEEDS:
            _spec_run(p["spectest"], t, spec_test_combo, s, 2.5)
    for target, idx in LEAD_TEST:
        for s in SEEDS:
            _lead_run(p["leadtest"], target, idx, lead_test_combo, s)
    return p


def invoke(tmp_path, p, extra=()):
    out = tmp_path / "rows.json"
    args = [
        sys.executable, TOOL, "--json", str(out),
        "--hit-budget", str(N_ROWS), "--lead-budget", str(N_ROWS),
        "--spec-budget", str(N_ROWS),
        "--hit-validation", "parp1", str(p["hitval"] / "parp1"),
        "--hit-validation", "fa7", str(p["hitval"] / "fa7"),
        "--hit-validation", "5ht1b", str(p["hitval"] / "5ht1b"),
        "--spec-validation", "6nzp_7uyt", str(p["specval"] / "6nzp_7uyt"),
        "--spec-validation", "6nzp_5ut5", str(p["specval"] / "6nzp_5ut5"),
        "--lead-validation", str(p["leadval"]),
        "--hit-test", str(p["hittest"]),
        "--spec-test", str(p["spectest"]),
        "--lead-test", str(p["leadtest"]),
    ]
    r = subprocess.run(args + list(extra), capture_output=True, text=True, cwd=REPO)
    doc = json.loads(out.read_text()) if out.exists() and r.returncode == 0 else None
    return r, doc


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("baseline")
    r, doc = invoke(tmp, build(tmp))
    assert r.returncode == 0, r.stderr
    return doc


# ----------------------------------------------------------------- the selection rules

def test_figure2_selects_on_the_other_validation_tasks(baseline):
    """parp1's Figure 2 cell uses the configuration fa7 and 5ht1b prefer, not its own.

    This is the only thing that separates Figure 2 from Figure 4, and getting it wrong
    produces a table of plausible numbers that is simply a second copy of Figure 4.
    """
    cell = baseline["categories"]["hit"]["figure2"]["Hit parp1"]
    assert tuple(cell["config"]) == B
    assert cell["value"] == pytest.approx(100.0 * HIT_PASSERS["parp1"][B] / N_ROWS)


def test_figure4_selects_on_the_task_itself(baseline):
    cell = baseline["categories"]["hit"]["figure4"]["Hit parp1"]
    assert tuple(cell["config"]) == A
    assert cell["value"] == pytest.approx(100.0 * HIT_PASSERS["parp1"][A] / N_ROWS)
    assert cell["value"] > baseline["categories"]["hit"]["figure2"]["Hit parp1"]["value"]


def test_figure3_selects_one_configuration_for_the_whole_category(baseline):
    f3 = baseline["categories"]["hit"]["figure3"]
    assert tuple(f3["selected_config"]) == B
    assert f3["n_tied"] == 1


def test_figure3_values_come_from_the_test_tree(baseline):
    """4 of 10 molecules pass on every held-out hit run, so both columns are 0.40."""
    row = baseline["paper_rows"]["figure3"]
    assert row["Hit braf"] == pytest.approx(0.40)
    assert row["Hit jak2"] == pytest.approx(0.40)
    assert row["Hit Avg"] == pytest.approx(0.40)


# ----------------------------------------------------------------------------- units

def test_hit_is_a_fraction_not_a_percent(baseline):
    """`metric_hit_rate` returns a percent; the paper's figures are fractions.

    A row that quietly reported 40.0 where the published rows print 0.40 would put
    REINVENT4 a hundredfold ahead of every method in the table.
    """
    assert baseline["categories"]["hit"]["figure3"]["per_task"]["Hit braf"]["mean"] == \
        pytest.approx(40.0)
    assert baseline["paper_rows"]["figure3"]["Hit braf"] == pytest.approx(0.40)
    assert baseline["paper_rows"]["figure3"]["Spec Avg"] == pytest.approx(2.5)


# ------------------------------------------------------------------------------ ties

def test_an_all_fallback_lead_grid_reports_its_tie(baseline):
    """Every lead run falls back, so every configuration scores alike.

    An argmax printed without the tie would read as a selection that was never made.
    The tie must be reported, and -- because the cells are identical -- reported as not
    having changed the number.
    """
    lead = baseline["categories"]["lead"]
    assert lead["figure3"]["n_tied"] == lead["n_configs"] == 2
    for cell in lead["figure2"].values():
        assert cell["n_tied"] == 2
        assert cell["tie_breaks_the_number"] is False
    # and the value is the seed molecule's own docking score, from actives.csv
    from benchmark.actives_loader import lead_seed_ds
    assert baseline["paper_rows"]["figure2"]["Lead 5ht1b seed0"] == \
        pytest.approx(lead_seed_ds("5ht1b", 0))


def test_every_held_out_lead_run_is_counted_as_a_fallback(baseline):
    fb = baseline["categories"]["lead"]["fallback_test"]
    assert len(fb) == len(LEAD_TEST)
    assert all(n_fb == n_run for n_fb, n_run in fb.values())


# -------------------------------------------------------------------------- refusals

def test_a_test_tree_at_an_unselected_configuration_is_refused(tmp_path):
    """The Section 3.3 check. The grid selects B; these runs were made at A."""
    r, _ = invoke(tmp_path, build(tmp_path, hit_test_combo=A))
    assert r.returncode == 2
    assert "does not select" in r.stderr
    assert "128" in r.stderr


def test_a_held_out_lead_task_in_the_validation_roots_is_refused(tmp_path):
    """parp1 molecule 2 is held out although molecules 0 and 1 are not."""
    r, _ = invoke(tmp_path, build(tmp_path, extra_lead_validation=(("parp1", 2),)))
    assert r.returncode == 2
    assert "Lead parp1 seed2" in r.stderr


def test_a_validation_task_in_the_test_tree_is_refused(tmp_path):
    r, _ = invoke(tmp_path, build(tmp_path, extra_hit_test=("parp1",)))
    assert r.returncode == 2
    assert "not a held-out task" in r.stderr


def test_a_partial_validation_grid_is_refused(tmp_path):
    r, _ = invoke(tmp_path, build(tmp_path, hit_val_tasks=("parp1", "fa7")))
    assert r.returncode == 2
    assert "missing Hit 5ht1b" in r.stderr


def test_a_short_run_is_refused(tmp_path):
    r, _ = invoke(tmp_path, build(tmp_path, short_run=True))
    assert r.returncode == 2
    assert "did not spend their budget" in r.stderr


def test_a_ragged_seed_set_is_refused(tmp_path):
    r, _ = invoke(tmp_path, build(tmp_path, ragged=True))
    assert r.returncode == 2
    assert "one seed set" in r.stderr


def test_two_configurations_in_one_test_tree_are_refused(tmp_path):
    """Lead ties 2 ways here, so the Section 3.3 check alone would let this through."""
    p = build(tmp_path)
    for s in SEEDS:
        _lead_run(p["leadtest"], "jak2", 2, A, s)
    r, _ = invoke(tmp_path, p)
    assert r.returncode == 2
    assert "more than one configuration" in r.stderr


# ------------------------------------------------------------------------- the page

def _render(tmp_path, rows_path):
    return subprocess.run(
        [sys.executable, RENDER, "--paper", PAPER_ROWS, "--ours", str(rows_path),
         "--out-html", str(tmp_path / "p.html"), "--out-md", str(tmp_path / "p.md")],
        capture_output=True, text=True, cwd=REPO,
    )


def test_the_transcribed_rows_reproduce_their_own_category_averages(tmp_path, baseline):
    """The published rows were read off a figure by eye; this is the checksum.

    Each row's Hit/Lead/Spec Avg is recomputed from that row's own per-task cells. A
    misread digit in a cell moves its category mean, so this catches most slips. It
    cannot catch one that leaves the mean unchanged, and it says nothing about whether
    the paper is right.
    """
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps(baseline))
    r = _render(tmp_path, rows)
    assert r.returncode == 0, r.stderr
    worst = float(r.stdout.strip().rsplit("=", 1)[-1])
    assert worst < 0.01, r.stdout
    assert (tmp_path / "p.html").exists() and (tmp_path / "p.md").exists()


def test_the_renderer_refuses_a_column_mismatch(tmp_path, baseline):
    doc = json.loads(json.dumps(baseline))
    doc["paper_rows"]["figure3"].pop("Hit jak2")
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps(doc))
    r = _render(tmp_path, rows)
    assert r.returncode == 2
    assert "Hit jak2" in r.stderr


def test_every_published_row_covers_every_column():
    with open(PAPER_ROWS, encoding="utf-8") as fh:
        paper = json.load(fh)
    for figure, columns in paper["columns"].items():
        for name, row in paper[figure].items():
            assert sorted(row) == sorted(columns), f"{figure}/{name}"


# ------------------------------------------- the lead rule this tool applies (2026-12-26)
#
# Until 2026-12-26 this tool scored lead through `analyze_lead_screen.score_run`, whose
# default applies the per-target HIT docking floor. The 2026-12-21 metric change removed
# that floor and the tool had not followed, so the emitted row was computed with a filter
# the benchmark no longer has. Job 504826 measured it: the Mol2Mol test row read 9.5000
# instead of 9.7704, seven of its 27 runs forced into fallback by a bar their own seed
# molecules do not clear. These tests fail if the floor comes back.

def _lead_rows(triples, n_rows=N_ROWS):
    """history rows from (dock, similarity, smiles), padded with inert passers."""
    rows = [f"{i},{smi},0.80,3.00,{dock:.2f},{sim:.2f}"
            for i, (dock, sim, smi) in enumerate(triples, start=1)]
    rows += [f"{i},CCO,0.80,3.00,0.10,0.90" for i in range(len(rows) + 1, n_rows + 1)]
    return rows


def _lead_tree(root, target, idx, combo, seed, triples, n_rows=N_ROWS):
    d = (root / f"exp-{combo[0]}-{combo[1]}-{combo[2]}" / "sim_thr-0.6"
         / f"start_mol_idx-{idx}" / target / f"seed-{seed}")
    _write(d, "oracle_calls,smiles,qed,raw_sa,raw_vina,raw_similarity",
           _lead_rows(triples, n_rows), combo)


def _parp1_bracket():
    """(seed docking score, hit floor, a value strictly between them) for parp1 [2].

    The whole point of the 2026-12-21 change is that this bracket is non-empty for 13 of
    the 15 lead tasks: the seed sits BELOW the floor its own task would impose.
    """
    from benchmark.actives_loader import lead_seed_ds
    from benchmark.tasks import HIT_DOCKING_THRESHOLDS
    seed_ds = float(lead_seed_ds("parp1", 2))
    floor = float(list(HIT_DOCKING_THRESHOLDS["parp1"])[0])
    assert seed_ds < floor, (
        f"parp1 [2]'s seed docks at {seed_ds} and its hit floor is {floor}; these tests "
        "need the seed BELOW the floor, which is the condition the metric change is about"
    )
    return seed_ds, floor, (seed_ds + floor) / 2.0


def test_the_lead_cell_is_scored_without_the_hit_docking_floor(tmp_path):
    """A molecule that beats its seed but not the target's hit floor must be REPORTED."""
    from reinvent4.tools.paper_tables import collect_lead

    seed_ds, _floor, win = _parp1_bracket()
    root = tmp_path / "t"
    _lead_tree(root, "parp1", 2, A, 0, [(win, 0.90, "CCO")])

    cells, short, _attrib, _disp, paper = collect_lead([str(root)], N_ROWS)
    assert short == []
    assert cells[("parp1", 2)][A][0] == pytest.approx(win), (
        "the reported cell must be the molecule the run found, not its seed")
    assert paper[("parp1", 2)][A][0] == pytest.approx(seed_ds), (
        "the superseded rule must still be computed, and must still floor this run")


def test_the_lead_attribution_counts_partition_the_runs(tmp_path):
    """earned + seed-win + no-improve = runs, with one run of each kind."""
    from benchmark.actives_loader import lead_seed_smiles
    from reinvent4.tools.paper_tables import collect_lead

    seed_ds, _floor, win = _parp1_bracket()
    root = tmp_path / "t"
    _lead_tree(root, "parp1", 2, A, 0, [(win, 0.90, "CCO")])
    _lead_tree(root, "parp1", 2, A, 1,
               [(seed_ds + 0.30, 1.00, lead_seed_smiles("parp1", 2))])
    _lead_tree(root, "parp1", 2, A, 2, [(0.50, 0.90, "CCO")])

    _cells, _short, attrib, _disp, _paper = collect_lead([str(root)], N_ROWS)
    earned, seed_win, no_improve, runs = attrib[("parp1", 2)]
    assert (earned, seed_win, no_improve, runs) == (1, 1, 1, 3)
    assert earned + seed_win + no_improve == runs


def test_a_seed_redocking_above_its_reference_is_not_counted_as_earned(tmp_path):
    """The failure the attribution exists for: 42 of 42 RNN improvements were this."""
    from benchmark.actives_loader import lead_seed_ds, lead_seed_smiles
    from reinvent4.tools.paper_tables import collect_lead

    seed_ds = float(lead_seed_ds("parp1", 2))
    root = tmp_path / "t"
    _lead_tree(root, "parp1", 2, A, 0,
               [(seed_ds + 0.40, 1.00, lead_seed_smiles("parp1", 2))])

    cells, _short, attrib, _disp, _paper = collect_lead([str(root)], N_ROWS)
    earned, seed_win, no_improve, runs = attrib[("parp1", 2)]
    assert (earned, seed_win, no_improve, runs) == (0, 1, 0, 1)
    # the score still moves -- which is exactly why the count is needed beside it
    assert cells[("parp1", 2)][A][0] == pytest.approx(seed_ds + 0.40)


def test_the_emitted_row_carries_the_attribution_and_the_superseded_rule(baseline):
    lead = baseline["categories"]["lead"]

    assert len(lead["attribution_test"]) == len(LEAD_TEST)
    assert len(lead["attribution_validation"]) == len(LEAD_VALIDATION)
    for name, v in lead["attribution_test"].items():
        assert v["earned"] + v["seed_win"] + v["no_improve"] == v["runs"], name

    assert len(lead["paper_rule_test"]) == len(LEAD_TEST)
    assert "paper_rule_test_mean" in lead
    # reported, never selected on: the row the renderer reads holds no such column
    assert not any("paper_rule" in k for k in baseline["paper_rows"]["figure3"])


def test_the_two_lead_scorers_agree_on_the_score(tmp_path):
    """Two implementations of one rule, pinned.

    `score_lead_qedsa.score_run_qedsa` filters on QED/SA/similarity, takes the max and
    falls back to the seed. `analyze_lead_screen.score_run(floor="seed")` adds
    `docking >= seed_ds` to the filter and takes the max. Both equal
    `max(seed_ds, best passer)`. Job 471684 compared them on all 81 lead Phase 2 runs
    and found no disagreement; that was a one-off, and this is the pin.
    """
    from benchmark.actives_loader import lead_seed_smiles
    from reinvent4.tools.analyze_lead_screen import FLOOR_SEED, score_run
    from reinvent4.tools.score_lead_qedsa import score_run_qedsa

    seed_ds, _floor, win = _parp1_bracket()
    cases = {
        "beats the seed, below the hit floor": [(win, 0.90, "CCO")],
        "beats nothing": [(0.50, 0.90, "CCO")],
        "the seed itself, re-docked higher": [(seed_ds + 0.30, 1.00,
                                               lead_seed_smiles("parp1", 2))],
        "docks superbly but is too dissimilar": [(20.00, 0.10, "CCO")],
        "ties the seed exactly": [(seed_ds, 0.90, "CCO")],
    }
    for i, (why, triples) in enumerate(cases.items()):
        root = tmp_path / f"case{i}"
        _lead_tree(root, "parp1", 2, A, 0, triples)
        h = str(next(root.rglob("history.csv")))
        new = score_run_qedsa(h, "parp1", 2)[0]
        old = score_run(h, "parp1", 2, floor=FLOOR_SEED)[0]
        assert new == pytest.approx(old), f"{why}: qedsa {new} vs seed-floor {old}"
