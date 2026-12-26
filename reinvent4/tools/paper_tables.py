#!/usr/bin/env python3
"""The REINVENT4 row of the paper's Figures 2, 3 and 4 (arXiv:2610.19011).

    python reinvent4/tools/paper_tables.py \
        --hit-validation  parp1 '<glob>' --hit-validation fa7 '<glob>' \
        --hit-validation  5ht1b '<glob>' \
        --spec-validation 6nzp_7uyt '<glob>' --spec-validation 6nzp_5ut5 '<glob>' \
        --lead-validation '<glob>' --lead-validation '<glob>' \
        --hit-test <root> --spec-test <root> --lead-test <root> \
        --json rows.json

The paper reports the same 25 tasks three times, under three different hyperparameter
selection rules. This file implements the three rules over the grids this project has
already run, so our row is produced by the paper's protocol rather than by whichever
number happened to be at hand.

    Figure 2  validation, LEAVE-ONE-OUT selection. For validation task t, the
              configuration is the one maximising the mean over the OTHER validation
              tasks in t's category; t's own score is then reported at it.

    Figure 3  TEST leaderboard. One configuration per category, maximising the mean over
              ALL validation tasks in the category, applied to every test task. Test
              scores take no part in the selection.

    Figure 4  validation, PER-TASK-BEST selection. For task t the configuration is the
              one maximising t's own score -- the paper's "extended oracle-call regime",
              a ceiling rather than a protocol.

Figures 2 and 4 are read off the validation grids. Figure 3 needs runs that were made at
the selected configuration, which is why this file does not merely read the Phase 2 trees
but CHECKS them: a test tree whose `config.json` is not the configuration the validation
grid selects is refused. That check is the whole content of "hyperparameters selected per
Section 3.3", and nothing else in this repo performs it.

**No metric is defined here.** Hit and spec go through `score_phase2.score_run`, lead
through `score_lead_qedsa.score_run_qedsa` -- the same two functions the leaderboard
numbers are computed with. The only arithmetic this file adds is the mean over seeds,
the mean over tasks, and the argmax.

THE LEAD SCORER CHANGED 2026-12-26. It was `analyze_lead_screen.score_run`, whose
default `floor="hit"` applies the per-target HIT docking floor -- `parp1` 10.00, `fa7`
8.50, `5ht1b` 8.7845 -- on top of QED, SA and similarity. The 2026-12-21 metric change
removed that floor, and this file had not followed. Job 504826 measured the cost on the
three lead Phase 2 roots: the RNN rows moved 8.8111 -> 8.8481, and the **Mol2Mol row
moved 9.5000 -> 9.7704**, seven of its 27 runs having been forced into fallback by a bar
their own seed molecules do not clear. `parp1` [2] lost about 1.5 kcal/mol on all three
seeds that way.

The superseded rule is still computed, as `paper_rule_test` -- the published rows in
`benchmark/paper_figure_rows.json` were produced with the floor in, so that is the only
number comparable with them. It is reported and never selected on.

TWO ROWS, NOT ONE. `--method` labels the row. Since 2026-12-26 REINVENT4 enters the
leaderboard as `REINVENT4-RNN` and `REINVENT4-Mol2Mol`, which are different models and
are not combined; every root argument is optional, so a lead-only Mol2Mol row is one
invocation with `--lead-validation` and `--lead-test` alone.

WHAT A LEAD CELL IS MADE OF IS PRINTED BESIDE IT. `attribution_{validation,test}` splits
every run into `earned` (a molecule the generator produced beat the seed), `seed_win`
(the seed itself was resampled and re-docked above its own stored reference) and
`no_improve` (the run reported its seed's score). The counts partition the runs. Without
them a cell reading 8.848 with `earned 0` is indistinguishable from one a model earned,
and on the REINVENT RNN that is exactly the case: 42 of 42 recorded improvements were
the seed re-docking (job 487250).

TIES ARE NOT HIDDEN. On lead every configuration scores identically, because every run
falls back to its seed molecule's docking score, so "the argmax" is a 24-way tie and an
argmax reported without that fact would read as a selection that was never made. Every
selection records how many configurations tied and the spread of the reported value
across the tied set; when that spread is zero the tie-break cannot have changed a number,
and the output says so.

Units follow the paper: hit is a FRACTION of the budget, where `metric_hit_rate` returns
a percent. The percent is kept in the JSON beside it.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmark.splits import (  # noqa: E402
    HIT_BUDGET,
    HIT_TEST_TARGETS,
    HIT_VALIDATION_TARGETS,
    LEAD_BUDGET,
    LEAD_TEST_TASKS,
    LEAD_VALIDATION_TASKS,
    SPEC_BUDGET,
    SPEC_TEST_ANTITARGETS,
    SPEC_VALIDATION_ANTITARGETS,
)
from reinvent4.tools.analyze_lead_screen import RUN_RE  # noqa: E402
from reinvent4.tools.analyze_lead_screen import score_run as lead_score_run_paper  # noqa: E402
from reinvent4.tools.analyze_sweep import config_key  # noqa: E402
from reinvent4.tools.score_lead_qedsa import score_run_qedsa  # noqa: E402
from reinvent4.tools.score_phase2 import score_run as hs_score_run  # noqa: E402
from reinvent4.tools.validation_cells import SEED_RE, cell_stats, split_key  # noqa: E402

# Two configurations count as tied when their means are equal as floats. The grids are
# means of the same seeds through the same code, so a genuine tie is bit-identical (the
# lead grid's 24-way tie is), and a near-miss is a real difference however small.
TIE_ABS_TOL = 1e-12

CATEGORIES = ("hit", "lead", "spec")


# ---- task identity ------------------------------------------------------------------
# The paper's column order is alphabetical within each category, and sorting reproduces
# it exactly for all three: 5ht1b/fa7/parp1, (5ht1b,0)...(parp1,1), 5ut5/7uyt.

def validation_tasks(category: str) -> tuple:
    return {
        "hit": tuple(sorted(HIT_VALIDATION_TARGETS)),
        "lead": tuple(sorted(LEAD_VALIDATION_TASKS)),
        "spec": tuple(sorted(SPEC_VALIDATION_ANTITARGETS)),
    }[category]


def test_tasks(category: str) -> tuple:
    return {
        "hit": tuple(sorted(HIT_TEST_TARGETS)),
        "lead": tuple(sorted(LEAD_TEST_TASKS)),
        "spec": tuple(sorted(SPEC_TEST_ANTITARGETS)),
    }[category]


def label(category: str, task) -> str:
    """The paper's column heading for a task."""
    if category == "hit":
        return f"Hit {task}"
    if category == "lead":
        return f"Lead {task[0]} seed{task[1]}"
    return f"Spec 6nzp {task}"


BUDGET = {"hit": HIT_BUDGET, "lead": LEAD_BUDGET, "spec": SPEC_BUDGET}
METRIC = {
    "hit": "hit rate (fraction of the 3000-call budget satisfying H)",
    "lead": ("top-1 docking among QED/SA/similarity passers, seed-score fallback "
             "(kcal/mol). NO docking floor -- removed 2026-12-21"),
    "spec": "mean top-10 (docking - antitarget docking) margin (kcal/mol)",
}


# ---- collection ---------------------------------------------------------------------

def _histories(roots) -> list:
    out = []
    for root in roots:
        for base in sorted(glob.glob(root)) or ([root] if os.path.isdir(root) else []):
            out.extend(glob.glob(os.path.join(base, "**", "history.csv"), recursive=True))
    return sorted(set(out))


def _key_and_seed(history: str):
    """((sigma, batch, bucket), seed) for one run, both read from what it wrote."""
    cfg_path = os.path.join(os.path.dirname(history), "config.json")
    m = SEED_RE.search(history)
    if not os.path.exists(cfg_path) or m is None:
        return None, None
    with open(cfg_path, encoding="utf-8") as fh:
        return config_key(json.load(fh)), int(m.group(1))


def collect_hit_spec(category: str, task_roots: dict, budget: int):
    """(cells, short, shards) for a hit or spec grid or Phase 2 tree.

    `cells[task][combo][seed] = value`. `task_roots` maps the task name to its roots, so
    this serves both the sweeps (one job per task) and a Phase 2 tree (one shard dir per
    task).
    """
    cells: dict = {}
    short: list = []
    shards: set = set()
    for name, roots in task_roots.items():
        # Key by the SPLIT key, not by the directory name: a spec run lives under
        # `6nzp_7uyt` but the split, the column heading and `constraints_for` are all
        # properties of `7uyt`. Keying by the directory would put the validation grid
        # and the test tree in two different namespaces.
        task = split_key(category, name)
        for h in _histories(roots):
            key, seed = _key_and_seed(h)
            if key is None:
                continue
            value, n_rows = hs_score_run(h, category, task, budget)
            if value is None:
                continue
            if n_rows != budget:
                short.append((h, n_rows))
                continue
            cells.setdefault(task, {}).setdefault(key, {})[seed] = value
            shards.add(os.path.dirname(h))
    return cells, short, shards


def attribution(rec) -> dict:
    """`[earned, seed_win, no_improve, runs]` -> the named dict that goes in the JSON."""
    earned, seed_win, no_improve, runs = rec
    return {"earned": earned, "seed_win": seed_win, "no_improve": no_improve,
            "runs": runs}


def collect_lead(roots, budget: int):
    """(cells, short, attrib, dispositions, paper_cells) for a lead grid or Phase 2 tree.

    `cells[(target, idx)][combo][seed] = score` under the CURRENT lead rule,
    `score_lead_qedsa.score_run_qedsa`: QED, SA and similarity, **no docking floor**,
    seed-score fallback. The floor was removed on 2026-12-21 at the user's instruction,
    because 13 of the 15 lead seeds sit below their own target's floor, so the old rule
    asked every run to beat a bar its own starting molecule fails.

    `paper_cells` is the same shape under the SUPERSEDED rule
    (`analyze_lead_screen.score_run`, `floor="hit"`). It is kept because the published
    rows in `benchmark/paper_figure_rows.json` were produced with that floor in, so a
    comparison against them needs both numbers. **Nothing selects on `paper_cells`** --
    it is reported, never argmaxed.

    `attrib[(target, idx)] = [earned, seed_win, no_improve, runs]` replaces the old
    two-element fallback count. `no_improve` alone cannot be read as "the model found
    nothing", because its complement is not "the model found something": the seed sits
    in the passer set at its own docking score, and a non-deterministic re-dock can put
    it above its stored reference with no new molecule involved. On the REINVENT RNN
    that was every single recorded improvement (job 487250, 42 of 42).

    The lead task is the (target, start molecule) PAIR -- `parp1` is a validation task at
    molecules 0 and 1 and a held-out one at molecule 2 -- so keying by target would
    silently pool a test task into a validation grid.
    """
    cells: dict = {}
    paper_cells: dict = {}
    short: list = []
    attrib: dict = {}
    disp: dict = {}
    for h in _histories(roots):
        m = RUN_RE.search(h)
        if m is None:
            continue
        task = (m.group(2), int(m.group(1)))
        key, seed = _key_and_seed(h)
        if key is None:
            continue
        got = score_run_qedsa(h, task[0], task[1])
        if got is None:
            continue
        score, improved, _n_pass, n_rows, _sim, winner_is_seed = got
        if n_rows != budget:
            short.append((h, n_rows))
            continue
        cells.setdefault(task, {}).setdefault(key, {})[seed] = score

        # Three states, not two. `winner_is_seed` is None on a fallback and False only
        # when a generated molecule won, so this tests `is False` rather than `not`.
        rec = attrib.setdefault(task, [0, 0, 0, 0])
        if improved and winner_is_seed is False:
            rec[0] += 1
        elif improved:
            rec[1] += 1
        else:
            rec[2] += 1
        rec[3] += 1

        old = lead_score_run_paper(h, task[0], task[1])
        if old is not None:
            paper_cells.setdefault(task, {}).setdefault(key, {})[seed] = float(old[0])

        d = os.path.join(os.path.dirname(h), "inception_seed.json")
        if os.path.exists(d):
            with open(d, encoding="utf-8") as fh:
                disp.setdefault(task, set()).add(json.load(fh).get("disposition", "?"))
    return cells, short, attrib, disp, paper_cells


# ---- the three selection rules ------------------------------------------------------

def mean_over(means: dict, combo, tasks) -> float:
    return statistics.mean(means[t][combo] for t in tasks)


def argmax_set(means: dict, combos, tasks) -> tuple:
    """(sorted tied configurations, the winning mean) for one selection."""
    scored = {c: mean_over(means, c, tasks) for c in combos}
    best = max(scored.values())
    tied = sorted(c for c in combos if math.isclose(scored[c], best, rel_tol=0.0,
                                                    abs_tol=TIE_ABS_TOL))
    return tied, best


def break_tie(tied: list, prefer=None):
    """The configuration to name when several tie.

    `prefer` is the configuration the Phase 2 runs were actually made at. When the tie
    includes it, naming anything else would print a configuration no run used -- on lead
    all 24 tie, so `tied[0]` is `(128, 8, 25)` while every number in the row came out of
    `(512, 8, 1000)`. Otherwise the first in canonical order, which is arbitrary but
    deterministic, and every caller reports the tie width beside it.
    """
    if prefer is not None and prefer in tied:
        return prefer
    return tied[0]


def selection(means: dict, combos, selecting_tasks, reported_task, prefer=None) -> dict:
    """One cell of Figure 2 or 4: which configuration, what it scores, how big the tie."""
    tied, best = argmax_set(means, combos, selecting_tasks)
    values = [means[reported_task][c] for c in tied]
    chosen = break_tie(tied, prefer)
    return {
        "config": list(chosen),
        "value": means[reported_task][chosen],
        "selection_mean": best,
        "n_tied": len(tied),
        "tie_value_min": min(values),
        "tie_value_max": max(values),
        "tie_breaks_the_number": max(values) - min(values) > TIE_ABS_TOL,
    }


# ---- refusals -----------------------------------------------------------------------

def check_grid(category: str, cells: dict, tasks) -> list:
    """Every refusal a validation grid can earn, as a list of messages."""
    problems = []
    missing = [t for t in tasks if t not in cells]
    if missing:
        problems.append(
            f"{category}: the validation grid is missing "
            f"{', '.join(label(category, t) for t in missing)}. A grid over a subset of "
            f"the validation tasks selects on a different quantity than the protocol."
        )
        return problems
    # A HELD-OUT task sitting in the validation roots is the leak benchmark/splits.py
    # exists to prevent, and it is invisible to the check above, which only looks for
    # what it expects. On lead it is also easy to cause: the split is by (target, start
    # molecule) pair, so a glob that catches `parp1` catches molecule 2 as well.
    extra = sorted(t for t in cells if t not in set(tasks))
    if extra:
        problems.append(
            f"{category}: the validation roots contain "
            f"{', '.join(label(category, t) for t in extra)}, which "
            f"{'is' if len(extra) == 1 else 'are'} not {category} validation task"
            f"{'' if len(extra) == 1 else 's'}."
        )
        return problems
    per_task_combos = {t: set(cells[t]) for t in tasks}
    common = set.intersection(*per_task_combos.values())
    if not common:
        problems.append(f"{category}: no configuration is present on every validation task.")
        return problems
    partial = sorted(set().union(*per_task_combos.values()) - common)
    if partial:
        problems.append(
            f"{category}: {len(partial)} configuration(s) are not present on every "
            f"validation task: {partial}. Selecting over a ragged grid compares means "
            f"taken over different task sets."
        )
    seed_sets = {tuple(sorted(cells[t][c])) for t in tasks for c in common}
    if len(seed_sets) != 1:
        problems.append(
            f"{category}: cells do not share one seed set, so their means are not "
            f"comparable: {sorted(seed_sets)}"
        )
    return problems


# ---- assembly -----------------------------------------------------------------------

def category_block(category: str, val_cells: dict, test_cells: dict, test_config_keys: set,
                   budget: int) -> dict:
    """Figures 2, 3 and 4 for one category, or a dict carrying the refusals."""
    vtasks = list(validation_tasks(category))
    ttasks = list(test_tasks(category))

    problems = check_grid(category, val_cells, vtasks)
    if problems:
        return {"refusals": problems}

    combos = sorted(set.intersection(*(set(val_cells[t]) for t in vtasks)))
    stats = {t: {c: cell_stats(val_cells[t][c]) for c in combos} for t in vtasks}
    means = {t: {c: stats[t][c]["mean"] for c in combos} for t in vtasks}

    prefer = next(iter(test_config_keys)) if len(test_config_keys) == 1 else None

    fig2 = {}
    fig4 = {}
    for t in vtasks:
        others = [o for o in vtasks if o != t]
        if not others:
            problems.append(f"{category}: only one validation task, so there is no "
                            f"leave-one-out selection to make.")
            continue
        fig2[label(category, t)] = selection(means, combos, others, t, prefer)
        fig4[label(category, t)] = selection(means, combos, [t], t, prefer)

    # --- Figure 3: one configuration for the whole category ------------------------
    tied, best = argmax_set(means, combos, vtasks)
    selected = break_tie(tied, prefer)
    fig3 = {
        "selected_config": list(selected),
        "selection_mean": best,
        "n_tied": len(tied),
        "tied_configs": [list(c) for c in tied],
        "per_task": {},
    }

    missing = [t for t in ttasks if t not in test_cells]
    if missing:
        problems.append(
            f"{category}: the test tree has no run for "
            f"{', '.join(label(category, t) for t in missing)}."
        )
    extra = [t for t in test_cells if t not in ttasks]
    if extra:
        problems.append(
            f"{category}: the test tree contains {extra}, which is not a held-out task. "
            f"A validation task scored into a leaderboard row is the leak "
            f"benchmark/splits.py exists to prevent."
        )
    # The protocol check: the runs must have been made at a configuration the validation
    # grid selects. Everything else in this file is arithmetic; this is the claim.
    not_selected = sorted(k for k in test_config_keys if k not in set(tied))
    if not_selected:
        problems.append(
            f"{category}: the test runs were made at {not_selected}, which the validation "
            f"grid does not select (it selects {[list(c) for c in tied]}, mean {best:.4f}). "
            f"These are not Figure 3 numbers for this grid."
        )
    # One leaderboard row is one configuration. Averaging two of them together would be
    # a number no protocol asks for, and under lead's 24-way tie the check above would
    # not catch it.
    if len(test_config_keys) > 1:
        problems.append(
            f"{category}: the test tree holds more than one configuration "
            f"{sorted(test_config_keys)}. A leaderboard row is one configuration."
        )
    if problems:
        return {"refusals": problems}

    for t in ttasks:
        per_seed = {}
        for c in test_cells[t]:
            per_seed.update(test_cells[t][c])
        fig3["per_task"][label(category, t)] = cell_stats(per_seed)

    return {
        "validation_tasks": [label(category, t) for t in vtasks],
        "test_tasks": [label(category, t) for t in ttasks],
        "budget": budget,
        "metric": METRIC[category],
        "n_configs": len(combos),
        "configs": [list(c) for c in combos],
        "seeds": sorted(next(iter(val_cells[vtasks[0]].values()))),
        "cells": {label(category, t): {str(list(c)): stats[t][c] for c in combos}
                  for t in vtasks},
        "figure2": fig2,
        "figure3": fig3,
        "figure4": fig4,
    }


def averages(block: dict, figure: str) -> float:
    if figure == "figure3":
        return statistics.mean(v["mean"] for v in block["figure3"]["per_task"].values())
    return statistics.mean(v["value"] for v in block[figure].values())


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--hit-validation", action="append", nargs="+", default=[],
                    metavar=("TARGET", "ROOT"))
    ap.add_argument("--spec-validation", action="append", nargs="+", default=[],
                    metavar=("TASK", "ROOT"))
    ap.add_argument("--lead-validation", action="append", default=[], metavar="ROOT")
    ap.add_argument("--hit-test", default=None, help="the Phase 2 hit root")
    ap.add_argument("--spec-test", default=None, help="the Phase 2 spec root")
    ap.add_argument("--lead-test", default=None, help="the Phase 2 lead root")
    ap.add_argument("--method", default="REINVENT4", help="the row label")
    # One per category, each defaulting to the budget benchmark/splits.py fixes. They
    # exist so the tests can drive the whole tool on ten-row fixtures instead of 3000-row
    # ones. `paper_tables.slurm` never passes them, and a tree scored at anything other
    # than the default is not a leaderboard number -- which is why the budget is printed
    # with every category below.
    ap.add_argument("--hit-budget", type=int, default=HIT_BUDGET)
    ap.add_argument("--lead-budget", type=int, default=LEAD_BUDGET)
    ap.add_argument("--spec-budget", type=int, default=SPEC_BUDGET)
    ap.add_argument("--json", dest="json_out", default=None)
    ap.add_argument("--jobs", default="", help="job ids, printed in the provenance line")
    args = ap.parse_args()

    budgets = {"hit": args.hit_budget, "lead": args.lead_budget, "spec": args.spec_budget}
    out: dict = {"method": args.method, "jobs": args.jobs, "budgets": budgets,
                 "categories": {}}
    shorts: list = []

    # --- hit and spec ---------------------------------------------------------------
    for category, spec_args, test_root in (
        ("hit", args.hit_validation, args.hit_test),
        ("spec", args.spec_validation, args.spec_test),
    ):
        # A row need not cover every family. REINVENT4-Mol2Mol is a lead-only row, so a
        # category with no roots at all is absent from the output rather than refused --
        # which is different from a category whose grid is INCOMPLETE, still a refusal.
        if not spec_args and not test_root:
            continue
        vroots = {t[0]: list(t[1:]) for t in spec_args}
        val_cells, short, _ = collect_hit_spec(category, vroots, budgets[category])
        shorts.extend(short)

        test_cells: dict = {}
        test_keys: set = set()
        if test_root:
            shard_roots = {
                os.path.basename(d): [d]
                for d in sorted(glob.glob(os.path.join(test_root, "*")))
                if os.path.isdir(d)
            }
            test_cells, tshort, _ = collect_hit_spec(category, shard_roots, budgets[category])
            shorts.extend(tshort)
            test_keys = {c for t in test_cells for c in test_cells[t]}
        out["categories"][category] = category_block(
            category, val_cells, test_cells, test_keys, budgets[category]
        )

    # --- lead -------------------------------------------------------------------------
    if not args.lead_validation and not args.lead_test:
        lead_val, short, at_val = {}, [], {}
    else:
        lead_val, short, at_val, _, _ = collect_lead(args.lead_validation,
                                                     budgets["lead"])
    shorts.extend(short)
    lead_test: dict = {}
    lead_keys: set = set()
    at_test: dict = {}
    disp_test: dict = {}
    paper_test: dict = {}
    if args.lead_test:
        lead_test, tshort, at_test, disp_test, paper_test = collect_lead(
            [args.lead_test], budgets["lead"])
        shorts.extend(tshort)
        lead_keys = {c for t in lead_test for c in lead_test[t]}
    if not lead_val and not lead_test:
        block = None
    else:
        block = category_block("lead", lead_val, lead_test, lead_keys, budgets["lead"])
    if block is not None and "refusals" not in block:
        block["attribution_validation"] = {label("lead", t): attribution(at_val[t])
                                           for t in sorted(at_val)}
        block["attribution_test"] = {label("lead", t): attribution(at_test[t])
                                     for t in sorted(at_test)}
        # Kept under their old names and old meaning -- [no_improve, runs] -- so a reader
        # comparing against an earlier rows.json finds the same field rather than a gap.
        block["fallback_validation"] = {label("lead", t): [at_val[t][2], at_val[t][3]]
                                        for t in sorted(at_val)}
        block["fallback_test"] = {label("lead", t): [at_test[t][2], at_test[t][3]]
                                  for t in sorted(at_test)}
        block["inception_test"] = {label("lead", t): sorted(v)
                                   for t, v in sorted(disp_test.items())}
        if paper_test:
            # The SUPERSEDED rule, for comparison with benchmark/paper_figure_rows.json
            # only -- those rows were produced with the docking floor in. Never selected
            # on, never averaged into `paper_rows`.
            block["paper_rule_test"] = {
                label("lead", t): round(statistics.mean(
                    v for key in paper_test[t] for v in paper_test[t][key].values()), 4)
                for t in sorted(paper_test)
            }
            block["paper_rule_test_mean"] = round(
                statistics.mean(block["paper_rule_test"].values()), 4)
    if block is not None:
        out["categories"]["lead"] = block
    if not out["categories"]:
        print("REFUSING: no roots given for any category", file=sys.stderr)
        return 2

    if shorts:
        print(f"REFUSING: {len(shorts)} run(s) did not spend their budget:", file=sys.stderr)
        for path, n in shorts[:10]:
            print(f"  {n:>6} rows  {path}", file=sys.stderr)
        if len(shorts) > 10:
            print(f"  ... and {len(shorts) - 10} more", file=sys.stderr)
        return 2

    refused = {c: b["refusals"] for c, b in out["categories"].items() if "refusals" in b}
    if refused:
        print("REFUSING:", file=sys.stderr)
        for cat, msgs in refused.items():
            for m in msgs:
                print(f"  {m}", file=sys.stderr)
        return 2

    # --- the printed row --------------------------------------------------------------
    # `paper_rows` is the row as the paper would print it: one number per column, in the
    # paper's units and the paper's column order. The renderer reads only this, so the
    # percent-to-fraction conversion exists in exactly one place.
    out["paper_rows"] = {}
    out["units"] = {"hit": "fraction of budget", "lead": "kcal/mol", "spec": "kcal/mol"}
    for figure in ("figure2", "figure3", "figure4"):
        row: dict = {}
        for category in CATEGORIES:
            if category not in out["categories"]:
                continue
            block = out["categories"][category]
            scale = 0.01 if category == "hit" else 1.0
            if figure == "figure3":
                for name, s in block["figure3"]["per_task"].items():
                    row[name] = s["mean"] * scale
            else:
                for name, s in block[figure].items():
                    row[name] = s["value"] * scale
            row[f"{category.capitalize()} Avg"] = averages(block, figure) * scale
        out["paper_rows"][figure] = row

    for figure, title in (
        ("figure2", "FIGURE 2 -- validation, leave-one-out hyperparameter selection"),
        ("figure4", "FIGURE 4 -- validation, per-task best hyperparameters"),
        ("figure3", "FIGURE 3 -- test leaderboard, one configuration per category"),
    ):
        print()
        print(title)
        print("=" * len(title))
        for category in CATEGORIES:
            if category not in out["categories"]:
                continue
            block = out["categories"][category]
            print(f"\n  {category}   budget {block['budget']}   {block['metric']}")
            if figure == "figure3":
                cfg = block["figure3"]["selected_config"]
                tie = block["figure3"]["n_tied"]
                print(f"  selected sigma={cfg[0]} batch_size={cfg[1]} bucket_size={cfg[2]}"
                      f"   (validation mean {block['figure3']['selection_mean']:.4f}"
                      f"{f', {tie}-way tie' if tie > 1 else ''})")
                for name, s in block["figure3"]["per_task"].items():
                    v = s["mean"] / 100.0 if category == "hit" else s["mean"]
                    print(f"    {name:<22} {v:9.4f}   (n={s['n']}, sd {s['sd']:.3f})")
            else:
                for name, s in block[figure].items():
                    v = s["value"] / 100.0 if category == "hit" else s["value"]
                    cfg = s["config"]
                    note = ""
                    if s["n_tied"] > 1:
                        note = (f"  [{s['n_tied']}-way tie, "
                                f"{'CHANGES the number' if s['tie_breaks_the_number'] else 'same number either way'}]")
                    print(f"    {name:<22} {v:9.4f}   at sigma={cfg[0]} batch={cfg[1]} "
                          f"bucket={cfg[2]}{note}")
            avg = averages(block, figure)
            if category == "hit":
                avg /= 100.0
            print(f"    {'-> ' + category.upper() + ' AVG':<22} {avg:9.4f}")
            out["categories"][category].setdefault("averages", {})[figure] = avg

    # --- what the lead cell is made of --------------------------------------------
    # The lead number alone cannot say whether the model found anything: the seed is in
    # the passer set and a re-dock can put it over its own reference. This block is the
    # difference between measuring a generator and measuring its starting material.
    lead_block = out["categories"].get("lead", {})
    if "attribution_test" in lead_block:
        print()
        print("LEAD ATTRIBUTION -- who earned the reported score")
        print("=" * 50)
        for which in ("validation", "test"):
            at = lead_block.get(f"attribution_{which}", {})
            if not at:
                continue
            tot = {k: sum(v[k] for v in at.values())
                   for k in ("earned", "seed_win", "no_improve", "runs")}
            print(f"\n  {which}   {tot['runs']} run(s)")
            print(f"    {'task':<22} {'earned':>7} {'seed-win':>9} {'no-improve':>11}")
            for name, v in at.items():
                print(f"    {name:<22} {v['earned']:>7} {v['seed_win']:>9} "
                      f"{v['no_improve']:>11}")
            print(f"    {'TOTAL':<22} {tot['earned']:>7} {tot['seed_win']:>9} "
                  f"{tot['no_improve']:>11}")
            if tot["earned"] == 0 and tot["runs"]:
                print(f"    *** earned = 0 over all {tot['runs']} {which} runs: no "
                      f"reported score came from a")
                print("    *** molecule this model generated. The number measures the "
                      "starting molecules.")
        if "paper_rule_test_mean" in lead_block:
            cur = averages(lead_block, "figure3")
            print()
            print(f"  test mean, CURRENT rule (no docking floor) : {cur:.4f}")
            print(f"  test mean, SUPERSEDED rule (floor in)      : "
                  f"{lead_block['paper_rule_test_mean']:.4f}")
            print("  the second is the only one comparable with "
                  "benchmark/paper_figure_rows.json,")
            print("  whose competitor rows were produced with the floor in.")

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2, default=str)
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
