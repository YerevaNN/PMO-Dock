#!/usr/bin/env python3
"""Blocked factorial ANOVA over a hyperparameter sweep, for hit, spec or lead.

    python reinvent4/tools/anova_sweep.py --category spec \
        --task 6nzp_7uyt '/mnt/weka/$USER/results/sweeps/spec-429068/shard-*' \
        --task 6nzp_5ut5 '/mnt/weka/$USER/results/sweeps/spec-429069/shard-*'

This generalizes `anova_hit_sweep.py`, which is hit-only because it calls
`analyze_sweep.score_history` directly. That file is left alone deliberately: it produced
the published numbers in reports/2026-12-08-yerevann-port/07- (job 428498), and
`test_anova_sweep_matches_the_hit_tool.py` pins this one against it on the same 360 runs,
so a divergence is a test failure rather than a quiet disagreement between two tables.

DESIGN. A randomized complete block design: blocks are task x seed, treatments are the
grid combinations, one run per cell. The block absorbs the task and seed effects -- which
are large, and common to every combination -- so the treatment comparison is paired
rather than drowned in between-task variance.

SCALE, and why it differs by category.

  hit  -- log(hit rate). Validation targets differ by an order of magnitude (fa7 ~2%,
          5ht1b ~24%), so on the raw scale a block x treatment interaction is guaranteed
          by construction and the additive model the design assumes would be false. A
          hyperparameter that helps is taken to help proportionally.

  spec -- the margin itself, NOT its log. The top-k margin is already a DIFFERENCE of
          binding free energies in kcal/mol, so it is additive by construction; logging a
          difference would impose a multiplicative model on a quantity that does not have
          one, and is undefined the moment a combination fails to separate at all and
          scores <= 0. The five measured spec tasks span 1.79-2.98, a factor of 1.7,
          against hit's factor of 12 -- so the reason for the log on hit does not arise.

  lead -- MEAN TANIMOTO TO THE LEAD, raw, and NOT the leaderboard score. The leaderboard
          score cannot be analysed at all: every lead run falls back to its seed
          molecule's docking score, so the response is a per-block constant with exactly
          zero within-block variance and the F statistics are 0/0. That degeneracy is the
          result (job 436591: 432 of 432 runs fallback), not a reason to analyse
          something else instead -- so what is analysed here is the constraint that is
          actually binding, how close to the lead the agent got. A similarity is a
          bounded proportion already on a common scale across tasks, so no log.
          The lead molecule itself is excluded; see reinvent4/tools/select_lead_config.py
          for why that exclusion is not cosmetic.

          READ THE RESULT ACCORDINGLY. An axis significant here moved the agent toward
          the lead. It did NOT improve the leaderboard number, because nothing did.

This reports F and p per axis AND the argmax combination. The argmax is printed because
the switch rule in force (decided 2026-12-09) is a bare argmax; the F table is printed
beside it so the record shows whether that argmax was distinguishable from noise.
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import os
import re
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmark.splits import (  # noqa: E402
    HIT_BUDGET, HIT_VALIDATION_TARGETS, LEAD_BUDGET, LEAD_VALIDATION_TASKS,
    SPEC_BUDGET, SPEC_VALIDATION_ANTITARGETS,
)
from reinvent4.tools.analyze_sweep import config_key  # noqa: E402
from reinvent4.tools.score_phase2 import SPEC_TOPK, score_run  # noqa: E402

SEED_RE = re.compile(r"seed-(\d+)")
AXIS_NAMES = ("sigma", "batch_size", "bucket_size")


def lead_task_name(target: str, start_mol: int) -> str:
    """`parp1-0`. A lead task is a (target, start molecule) PAIR, never a target."""
    return f"{target}-{start_mol}"


def validation_tasks(category: str) -> tuple:
    if category == "hit":
        return HIT_VALIDATION_TARGETS
    if category == "lead":
        return tuple(lead_task_name(t, m) for t, m in LEAD_VALIDATION_TASKS)
    return tuple(f"6nzp_{a}" for a in SPEC_VALIDATION_ANTITARGETS)


LEAD_RUN_RE = re.compile(r"start_mol_idx-(\d+)/([^/]+)/seed-(\d+)")


def collect_lead(roots: list[str], budget: int):
    """{task: {combo_key: {seed: mean similarity}}} over every lead run under `roots`.

    Lead cannot use `collect`: that one takes one root per task, and all six lead
    validation tasks live inside the SAME sweep tree. The task is read from the path and
    the combination from each run's own config.json, never from the `exp-N` directory
    name, which is numbered within a shard.
    """
    from reinvent4.tools.select_lead_config import SIM_COL, lead_forms, _canon
    from benchmark.actives_loader import lead_seed_smiles
    import pandas as pd

    data: dict[str, dict[tuple, dict[int, float]]] = {}
    short: list[tuple[str, int]] = []
    for root in roots:
        for base in sorted(glob.glob(root)):
            for h in sorted(glob.glob(os.path.join(base, "**", "history.csv"),
                                      recursive=True)):
                m = LEAD_RUN_RE.search(h)
                cfg_path = os.path.join(os.path.dirname(h), "config.json")
                if m is None or not os.path.exists(cfg_path):
                    continue
                start_mol, target, seed = int(m.group(1)), m.group(2), int(m.group(3))
                df = pd.read_csv(h)
                if len(df) != budget:
                    short.append((h, len(df)))
                    continue
                if SIM_COL not in df.columns:
                    continue
                sim = pd.to_numeric(df[SIM_COL], errors="coerce")
                keep = sim.notna()
                forms = lead_forms(lead_seed_smiles(target, start_mol))
                keep &= ~df["smiles"].astype(str).map(lambda x: _canon(x.strip())).isin(forms)
                sim = sim[keep]
                if sim.empty:
                    continue
                with open(cfg_path, encoding="utf-8") as fh:
                    key = config_key(json.load(fh))
                name = lead_task_name(target, start_mol)
                data.setdefault(name, {}).setdefault(key, {})[seed] = float(sim.mean())
    return data, short


def collect(roots: list[str], category: str, oracle: str, budget: int):
    """{combo_key: {seed: value}} for one task, refusing any short history."""
    out: dict[tuple, dict[int, float]] = {}
    short: list[tuple[str, int]] = []
    for root in roots:
        for base in sorted(glob.glob(root)):
            for h in sorted(glob.glob(os.path.join(base, "**", "history.csv"), recursive=True)):
                cfg_path = os.path.join(os.path.dirname(h), "config.json")
                m = SEED_RE.search(h)
                if not os.path.exists(cfg_path) or m is None:
                    continue
                value, n_rows = score_run(h, category, oracle, budget)
                if n_rows != budget:
                    # A truncated run is a wrong number, not a missing one: averaging it
                    # in silently biases the combination it belongs to.
                    short.append((h, n_rows))
                    continue
                if value is None:
                    continue
                with open(cfg_path, encoding="utf-8") as fh:
                    key = config_key(json.load(fh))
                out.setdefault(key, {})[int(m.group(1))] = value
    return out, short


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--category", choices=["hit", "spec", "lead"], required=True)
    ap.add_argument("--task", action="append", nargs="+", metavar=("NAME", "ROOT"),
                    help="one root per task; hit and spec only")
    ap.add_argument("--roots", nargs="+",
                    help="lead only: the sweep roots, which hold every task")
    ap.add_argument("--budget", type=int, default=None)
    args = ap.parse_args()

    import numpy as np
    from scipy import stats

    category = args.category
    budget = args.budget if args.budget is not None else (
        {"hit": HIT_BUDGET, "lead": LEAD_BUDGET}.get(category, SPEC_BUDGET)
    )
    allowed = validation_tasks(category)

    if category == "lead":
        if not args.roots:
            print("--category lead needs --roots, not --task", file=sys.stderr)
            return 2
        data, short = collect_lead(args.roots, budget)
        for h, rows in short:
            print(f"REFUSING: {rows} rows (expected {budget}): {h}", file=sys.stderr)
        if short:
            return 2
        bad = [n for n in data if n not in allowed]
        if bad:
            print(
                f"REFUSING: {sorted(bad)} are not lead VALIDATION tasks.\n"
                f"the lead validation tasks are: {', '.join(allowed)}\n"
                "The lead split is by (target, start molecule) PAIR, so a target-level "
                "check would pass a held-out pair straight through.",
                file=sys.stderr,
            )
            return 2
        names = sorted(data, key=allowed.index)
    else:
        if not args.task:
            print(f"--category {category} needs --task", file=sys.stderr)
            return 2

        spec_roots = {t[0]: t[1:] for t in args.task}
        bad = [n for n in spec_roots if n not in allowed]
        if bad:
            print(
                f"REFUSING: {bad} are not {category} VALIDATION tasks.\n"
                f"the {category} validation tasks are: {', '.join(allowed)}\n"
                "Tuning on a held-out task invalidates the leaderboard row, and the "
                "resulting table looks exactly like a correct one.",
                file=sys.stderr,
            )
            return 2

        names = sorted(spec_roots, key=allowed.index)
        data = {}
        for n in names:
            d, short = collect(spec_roots[n], category, n, budget)
            for h, rows in short:
                print(f"REFUSING: {rows} rows (expected {budget}): {h}", file=sys.stderr)
            if short:
                return 2
            data[n] = d

    combos = sorted(
        set.intersection(*(set(d) for d in data.values())),
        key=lambda k: tuple(-1 if x is None else x for x in k),
    )
    seeds = sorted(set.intersection(*(set(s) for d in data.values() for s in d.values())))
    blocks = [(t, s) for t in names for s in seeds]
    if not combos or not seeds:
        print("no combination is present for every task, or no seed is", file=sys.stderr)
        return 2

    use_log = category == "hit"
    y = np.empty((len(blocks), len(combos)))
    for i, (t, s) in enumerate(blocks):
        for j, c in enumerate(combos):
            v = data[t][c].get(s)
            if v is None:
                print(f"missing cell: {t} seed {s} combo {c}", file=sys.stderr)
                return 2
            if use_log and v <= 0:
                print(f"zero hit rate, cannot log: {t} seed {s} combo {c}", file=sys.stderr)
                return 2
            y[i, j] = math.log(v) if use_log else v

    n_b, n_t = y.shape
    grand = y.mean()
    ss_block = n_t * ((y.mean(axis=1) - grand) ** 2).sum()
    ss_treat = n_b * ((y.mean(axis=0) - grand) ** 2).sum()
    ss_total = ((y - grand) ** 2).sum()
    ss_err = ss_total - ss_block - ss_treat
    df_err = (n_b - 1) * (n_t - 1)
    ms_err = ss_err / df_err

    unit = ("log(hit rate)" if use_log else
            "mean Tanimoto to the lead (NOT the leaderboard score -- see the header)"
            if category == "lead" else f"top-{SPEC_TOPK} margin")
    print(f"randomized complete block design on {unit}   budget {budget}")
    print(f"blocks: {n_b} ({' x '.join(names)} x seeds {seeds})   treatments: {n_t}   runs: {y.size}")
    print()

    levels = [sorted({c[k] for c in combos}) for k in range(3)]
    tmeans = y.mean(axis=0)

    print(f"{'source':<26} {'df':>3} {'SS':>9} {'MS':>9} {'F':>8} {'p':>9}")
    print("-" * 68)
    print(f"{'block (task x seed)':<26} {n_b-1:>3} {ss_block:9.4f} {ss_block/(n_b-1):9.4f}")

    rows = []
    for r in (1, 2, 3):
        for axes in itertools.combinations(range(3), r):
            cells: dict[tuple, list[float]] = {}
            for j, c in enumerate(combos):
                cells.setdefault(tuple(c[a] for a in axes), []).append(tmeans[j])
            ss = n_b * sum(len(v) * (np.mean(v) - grand) ** 2 for v in cells.values())
            for rr in range(1, r):
                for sub in itertools.combinations(axes, rr):
                    ss -= next(s for a, s, _ in rows if a == sub)
            df = 1
            for a in axes:
                df *= len(levels[a]) - 1
            rows.append((axes, ss, df))

    any_sig = False
    for axes, ss, df in rows:
        label = " x ".join(AXIS_NAMES[a] for a in axes)
        ms = ss / df
        f = ms / ms_err
        p = 1.0 - stats.f.cdf(f, df, df_err)
        star = ""
        if p < 0.05:
            star = "  <-- significant at 0.05"
            any_sig = True
        print(f"{label:<26} {df:>3} {ss:9.4f} {ms:9.4f} {f:8.2f} {p:9.4f}{star}")
    print(f"{'residual':<26} {df_err:>3} {ss_err:9.4f} {ms_err:9.4f}")
    print()

    if use_log:
        print("effect sizes (geometric mean ratio of hit rate, blocks removed)")
    elif category == "lead":
        print("effect sizes (mean Tanimoto to the lead, blocks removed)")
    else:
        print(f"effect sizes (mean top-{SPEC_TOPK} margin, blocks removed)")
    for k, axis in enumerate(AXIS_NAMES):
        by_level = {}
        for lv in levels[k]:
            cols = [j for j, c in enumerate(combos) if c[k] == lv]
            by_level[lv] = math.exp(tmeans[cols].mean()) if use_log else tmeans[cols].mean()
        base = min(by_level.values())
        if use_log:
            parts = "   ".join(f"{lv}: {v:.3f}% ({v/base:.3f}x)" for lv, v in by_level.items())
        else:
            parts = "   ".join(f"{lv}: {v:.4f} ({v-base:+.4f})" for lv, v in by_level.items())
        print(f"  {axis:<12} {parts}")
    print()

    # --- the argmax, and how far it is from being distinguishable ----------------------
    order = np.argsort(-tmeans)
    best_j, second_j = int(order[0]), int(order[1])
    best, second = combos[best_j], combos[second_j]
    se_diff = math.sqrt(2.0 * ms_err / n_b)
    crit = stats.t.ppf(0.975, df_err) * se_diff
    gap = tmeans[best_j] - tmeans[second_j]

    def label(c):
        return "  ".join(f"{AXIS_NAMES[i]}={c[i]}" for i in range(3))

    print("argmax over the grid (the switch rule in force, decided 2026-12-09)")
    print(f"  best:   {label(best)}")
    print(f"  second: {label(second)}")
    unit_note = ("log units" if use_log else
                 "Tanimoto to the lead" if category == "lead" else
                 f"kcal/mol of top-{SPEC_TOPK} margin")
    print(f"  gap to second: {gap:.4f} {unit_note}")
    print(f"  95% LSD for a pairwise difference: {crit:.4f} {unit_note}")
    if gap < crit:
        print("  the best and second-best are NOT distinguishable at 0.05.")
    else:
        print("  the best beats the second-best at 0.05.")
    print(f"  any axis significant at 0.05: {'YES' if any_sig else 'NO'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
