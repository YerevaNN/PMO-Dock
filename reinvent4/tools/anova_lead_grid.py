#!/usr/bin/env python3
"""Blocked factorial ANOVA over the Mol2Mol lead validation grid.

    python reinvent4/tools/anova_lead_grid.py \
        --roots '/mnt/weka/$USER/results/sweeps/lead-mol2mol-453185/shard-*' --budget 1000

WHY NOT anova_sweep.py. That tool's `AXIS_NAMES` is the literal 3-tuple
("sigma", "batch_size", "bucket_size") and its `config_key` reads only those three. The
Mol2Mol lead grid varies five, so running it here would pool 24 configurations into 4 and
average over `distance_threshold` and `temperature` without saying so. `anova_sweep.py`
is left untouched because every hit and spec number already reported was computed with
it, on grids that varied exactly those three axes -- there it is correct. Consolidating
the two is an open item, and the consolidation must not change the recorded numbers.

WHAT IS TESTED. The response is the paper's lead score (top-1 docking among molecules
satisfying H, with the seed-score fallback), from `analyze_lead_screen.score_run`. The
design is blocked on the lead TASK -- a (target, start molecule) PAIR, never a target --
because the hit analysis measured target and seed at 99.6% of total variance, which
swamps any hyperparameter effect unless it is blocked out.

Axes are discovered from the runs' own `config.json` files, and an axis with a single
level is dropped with a note rather than contributing a zero-df term.

FALLBACK IS REPORTED, NOT HIDDEN. A run that fell back reports its seed's docking score,
which is a per-block constant. If most runs in a block fall back, the within-block
variance collapses and the F statistics describe the few runs that found anything. The
fallback share is printed per axis level so that this is visible rather than inferred.
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import re
import statistics
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from reinvent4.tools.analyze_lead_grid import AXES, grid_key  # noqa: E402
from reinvent4.tools.analyze_lead_screen import FLOOR_HIT, FLOOR_SEED, score_run  # noqa: E402

RUN_RE = re.compile(r"start_mol_idx-(\d+)/([^/]+)/seed-(\d+)")


def collect(roots, budget, floor):
    """[(key, task, seed, score, fallback, full)] over every history under `roots`."""
    histories = []
    for root in roots:
        for base in sorted(glob.glob(root)):
            histories.extend(sorted(glob.glob(os.path.join(base, "**", "history.csv"),
                                              recursive=True)))
    rows, skipped = [], []
    for path in sorted(set(histories)):
        m = RUN_RE.search(path)
        cfg_path = os.path.join(os.path.dirname(path), "config.json")
        if not m or not os.path.exists(cfg_path):
            skipped.append(path)
            continue
        start_idx, target, seed = int(m.group(1)), m.group(2), int(m.group(3))
        with open(cfg_path) as fh:
            key = grid_key(json.load(fh))
        try:
            got = score_run(path, target, start_idx, floor=floor)
        except Exception as exc:  # noqa: BLE001
            skipped.append(f"{path}: {type(exc).__name__}: {exc}")
            continue
        if got is None:
            skipped.append(f"{path}: empty history")
            continue
        score, fb, _passers, n_rows = got
        rows.append((key, f"{target}-{start_idx}", seed, score, fb, n_rows >= budget))
    return rows, skipped


def anova(rows, varying, levels):
    """Blocked factorial ANOVA. Blocks are tasks; factors are the varying axes."""
    from scipy import stats

    tasks = sorted({r[1] for r in rows})
    grand = statistics.mean(r[3] for r in rows)
    n = len(rows)

    def cell_means(indices):
        out = {}
        for r in rows:
            k = tuple(r[0][i] for i in indices)
            out.setdefault(k, []).append(r[3])
        return {k: (statistics.mean(v), len(v)) for k, v in out.items()}

    # Block (task) sum of squares, removed before the factorial terms.
    block = {}
    for r in rows:
        block.setdefault(r[1], []).append(r[3])
    ss_block = sum(len(v) * (statistics.mean(v) - grand) ** 2 for v in block.values())
    df_block = len(tasks) - 1

    terms = []
    for order in range(1, len(varying) + 1):
        for combo in itertools.combinations(range(len(varying)), order):
            idx = tuple(varying[c] for c in combo)
            means = cell_means(idx)
            ss = sum(cnt * (mu - grand) ** 2 for mu, cnt in means.values())
            # subtract lower-order terms contained in this one
            for lbl, sub, sub_ss, _df in terms:
                if set(sub).issubset(set(combo)):
                    ss -= sub_ss
            df = 1
            for c in combo:
                df *= len(levels[varying[c]]) - 1
            terms.append((" x ".join(AXES[varying[c]] for c in combo), combo, ss, df))

    ss_total = sum((r[3] - grand) ** 2 for r in rows)
    ss_model = ss_block + sum(t[2] for t in terms)
    ss_err = ss_total - ss_model
    df_err = n - 1 - df_block - sum(t[3] for t in terms)
    ms_err = ss_err / df_err if df_err > 0 else float("nan")

    print(f"{'term':<40} {'df':>4} {'SS':>10} {'MS':>10} {'F':>8} {'p':>9}")
    print("-" * 85)
    ms_b = ss_block / df_block if df_block else float("nan")
    f_b = ms_b / ms_err if ms_err and ms_err == ms_err else float("nan")
    p_b = 1.0 - stats.f.cdf(f_b, df_block, df_err) if f_b == f_b else float("nan")
    print(f"{'task (block)':<40} {df_block:>4} {ss_block:>10.3f} {ms_b:>10.3f} "
          f"{f_b:>8.2f} {p_b:>9.4f}")
    any_sig = False
    for label, _combo, ss, df in terms:
        ms = ss / df
        f = ms / ms_err
        p = 1.0 - stats.f.cdf(f, df, df_err)
        star = ""
        if p < 0.05:
            star, any_sig = "   <-- significant at 0.05", True
        print(f"{label:<40} {df:>4} {ss:>10.3f} {ms:>10.3f} {f:>8.2f} {p:>9.4f}{star}")
    print(f"{'residual':<40} {df_err:>4} {ss_err:>10.3f} {ms_err:>10.3f}")
    print()
    print(f"grand mean {grand:.3f} over {n} runs in {len(tasks)} blocks; "
          f"residual sd {ms_err ** 0.5:.3f}")
    if not any_sig:
        print("NO hyperparameter term is significant at 0.05.")
    return any_sig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--floor", default=FLOOR_HIT, choices=[FLOOR_HIT, FLOOR_SEED])
    args = ap.parse_args()

    # Short runs are always excluded: their metric is computed over fewer oracle calls
    # than the benchmark specifies, so pooling them would compare different budgets.
    rows, skipped = collect(args.roots, args.budget, args.floor)
    if not rows:
        print("no scorable runs found", file=sys.stderr)
        return 2

    dropped = [r for r in rows if not r[5]]
    rows = [r for r in rows if r[5]]
    print(f"floor={args.floor}   {len(rows)} full-budget runs scored, "
          f"{len(dropped)} short runs excluded as not comparable")
    if args.floor == FLOOR_SEED:
        print("NOTE: the seed floor IS the lead metric as of 2026-12-21; it asks whether")
        print("      the agent improved on its own starting molecule.")

    levels = {i: sorted({r[0][i] for r in rows}) for i in range(len(AXES))}
    varying = [i for i in range(len(AXES)) if len(levels[i]) > 1]
    constant = [i for i in range(len(AXES)) if len(levels[i]) == 1]
    for i in constant:
        print(f"axis {AXES[i]} has a single level ({levels[i][0]}); dropped from the model")
    if not varying:
        print("no axis varies; nothing to test", file=sys.stderr)
        return 2
    print(f"factors: {', '.join(AXES[i] for i in varying)}")
    print()

    # Unbalanced cells make the sequential sums of squares misleading; say so.
    counts = {}
    for r in rows:
        counts.setdefault(tuple(r[0][i] for i in varying), 0)
        counts[tuple(r[0][i] for i in varying)] += 1
    if len(set(counts.values())) > 1:
        print(f"WARNING: cells are unbalanced ({min(counts.values())}-{max(counts.values())}"
              f" runs per configuration). Sums of squares are not orthogonal and the")
        print("         F statistics below are approximate. This is caused by dropping")
        print("         short runs, so it is a consequence of the budget failure.")
        print()

    anova(rows, varying, levels)

    print()
    print("marginal means by axis level, and the fallback share behind each.")
    print("A level's mean is taken over every run at that level, so it is only as")
    print("balanced as the cell counts above; `short` counts runs excluded for budget.")
    print(f"  {'axis':<22} {'level':>8} {'runs':>6} {'short':>6} {'mean':>8} {'sd':>7} "
          f"{'fallback':>12}")
    for i in varying:
        for lvl in levels[i]:
            sub = [r for r in rows if r[0][i] == lvl]
            sh = [d for d in dropped if d[0][i] == lvl]
            fb = sum(1 for r in sub if r[4])
            vals = [r[3] for r in sub]
            sd_v = statistics.stdev(vals) if len(vals) > 1 else 0.0
            print(f"  {AXES[i]:<22} {str(lvl):>8} {len(sub):>6} {len(sh):>6} "
                  f"{statistics.mean(vals):>8.3f} {sd_v:>7.3f} "
                  f"{fb:>5}/{len(sub):<3} ({100.0 * fb / len(sub):>2.0f}%)")

    if skipped:
        print(f"\n{len(skipped)} run(s) skipped:", file=sys.stderr)
        for s in skipped[:20]:
            print(f"  {s}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
