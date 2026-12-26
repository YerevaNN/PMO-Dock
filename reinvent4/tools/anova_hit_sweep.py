#!/usr/bin/env python3
"""Blocked factorial ANOVA over the hit sweep: does any axis move the hit rate?

    python reinvent4/tools/anova_hit_sweep.py \
        --target parp1 /nfs/.../reinvent4/hit/2026-12-04-hparam \
        --target fa7   '/nfs/.../sweeps/hit-500367/shard-*/reinvent4/hit/2026-12-05-hparam' \
        --target 5ht1b '/nfs/.../sweeps/hit-500382/shard-*/reinvent4/hit/2026-12-05-hparam'

**Why this exists, and why `select_hit_config.py`'s verdict is not the last word.**

That script compares the best-minus-worst spread against the seed-to-seed sd. That test
is *unpaired*, and this design is strongly paired: seed 0 of one combination and seed 0
of another, on the same target, share an RNG seed, and the seed effect is large --- on
5ht1b every combination's seed-0 run scores ~26-27% and its seed-2 run ~19-21%. A spread
of 0.9 points looks like nothing beside a 3.4-point seed sd, but almost all of that sd is
a block effect common to every combination, so the comparison is underpowered rather than
negative. An axis can be real and still fail it.

So this fits a randomized complete block design: **9 blocks** (3 targets x 3 seeds) x
**12 treatments** (sigma x batch_size x bucket_size), one run per cell, 108 runs. The
block absorbs the target and seed effects, and the treatment sum of squares is then
decomposed into the three main effects and their interactions.

Hit rates are analysed on a **log scale**. The targets differ by an order of magnitude
(fa7 ~2%, 5ht1b ~23%); on the raw scale a block x treatment interaction is guaranteed by
construction, and the additive model a block design assumes would be false. A
hyperparameter that helps is assumed to help proportionally, not by a fixed number of
points --- which is also how a hit rate behaves near zero.

This reports F and p per axis. It does not pick a winner: an axis that clears
significance still has to clear the effect size worth running a Phase 2 on.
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

from benchmark.splits import HIT_BUDGET, HIT_VALIDATION_TARGETS  # noqa: E402
from reinvent4.tools.analyze_sweep import config_key, score_history  # noqa: E402

SEED_RE = re.compile(r"seed-(\d+)")
AXIS_NAMES = ("sigma", "batch_size", "bucket_size")


def collect(roots: list[str], target: str, budget: int) -> dict[tuple, dict[int, float]]:
    """{combo_key: {seed: hit rate}} for one target."""
    out: dict[tuple, dict[int, float]] = {}
    for root in roots:
        for base in sorted(glob.glob(root)):
            for h in sorted(glob.glob(os.path.join(base, "**", "history.csv"), recursive=True)):
                cfg_path = os.path.join(os.path.dirname(h), "config.json")
                m = SEED_RE.search(h)
                if not os.path.exists(cfg_path) or m is None:
                    continue
                with open(cfg_path, encoding="utf-8") as fh:
                    key = config_key(json.load(fh))
                rate = score_history(h, target, budget)
                if rate is not None:
                    out.setdefault(key, {})[int(m.group(1))] = rate
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--target", action="append", nargs="+", metavar=("NAME", "ROOT"), required=True)
    ap.add_argument("--budget", type=int, default=HIT_BUDGET)
    args = ap.parse_args()

    import numpy as np
    from scipy import stats

    spec = {t[0]: t[1:] for t in args.target}
    for name in spec:
        if name not in HIT_VALIDATION_TARGETS:
            print(f"REFUSING: {name!r} is not a hit validation target.", file=sys.stderr)
            return 2

    names = sorted(spec, key=lambda n: HIT_VALIDATION_TARGETS.index(n))
    data = {n: collect(spec[n], n, args.budget) for n in names}

    combos = sorted(
        set.intersection(*(set(d) for d in data.values())),
        key=lambda k: tuple(-1 if x is None else x for x in k),
    )
    seeds = sorted(set.intersection(*(set(s) for d in data.values() for s in d.values())))
    blocks = [(t, s) for t in names for s in seeds]

    # y[block, treatment], log hit rate.
    y = np.empty((len(blocks), len(combos)))
    for i, (t, s) in enumerate(blocks):
        for j, c in enumerate(combos):
            rate = data[t][c].get(s)
            if rate is None or rate <= 0:
                print(f"missing or zero hit rate: {t} seed {s} combo {c}", file=sys.stderr)
                return 2
            y[i, j] = math.log(rate)

    n_b, n_t = y.shape
    grand = y.mean()
    ss_block = n_t * ((y.mean(axis=1) - grand) ** 2).sum()
    ss_treat = n_b * ((y.mean(axis=0) - grand) ** 2).sum()
    ss_total = ((y - grand) ** 2).sum()
    ss_err = ss_total - ss_block - ss_treat
    df_err = (n_b - 1) * (n_t - 1)
    ms_err = ss_err / df_err

    print(f"randomized complete block design on log(hit rate)   budget {args.budget}")
    print(f"blocks: {n_b} ({' x '.join(names)} x seeds {seeds})   treatments: {n_t}   runs: {y.size}")
    print()

    # Decompose the treatment SS over the three factorial axes.
    levels = [sorted({c[k] for c in combos}) for k in range(3)]
    tmeans = y.mean(axis=0)

    print(f"{'source':<26} {'df':>3} {'SS':>9} {'MS':>9} {'F':>8} {'p':>9}")
    print("-" * 68)
    print(f"{'block (target x seed)':<26} {n_b-1:>3} {ss_block:9.4f} {ss_block/(n_b-1):9.4f}")

    rows = []
    for r in (1, 2, 3):
        for axes in itertools.combinations(range(3), r):
            cells: dict[tuple, list[float]] = {}
            for j, c in enumerate(combos):
                cells.setdefault(tuple(c[a] for a in axes), []).append(tmeans[j])
            # Sum of squares for this effect, minus the lower-order terms it contains.
            ss = n_b * sum(len(v) * (np.mean(v) - grand) ** 2 for v in cells.values())
            for rr in range(1, r):
                for sub in itertools.combinations(axes, rr):
                    ss -= next(s for a, s, _ in rows if a == sub)
            df = 1
            for a in axes:
                df *= len(levels[a]) - 1
            rows.append((axes, ss, df))

    for axes, ss, df in rows:
        label = " x ".join(AXIS_NAMES[a] for a in axes)
        ms = ss / df
        f = ms / ms_err
        p = 1.0 - stats.f.cdf(f, df, df_err)
        star = "  <-- significant at 0.05" if p < 0.05 else ""
        print(f"{label:<26} {df:>3} {ss:9.4f} {ms:9.4f} {f:8.2f} {p:9.4f}{star}")

    print(f"{'residual':<26} {df_err:>3} {ss_err:9.4f} {ms_err:9.4f}")
    print()

    # Effect sizes on the scale that matters: ratio of hit rates, averaged over blocks.
    print("effect sizes (geometric mean ratio of hit rate, blocks removed)")
    for k, axis in enumerate(AXIS_NAMES):
        by_level = {}
        for lv in levels[k]:
            cols = [j for j, c in enumerate(combos) if c[k] == lv]
            by_level[lv] = math.exp(tmeans[cols].mean())
        base = min(by_level.values())
        parts = "   ".join(f"{lv}: {v:.3f}% ({v/base:.3f}x)" for lv, v in by_level.items())
        print(f"  {axis:<12} {parts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
