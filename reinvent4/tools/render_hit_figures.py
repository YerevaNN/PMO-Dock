#!/usr/bin/env python3
"""Emit the figure data and summary statistics the hit-grid report draws from.

    python reinvent4/tools/render_hit_figures.py \
        --target parp1 '/mnt/weka/$USER/results/sweeps/hit-426193/shard-*/reinvent4/hit/2026-12-08-hparam' \
        --target fa7   '.../hit-426194/shard-*/...' \
        --target 5ht1b '.../hit-426195/shard-*/...' \
        --budget 3000 --out-dir /mnt/weka/$USER/results/report-figs

**Why this exists.** `report.html` draws its three figures client-side from four JS
constants (`ARMS`, `DATA`, `SS`, `E`). Those were transcribed by hand the first time, from
an analysis that turned out to cover 12 of 36 shards, and nothing in the page recorded
which sweep jobs it had read. This script regenerates all four from the result tree and
writes a `provenance.json` beside them naming the roots, the run count and the shard
count, so a stale figure is visible rather than invisible.

It computes the same randomized complete block decomposition as
`reinvent4/tools/anova_hit_sweep.py` -- deliberately a second implementation of the same
arithmetic, so a disagreement between this script's SS table and that tool's is a signal
rather than a silent shared bug. It does **not** pick a winner, and it refuses a held-out
target exactly as the other tools do.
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
# One colour per sigma level. The page defines --s1..--s4; sigma has three levels, so the
# fourth stays free for anything else a later figure needs.
SIGMA_COLOURS = ("--s1", "--s2", "--s3")


def collect(roots, target, budget):
    """{combo_key: {seed: hit rate}}, plus the set of shard directories actually read."""
    out: dict[tuple, dict[int, float]] = {}
    shards: set[str] = set()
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
                    shards.add(base)
    return out, shards


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--target", action="append", nargs="+", metavar=("NAME", "ROOT"), required=True)
    ap.add_argument("--budget", type=int, default=HIT_BUDGET)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    import numpy as np
    from scipy import stats

    spec = {t[0]: t[1:] for t in args.target}
    for name in spec:
        if name not in HIT_VALIDATION_TARGETS:
            print(f"REFUSING: {name!r} is not a hit validation target.", file=sys.stderr)
            return 2

    names = sorted(spec, key=lambda n: HIT_VALIDATION_TARGETS.index(n))
    data, shards = {}, {}
    for n in names:
        data[n], shards[n] = collect(spec[n], n, args.budget)

    combos = sorted(
        set.intersection(*(set(d) for d in data.values())),
        key=lambda k: tuple(-1 if x is None else x for x in k),
    )
    seeds = sorted(set.intersection(*(set(s) for d in data.values() for s in d.values())))
    blocks = [(t, s) for t in names for s in seeds]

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

    levels = [sorted({c[k] for c in combos}) for k in range(3)]
    tmeans = y.mean(axis=0)

    # --- SS table, same decomposition as anova_hit_sweep.py -------------------------
    rows = []
    for r in (1, 2, 3):
        for axes in itertools.combinations(range(3), r):
            cells: dict[tuple, list[float]] = {}
            for j, c in enumerate(combos):
                cells.setdefault(tuple(c[a] for a in axes), []).append(tmeans[j])
            ss = n_b * sum(len(v) * (np.mean(v) - grand) ** 2 for v in cells.values())
            for rr in range(1, r):
                for sub in itertools.combinations(axes, rr):
                    ss -= next(s for a, s, _, _ in rows if a == sub)
            df = 1
            for a in axes:
                df *= len(levels[a]) - 1
            f = (ss / df) / ms_err
            rows.append((axes, ss, df, 1.0 - stats.f.cdf(f, df, df_err)))

    anova = [
        {"source": "block (target x seed)", "df": n_b - 1, "ss": ss_block,
         "ms": ss_block / (n_b - 1), "f": None, "p": None},
    ]
    for axes, ss, df, p in rows:
        anova.append({
            "source": " x ".join(AXIS_NAMES[a] for a in axes),
            "df": df, "ss": ss, "ms": ss / df, "f": (ss / df) / ms_err, "p": p,
        })
    anova.append({"source": "residual", "df": df_err, "ss": ss_err, "ms": ms_err,
                  "f": None, "p": None})

    # --- effect sizes with 95% CI, each level against that axis's lowest ------------
    crit = stats.t.ppf(0.975, df_err)
    effects = []
    for k, axis in enumerate(AXIS_NAMES):
        per_level = len(blocks) * len([c for c in combos if c[k] == levels[k][0]])
        se = math.sqrt(2.0 * ms_err / per_level)
        base_cols = [j for j, c in enumerate(combos) if c[k] == levels[k][0]]
        base = tmeans[base_cols].mean()
        for lv in levels[k][1:]:
            cols = [j for j, c in enumerate(combos) if c[k] == lv]
            d = tmeans[cols].mean() - base
            effects.append({
                "axis": axis, "label": f"{axis}  {lv} vs {levels[k][0]}",
                "ratio": math.exp(d),
                "lo": math.exp(d - crit * se), "hi": math.exp(d + crit * se),
                "se_log": se, "n_per_level": per_level,
            })

    # --- per-arm table and the raw points Figure 1 draws ----------------------------
    arms = []
    for j, c in enumerate(combos):
        arms.append({
            "sigma": c[0], "batch_size": c[1], "bucket_size": c[2],
            "label": f"σ{c[0]} b{c[1]} k{c[2]}",
            "colour": SIGMA_COLOURS[levels[0].index(c[0]) % len(SIGMA_COLOURS)],
            "per_target": {
                t: {
                    "mean": float(np.mean([data[t][c][s] for s in seeds])),
                    "sd": float(np.std([data[t][c][s] for s in seeds], ddof=1)),
                }
                for t in names
            },
        })

    points = {t: [[round(data[t][c][s], 4) for s in seeds] for c in combos] for t in names}

    os.makedirs(args.out_dir, exist_ok=True)

    provenance = {
        "generated_utc": __import__("datetime").datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "budget": args.budget,
        "targets": names,
        "roots": {t: list(spec[t]) for t in names},
        "shards_read": {t: sorted(shards[t]) for t in names},
        "n_shards": {t: len(shards[t]) for t in names},
        "seeds": seeds,
        "n_combinations": len(combos),
        "n_runs": int(y.size),
        "blocks": len(blocks),
    }
    with open(os.path.join(args.out_dir, "provenance.json"), "w", encoding="utf-8") as fh:
        json.dump(provenance, fh, indent=2)
    with open(os.path.join(args.out_dir, "figures.json"), "w", encoding="utf-8") as fh:
        json.dump({"arms": arms, "points": points, "anova": anova,
                   "effects": effects, "provenance": provenance}, fh, indent=2)

    # --- the JS block report.html embeds -------------------------------------------
    js = ["// generated by reinvent4/tools/render_hit_figures.py -- do not hand-edit",
          f"// {provenance['n_runs']} runs, {len(combos)} combinations, seeds {seeds}",
          "const ARMS=[" + ",".join(f'["{a["label"]}","{a["colour"]}"]' for a in arms) + "];",
          "const DATA={"]
    for t in names:
        js.append(f'  "{t}":[' + ",".join("[" + ",".join(f"{v:g}" for v in row) + "]"
                                          for row in points[t]) + "],")
    js.append("};")
    js.append("const SS=[" + ",".join(
        f'["{r["source"]}",{r["ss"]:.4f},"{"--accent" if r["source"].startswith("block") else ("--faint" if r["source"] == "residual" else "--ink")}"]'
        for r in anova) + "];")
    js.append("const E=[" + ",".join(
        f'["{e["label"]}",{e["ratio"]:.4f},{e["lo"]:.4f},{e["hi"]:.4f}]' for e in effects) + "];")
    with open(os.path.join(args.out_dir, "figures.js"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(js) + "\n")

    # --- human-readable summary, so the log alone can be checked --------------------
    print(f"runs {provenance['n_runs']}   combinations {len(combos)}   blocks {len(blocks)}"
          f"   seeds {seeds}")
    for t in names:
        print(f"  {t}: {len(shards[t])} shard(s)")
    print()
    print(f"{'source':<34} {'df':>3} {'SS':>10} {'F':>8} {'p':>9}")
    for r in anova:
        f = "" if r["f"] is None else f"{r['f']:8.2f}"
        p = "" if r["p"] is None else f"{r['p']:9.4f}"
        print(f"{r['source']:<34} {r['df']:>3} {r['ss']:10.4f} {f:>8} {p:>9}")
    print()
    for e in effects:
        print(f"  {e['label']:<28} {e['ratio']:.4f}x   95% CI [{e['lo']:.4f}, {e['hi']:.4f}]")
    print()
    print(f"wrote {args.out_dir}/figures.js, figures.json, provenance.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
