#!/usr/bin/env python3
"""Score a finished hyperparameter sweep: one hit rate per grid combination, over seeds.

    python reinvent4/tools/analyze_sweep.py \
        --roots /nfs/dgx/raid/chem/gor/results/reinvent4/hit/2026-12-04-hparam \
                '/nfs/dgx/raid/chem/gor/results/sweeps/hit-500310/shard-*/reinvent4/hit/2026-12-04-hparam' \
        --target parp1 --budget 3000

Deliberately thin. The hit rate is computed by `benchmark/metrics/task_metrics.py`
through the same column mapping and the same `constraints_for()` that
`reinvent4/tools/verify_phase0.py` uses -- this file chooses no thresholds of its own.
A sweep summary that scored molecules its own way would not be comparable with anything
else in the benchmark, and the lead pilot noted in `constraints_for`'s docstring (89.67%
under tier-only keys, 0% with the docking floor) is what that mistake costs.

Each run's configuration is read from the `config.json` the runner writes beside its
`history.csv`, not inferred from the directory name, so a combination is identified by
what it actually ran.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from reinvent4.tools.verify_phase0 import HISTORY_TO_METRIC  # noqa: E402


# The three axes of the hit/spec grids (reinvent4/hit/hparams.yaml).
AXES = (
    ("learning_strategy", "sigma"),
    ("parameters", "batch_size"),
    ("diversity_filter", "bucket_size"),
)


def config_key(cfg: dict) -> tuple:
    """(sigma, batch_size, bucket_size) as the run was actually configured."""
    stage = (cfg.get("stage") or [{}])[0]
    out = []
    for section, key in AXES:
        node = cfg.get(section) or stage.get(section) or {}
        out.append(node.get(key))
    return tuple(out)


def score_history(path: str, target: str, budget: int) -> float | None:
    import pandas as pd

    from benchmark.metrics.task_metrics import HitRange, compute_binary_hits, metric_hit_rate
    from reinvent4.tools.verify_phase0 import constraints_for

    df = pd.read_csv(path)
    if df.empty:
        return None
    renamed = df.rename(columns=HISTORY_TO_METRIC)
    constraints = constraints_for(f"hit.{target}", target)
    constraints = {k: v for k, v in constraints.items() if k in renamed.columns}
    if not constraints:
        return None
    prop_cols = list(constraints)
    scored = compute_binary_hits(
        renamed,
        prop_cols=prop_cols,
        hit_ranges={c: HitRange(*constraints[c]) for c in prop_cols},
        out_col="score",
    )
    return metric_hit_rate(scored, score_col="score", max_calls=budget)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", required=True, help="directories or globs to search")
    ap.add_argument("--target", default="parp1")
    ap.add_argument("--budget", type=int, default=3000)
    args = ap.parse_args()

    histories: list[str] = []
    for root in args.roots:
        for base in sorted(glob.glob(root)):
            histories.extend(sorted(glob.glob(os.path.join(base, "**", "history.csv"), recursive=True)))
    histories = sorted(set(histories))
    if not histories:
        print("no history.csv found under the given roots", file=sys.stderr)
        return 2

    by_combo: dict[tuple, list[tuple[str, float, int]]] = {}
    skipped: list[str] = []
    for h in histories:
        cfg_path = os.path.join(os.path.dirname(h), "config.json")
        if not os.path.exists(cfg_path):
            skipped.append(f"{h}: no config.json beside it")
            continue
        with open(cfg_path, encoding="utf-8") as fh:
            key = config_key(json.load(fh))
        rate = score_history(h, args.target, args.budget)
        if rate is None:
            skipped.append(f"{h}: no scorable rows")
            continue
        with open(h, encoding="utf-8") as fh:
            n_rows = sum(1 for _ in fh) - 1
        by_combo.setdefault(key, []).append((h, rate, n_rows))

    print(f"target hit.{args.target}   budget {args.budget}   runs scored {sum(len(v) for v in by_combo.values())}")
    print()
    print(f"{'sigma':>6} {'batch':>6} {'bucket':>7} | {'seeds':>5} {'rows':>6} | {'hit rate % (mean)':>18} {'sd':>6} | per seed")
    print("-" * 104)

    rows = []
    for key in sorted(by_combo, key=lambda k: tuple(-1 if x is None else x for x in k)):
        runs = by_combo[key]
        rates = [r for _, r, _ in runs]
        total_rows = sum(n for _, _, n in runs)
        mean = statistics.mean(rates)
        sd = statistics.stdev(rates) if len(rates) > 1 else float("nan")
        rows.append((key, mean, sd, rates))
        sigma, batch, bucket = key
        per_seed = "  ".join(f"{r:5.2f}" for r in sorted(rates, reverse=True))
        sd_s = "    --" if len(rates) < 2 else f"{sd:6.2f}"
        print(
            f"{str(sigma):>6} {str(batch):>6} {str(bucket):>7} | {len(runs):>5} {total_rows:>6} |"
            f" {mean:18.2f} {sd_s} | {per_seed}"
        )

    if rows:
        print()
        best = max(rows, key=lambda r: r[1])
        worst = min(rows, key=lambda r: r[1])
        spread_within = statistics.mean(r[2] for r in rows if r[2] == r[2] and len(r[3]) > 1)
        print(f"best  : sigma={best[0][0]} batch={best[0][1]} bucket={best[0][2]}  {best[1]:.2f}%")
        print(f"worst : sigma={worst[0][0]} batch={worst[0][1]} bucket={worst[0][2]}  {worst[1]:.2f}%")
        print(f"spread between combinations: {best[1] - worst[1]:.2f} points")
        print(f"mean seed-to-seed sd within a combination: {spread_within:.2f} points")
        print()
        if best[1] - worst[1] < 2 * spread_within:
            print("The best-worst gap is smaller than twice the within-combination noise.")
            print("On this evidence no configuration is distinguishable from another.")

    if skipped:
        print(f"\nskipped {len(skipped)}:")
        for s in skipped[:10]:
            print(f"  {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
