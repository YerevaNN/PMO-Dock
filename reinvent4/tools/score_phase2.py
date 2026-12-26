#!/usr/bin/env python3
"""Score a finished Phase 2 tree into the numbers a leaderboard row is made of.

    python reinvent4/tools/score_phase2.py --category hit  --split test \
        --root /mnt/weka/$USER/results/phase2/hit-428510 --budget 3000
    python reinvent4/tools/score_phase2.py --category spec --split validation \
        --root /mnt/weka/$USER/results/phase2/spec-validation-428511 --budget 3000

Deliberately thin, for the same reason `analyze_sweep.py` is: every number comes from
`benchmark/metrics/task_metrics.py` through the same column mapping and the same
`constraints_for()` the rest of the repo uses. This file chooses no thresholds and
defines no metric of its own.

**The two metrics are different, and the difference is the whole point of the spec task.**

* hit  -> `metric_hit_rate`, percent of the BUDGET (not of the rows present) satisfying
  the task's full constraint set. Dividing by the budget is what makes a truncated run
  score as a low rate rather than as missing data, which is why every run is checked for
  exactly `--budget` rows first.
* spec -> `metric_spec_margin_topk_mean`, the mean of the top-10 (docking - antitarget
  docking) margins. A molecule that docks superbly against 6nzp and equally well against
  the antitarget scores zero here. There is no hit rate for spec.

**The split is asserted, not assumed.** `--split test` refuses a validation task and
`--split validation` refuses a held-out one, by positive membership in the relevant tuple
of `benchmark/splits.py`. A table that mixed the two would look exactly like a correct
one -- it would simply have more columns -- and that is the error the splits module was
written to make impossible.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import statistics
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmark.splits import (  # noqa: E402
    HIT_TEST_TARGETS, HIT_VALIDATION_TARGETS,
    SPEC_TEST_ANTITARGETS, SPEC_VALIDATION_ANTITARGETS,
)
from reinvent4.tools.verify_phase0 import HISTORY_TO_METRIC, constraints_for  # noqa: E402

SEED_RE = re.compile(r"seed-(\d+)")
SPEC_TOPK = 10  # the paper's k for the spec margin; task_metrics.py says do not change it


def _allowed(category: str, split: str) -> tuple:
    table = {
        ("hit", "test"): HIT_TEST_TARGETS,
        ("hit", "validation"): HIT_VALIDATION_TARGETS,
        ("spec", "test"): SPEC_TEST_ANTITARGETS,
        ("spec", "validation"): SPEC_VALIDATION_ANTITARGETS,
    }
    return table[(category, split)]


def score_run(path: str, category: str, oracle: str, budget: int):
    """(value, n_rows) for one history.csv, or (None, n_rows) if it cannot be scored."""
    import pandas as pd

    from benchmark.metrics.task_metrics import (
        HitRange, compute_binary_hits, metric_hit_rate, metric_spec_margin_topk_mean,
    )

    df = pd.read_csv(path)
    n_rows = len(df)
    if df.empty:
        return None, n_rows
    renamed = df.rename(columns=HISTORY_TO_METRIC)

    if category == "spec":
        if "antitarget_docking_score" not in renamed.columns:
            return None, n_rows
        return metric_spec_margin_topk_mean(renamed, k=SPEC_TOPK), n_rows

    constraints = constraints_for(f"hit.{oracle}", oracle)
    constraints = {k: v for k, v in constraints.items() if k in renamed.columns}
    if not constraints:
        return None, n_rows
    prop_cols = list(constraints)
    # out_col / score_col are passed explicitly and must agree: compute_binary_hits
    # defaults to "hit" while metric_hit_rate defaults to "score", so relying on either
    # default raises KeyError on the column the other one wrote. analyze_sweep.py:70-76
    # names both for the same reason.
    scored = compute_binary_hits(
        renamed, prop_cols=prop_cols,
        hit_ranges={c: HitRange(*constraints[c]) for c in prop_cols},
        out_col="score",
    )
    return metric_hit_rate(scored, score_col="score", max_calls=budget), n_rows


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--category", choices=["hit", "spec"], required=True)
    ap.add_argument("--split", choices=["test", "validation"], required=True)
    ap.add_argument("--root", required=True, help="the per-job Phase 2 root, holding one dir per shard")
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--allow-short", action="store_true",
                    help="score runs whose history is not exactly --budget rows. Off by "
                         "default: a short history becomes a wrong number, silently.")
    args = ap.parse_args()

    allowed = _allowed(args.category, args.split)
    shards = sorted(d for d in glob.glob(os.path.join(args.root, "*")) if os.path.isdir(d))
    if not shards:
        print(f"no shard directories under {args.root}", file=sys.stderr)
        return 2

    # --- split assertion, before anything is scored ---------------------------------
    bad = []
    for shard in shards:
        name = os.path.basename(shard)
        key = name.split("_", 1)[-1] if args.category == "spec" else name
        if key not in allowed:
            bad.append(f"  {name} -> {key!r}")
    if bad:
        print(
            f"REFUSING: these shards are not {args.category} {args.split.upper()} tasks:\n"
            + "\n".join(bad)
            + f"\nthe {args.split} tasks are: {', '.join(allowed)}\n"
            "A table mixing the two sides of the split looks exactly like a correct one.",
            file=sys.stderr,
        )
        return 2

    label = "hit rate %" if args.category == "hit" else f"top-{SPEC_TOPK} margin"
    print(f"{args.category} {args.split}   budget {args.budget}   metric: {label}")
    print(f"root: {args.root}")
    print()
    print(f"{'task':<16} {'seeds':>5} {'mean':>9} {'sd':>8}  | per seed")
    print("-" * 96)

    rc = 0
    all_means = []
    for shard in shards:
        name = os.path.basename(shard)
        key = name.split("_", 1)[-1] if args.category == "spec" else name
        oracle = name
        per_seed: dict[int, float] = {}
        short = []
        for h in sorted(glob.glob(os.path.join(shard, "**", "history.csv"), recursive=True)):
            m = SEED_RE.search(h)
            if m is None:
                continue
            value, n_rows = score_run(h, args.category, oracle, args.budget)
            if n_rows != args.budget:
                short.append((h, n_rows))
                if not args.allow_short:
                    continue
            if value is not None:
                per_seed[int(m.group(1))] = value

        for h, n in short:
            print(f"  WARNING: {n} rows (expected {args.budget}): {h}", file=sys.stderr)
            rc = 1

        if not per_seed:
            print(f"{key:<16} {0:>5} {'—':>9} {'—':>8}  | nothing scorable")
            rc = 1
            continue

        seeds = sorted(per_seed)
        vals = [per_seed[s] for s in seeds]
        mean = statistics.fmean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        all_means.append(mean)
        print(f"{key:<16} {len(vals):>5} {mean:>9.3f} {sd:>8.3f}  | "
              + " ".join(f"{v:6.2f}" for v in vals))

    if all_means:
        print("-" * 96)
        print(f"{'mean over tasks':<16} {len(all_means):>5} {statistics.fmean(all_means):>9.3f}")
    if rc:
        print("\nincomplete or short runs were found; the numbers above are NOT a "
              "leaderboard row", file=sys.stderr)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
