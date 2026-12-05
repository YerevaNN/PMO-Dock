#!/usr/bin/env python3
"""Pick one hit configuration by its MEAN over the hit validation targets.

    python reinvent4/tools/select_hit_config.py \
        --target parp1 /nfs/dgx/raid/chem/gor/results/reinvent4/hit/2026-12-04-hparam \
        --target fa7   '/nfs/dgx/raid/chem/gor/results/sweeps/hit-500367/shard-*/reinvent4/hit/2026-12-05-hparam' \
        --target 5ht1b '/nfs/dgx/raid/chem/gor/results/sweeps/hit-500382/shard-*/reinvent4/hit/2026-12-05-hparam'

`analyze_sweep.py` scores one target. The benchmark does not select on one target: a
configuration is chosen by its mean over the *other validation tasks in the same
category*, so a per-target winner is not an answer. This script is the aggregation step
and nothing else -- it reuses `analyze_sweep.config_key` and `analyze_sweep.score_history`
so the hit rate it averages is the same number that tool prints, computed by
`benchmark/metrics/task_metrics.py` through `verify_phase0.constraints_for`.

Three guards, because each has already cost something in this project:

1. **Every target must be a hit VALIDATION target** (`benchmark/splits.py`). Selecting on
   a held-out target is the failure the split was encoded to prevent, so this refuses
   rather than warns.
2. **A combination must appear on every target**, or its mean is over a different set
   than its neighbour's and the comparison is void. Partial combinations are reported and
   excluded, never silently averaged.
3. **The grid order is read from each run's `config.json`**, never from the `exp-N`
   directory name. Sweep shards number their output `exp-0..exp-2` *within the shard*, so
   `shard-9-11/exp-0` is global combination 9. Matching on directory names would silently
   align three different configurations.

The last line is the one that matters: if the spread between combinations is within the
seed-to-seed noise, this says so and recommends no selection. A maximum over twelve noisy
means is not a finding.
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

from benchmark.splits import HIT_BUDGET, HIT_TEST_TARGETS, HIT_VALIDATION_TARGETS  # noqa: E402
from reinvent4.tools.analyze_sweep import config_key, score_history  # noqa: E402


def collect(roots: list[str], target: str, budget: int) -> dict[tuple, list[float]]:
    """{(sigma, batch, bucket): [hit rate per seed]} for one target."""
    histories: list[str] = []
    for root in roots:
        for base in sorted(glob.glob(root)):
            histories.extend(sorted(glob.glob(os.path.join(base, "**", "history.csv"), recursive=True)))

    by_combo: dict[tuple, list[float]] = {}
    for h in sorted(set(histories)):
        cfg_path = os.path.join(os.path.dirname(h), "config.json")
        if not os.path.exists(cfg_path):
            continue
        with open(cfg_path, encoding="utf-8") as fh:
            key = config_key(json.load(fh))
        rate = score_history(h, target, budget)
        if rate is not None:
            by_combo.setdefault(key, []).append(rate)
    return by_combo


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--target",
        action="append",
        nargs="+",
        metavar=("NAME", "ROOT"),
        required=True,
        help="target name followed by one or more directories/globs holding its runs",
    )
    ap.add_argument("--budget", type=int, default=HIT_BUDGET)
    args = ap.parse_args()

    spec = {t[0]: t[1:] for t in args.target}
    for name in spec:
        if name in HIT_TEST_TARGETS:
            print(
                f"REFUSING: {name!r} is a HELD-OUT TEST target. Selecting a configuration "
                f"on it leaks the test set. Validation targets: {', '.join(HIT_VALIDATION_TARGETS)}.",
                file=sys.stderr,
            )
            return 2
        if name not in HIT_VALIDATION_TARGETS:
            print(f"REFUSING: {name!r} is not a hit validation target.", file=sys.stderr)
            return 2

    missing = sorted(set(HIT_VALIDATION_TARGETS) - set(spec))
    per_target = {name: collect(roots, name, args.budget) for name, roots in spec.items()}
    for name, combos in per_target.items():
        if not combos:
            print(f"no scorable runs found for {name}", file=sys.stderr)
            return 2

    names = sorted(spec, key=lambda n: HIT_VALIDATION_TARGETS.index(n))
    common = set.intersection(*(set(c) for c in per_target.values()))
    partial = sorted(set().union(*(set(c) for c in per_target.values())) - common)

    print(f"hit configuration selection   budget {args.budget}")
    print(f"targets averaged: {', '.join(names)}")
    if missing:
        print(f"!! NOT A COMPLETE SELECTION -- missing validation target(s): {', '.join(missing)}")
    print(f"combinations present on all {len(names)} targets: {len(common)}")
    print()

    head = f"{'sigma':>6} {'batch':>6} {'bucket':>7} |"
    for n in names:
        head += f" {n:>8}"
    head += f" | {'MEAN':>8} {'sd(tgt)':>8} | {'sd(seed)':>9}"
    print(head)
    print("-" * len(head))

    rows = []
    for key in sorted(common, key=lambda k: tuple(-1 if x is None else x for x in k)):
        per = [statistics.mean(per_target[n][key]) for n in names]
        seed_sds = [
            statistics.stdev(per_target[n][key]) for n in names if len(per_target[n][key]) > 1
        ]
        mean = statistics.mean(per)
        sd_t = statistics.stdev(per) if len(per) > 1 else float("nan")
        sd_s = statistics.mean(seed_sds) if seed_sds else float("nan")
        rows.append((key, mean, sd_t, sd_s, per))
        line = f"{str(key[0]):>6} {str(key[1]):>6} {str(key[2]):>7} |"
        for v in per:
            line += f" {v:8.2f}"
        line += f" | {mean:8.2f} {sd_t:8.2f} | {sd_s:9.2f}"
        print(line)

    if partial:
        print(f"\nexcluded {len(partial)} combination(s) not present on every target:")
        for key in partial[:12]:
            have = [n for n in names if key in per_target[n]]
            print(f"  sigma={key[0]} batch={key[1]} bucket={key[2]}  only on {', '.join(have)}")

    if not rows:
        return 2

    best = max(rows, key=lambda r: r[1])
    worst = min(rows, key=lambda r: r[1])
    noise = statistics.mean(r[3] for r in rows if r[3] == r[3])
    spread = best[1] - worst[1]

    print()
    print(f"best  : sigma={best[0][0]} batch={best[0][1]} bucket={best[0][2]}  {best[1]:.2f}%")
    print(f"worst : sigma={worst[0][0]} batch={worst[0][1]} bucket={worst[0][2]}  {worst[1]:.2f}%")
    print(f"spread between combinations : {spread:.2f} points")
    print(f"mean seed-to-seed sd        : {noise:.2f} points")
    print()
    if spread < 2 * noise:
        print("NO SELECTION IS JUSTIFIED. The best-worst spread is inside twice the")
        print("seed-to-seed noise, so the ranking is not distinguishable from chance.")
        print("Freeze the shipped config and say it was not selected, or widen the grid.")
    else:
        print(f"Spread exceeds twice the seed noise. sigma={best[0][0]} batch={best[0][1]} "
              f"bucket={best[0][2]} is a defensible pick.")
    if missing:
        print()
        print(f"Still provisional: {', '.join(missing)} has not been swept.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
