#!/usr/bin/env python3
"""Compare two lead configurations on similarity to the seed, task by task.

    python reinvent4/tools/compare_lead_similarity.py --split test \
        --arm 'sigma=512 batch=8 (frozen)' /mnt/weka/$USER/results/lead-sim/figures.json \
        --arm 'sigma=128 batch=32'        /mnt/weka/$USER/results/lead-sim/s128b32.json

Both inputs are `lead_similarity_by_task.py` outputs. This reads them and prints nothing
it did not find there; it computes no similarity of its own.

**Why this exists.** On lead the leaderboard metric cannot tell two configurations apart
-- every run falls back to its seed's docking score, so all of them tie exactly (`16-`).
The lead row was therefore selected on a SECONDARY diagnostic, mean Tanimoto drift toward
the seed, which the validation ANOVA (job `436625`) found monotone in `batch_size` and
`sigma`. That selection has never been checked on the held-out tasks. This is the check:
if the diagnostic generalises, the arm it chose should lead on the test tasks too.

It refuses two things. Arms that do not cover the same task set, because a mean over
different tasks is not a comparison. And a split that is missing from either input, since
`lead_similarity_by_task.py` keeps validation and test in separate branches precisely so
they cannot be pooled by accident.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

FIELDS = ("mean", "sd", "max", "n_ge_06", "n")


def load_split(path: str, split: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    branch = (doc.get("splits") or {}).get(split)
    if not branch or not branch.get("by_task"):
        raise KeyError(split)
    return branch["by_task"]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--arm", action="append", nargs=2, metavar=("LABEL", "FIGURES_JSON"),
                    required=True, help="a label and a lead_similarity_by_task.py output")
    ap.add_argument("--split", default="test", choices=["validation", "test"])
    args = ap.parse_args()

    if len(args.arm) < 2:
        print("REFUSING: need at least two --arm to compare.", file=sys.stderr)
        return 2

    arms = []
    for label, path in args.arm:
        try:
            arms.append((label, load_split(path, args.split)))
        except KeyError:
            print(f"REFUSING: {path} has no {args.split!r} split with per-task data.",
                  file=sys.stderr)
            return 2

    task_sets = [frozenset(by_task) for _, by_task in arms]
    if len(set(task_sets)) != 1:
        print("REFUSING: the arms do not cover the same tasks, so their means are not "
              "comparable.", file=sys.stderr)
        for (label, _), ts in zip(arms, task_sets):
            print(f"  {label}: {len(ts)} tasks {sorted(ts)}", file=sys.stderr)
        return 2
    tasks = sorted(task_sets[0])

    print(f"lead similarity to the seed, {args.split} split, {len(tasks)} tasks")
    print(f"metric: raw Tanimoto to the seed molecule; the floor the task needs is 0.60")
    print()
    head = f"{'task':>12} |"
    for label, _ in arms:
        head += f" {label:>26}"
    if len(arms) == 2:
        head += f" | {'delta':>8}"
    print(head)
    print("-" * len(head))

    totals = {label: [] for label, _ in arms}
    for t in tasks:
        line = f"{t:>12} |"
        means = []
        for label, by_task in arms:
            s = by_task[t]
            means.append(s["mean"])
            totals[label].append(s["mean"])
            line += f"   {s['mean']:.4f} ±{s['sd']:.4f} max {s['max']:.3f}"
        if len(arms) == 2:
            line += f" | {means[1] - means[0]:+8.4f}"
        print(line)

    print()
    line = f"{'MEAN':>12} |"
    ms = []
    for label, _ in arms:
        m = sum(totals[label]) / len(totals[label])
        ms.append(m)
        line += f"   {m:.4f}" + " " * 20
    if len(arms) == 2:
        line += f" | {ms[1] - ms[0]:+8.4f}"
    print(line)

    print()
    for label, by_task in arms:
        n06 = sum(by_task[t]["n_ge_06"] for t in tasks)
        n = sum(by_task[t]["n"] for t in tasks)
        best = max(by_task[t]["max"] for t in tasks)
        print(f"  {label}: {n:,} molecules, best {best:.4f}, {n06} at or above 0.60")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
