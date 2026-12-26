#!/usr/bin/env python3
"""A validation grid as a task x configuration table: one cell per pair, hit or spec.

    python reinvent4/tools/validation_cells.py --category hit \
        --task parp1 '/mnt/weka/$USER/results/sweeps/hit-426193/shard-*/reinvent4/hit/2026-12-08-hparam' \
        --task fa7   '.../hit-426194/shard-*/...' \
        --task 5ht1b '.../hit-426195/shard-*/...'

    python reinvent4/tools/validation_cells.py --category spec \
        --task 6nzp_7uyt '/mnt/weka/$USER/results/sweeps/spec-429068/shard-*' \
        --task 6nzp_5ut5 '/mnt/weka/$USER/results/sweeps/spec-429069/shard-*'

`anova_sweep.py` asks whether any axis moves the score and answers with F statistics.
`select_hit_config.py` collapses each configuration to one mean over the tasks. Neither
ever prints the cell. This does: for every (task, configuration) pair, the mean score over
the seeds and its standard deviation.

**The two categories do not share a metric, and that difference is the point of the spec
task.** Hit is scored by `metric_hit_rate`, the percent of the BUDGET satisfying
`constraints_for('hit.<target>')`. Spec is scored by `metric_spec_margin_topk_mean` at
k=10, the mean over the top ten molecules of (docking - antitarget docking); a molecule
that docks superbly against both scores zero margin, so there is no hit rate for spec.
Both come from `score_phase2.score_run`, the function the Phase 2 leaderboard numbers are
computed with -- this file chooses no metric of its own, because a presentation tool that
re-derived one would be a second definition of the score.

Four refusals, each for a failure already paid for in this project:

1. **A task outside the VALIDATION split.** Printing a held-out task in the same table is
   how a test number gets quoted as a validation one later.
2. **A ragged grid.** Every cell must carry the SAME seed set. A cell averaged over three
   seeds beside one averaged over two is not comparable with it, and the blocked design
   these sweeps were run under assumes they match.
3. **A partial validation set.** A subset of the validation tasks is not the validation
   grid, and a row mean over it would be quietly wrong rather than loudly absent.
4. **A short run.** A history that is not exactly `--budget` rows did not spend its
   budget, and averaging it in understates or overstates the cell with nothing in the
   output saying so. This is the same rule `score_phase2.py` applies to Phase 2 trees.

The frozen configuration is read from the repo's own config for the category rather than
hardcoded, so the marked row is by construction the one the Phase 2 launcher would run.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmark.splits import (  # noqa: E402
    HIT_BUDGET,
    HIT_TEST_TARGETS,
    HIT_VALIDATION_TARGETS,
    SPEC_BUDGET,
    SPEC_TEST_ANTITARGETS,
    SPEC_VALIDATION_ANTITARGETS,
)
from reinvent4.tools.analyze_sweep import config_key  # noqa: E402
from reinvent4.tools.score_phase2 import SPEC_TOPK, score_run  # noqa: E402

SEED_RE = re.compile(r"seed-(\d+)")

CATEGORY = {
    "hit": {
        "budget": HIT_BUDGET,
        "validation": HIT_VALIDATION_TARGETS,
        "test": HIT_TEST_TARGETS,
        "config": os.path.join(PROJECT_ROOT, "reinvent4", "configs", "hit.json"),
        "label": "hit rate %",
        "unit": "%",
    },
    "spec": {
        "budget": SPEC_BUDGET,
        "validation": SPEC_VALIDATION_ANTITARGETS,
        "test": SPEC_TEST_ANTITARGETS,
        "config": os.path.join(PROJECT_ROOT, "reinvent4", "configs", "spec.json"),
        "label": f"top-{SPEC_TOPK} margin (kcal/mol)",
        "unit": "",
    },
}


def split_key(category: str, task: str) -> str:
    """The name the split is defined over: the target for hit, the antitarget for spec.

    `score_phase2.py` does exactly this -- a spec task is `6nzp_7uyt` and the split is a
    property of `7uyt`. Deriving it here rather than hardcoding the `6nzp` prefix keeps
    this working if the spec target ever changes.
    """
    return task.split("_", 1)[-1] if category == "spec" else task


def collect(roots, category: str, task: str, budget: int):
    """({combo: {seed: value}}, shards read, [short runs]) for one task."""
    out: dict[tuple, dict[int, float]] = {}
    shards: set[str] = set()
    short: list[tuple[str, int]] = []
    for root in roots:
        for base in sorted(glob.glob(root)):
            for h in sorted(glob.glob(os.path.join(base, "**", "history.csv"), recursive=True)):
                cfg_path = os.path.join(os.path.dirname(h), "config.json")
                m = SEED_RE.search(h)
                if not os.path.exists(cfg_path) or m is None:
                    continue
                with open(cfg_path, encoding="utf-8") as fh:
                    key = config_key(json.load(fh))
                value, n_rows = score_run(h, category, split_key(category, task), budget)
                if value is None:
                    continue
                if n_rows != budget:
                    short.append((h, n_rows))
                    continue
                out.setdefault(key, {})[int(m.group(1))] = value
                shards.add(base)
    return out, shards, short


def cell_stats(values: dict[int, float]) -> dict:
    """mean / sd / n over one (task, configuration) cell's seeds."""
    vals = [values[s] for s in sorted(values)]
    return {
        "n": len(vals),
        "seeds": sorted(values),
        # The per-seed values themselves. Kept so a published cell can be re-derived --
        # a bootstrap interval needs the sample, not just its mean and sd.
        "values": vals,
        "mean": statistics.mean(vals),
        "sd": statistics.stdev(vals) if len(vals) > 1 else float("nan"),
        "min": min(vals),
        "max": max(vals),
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--category", choices=sorted(CATEGORY), required=True)
    ap.add_argument(
        "--task",
        action="append",
        nargs="+",
        metavar=("NAME", "ROOT"),
        required=True,
        help="task name followed by one or more directories/globs holding its runs",
    )
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--frozen-config", default=None)
    ap.add_argument("--json", dest="json_out", default=None, help="also write the table here")
    ap.add_argument("--jobs", default="", help="job ids, printed in the provenance line")
    args = ap.parse_args()

    cat = CATEGORY[args.category]
    budget = args.budget if args.budget is not None else cat["budget"]
    frozen_path = args.frozen_config or cat["config"]
    spec = {t[0]: t[1:] for t in args.task}

    # --- refusal 1: the split ------------------------------------------------------
    for name in spec:
        key = split_key(args.category, name)
        if key in cat["test"]:
            print(
                f"REFUSING: {name!r} is a HELD-OUT TEST task. It does not belong in the "
                f"validation grid. Validation: {', '.join(cat['validation'])}.",
                file=sys.stderr,
            )
            return 2
        if key not in cat["validation"]:
            print(
                f"REFUSING: {name!r} is not a {args.category} validation task "
                f"(split key {key!r}).",
                file=sys.stderr,
            )
            return 2

    # --- refusal 3: a partial validation set ---------------------------------------
    have = {split_key(args.category, n) for n in spec}
    missing = [k for k in cat["validation"] if k not in have]
    if missing:
        print(
            f"REFUSING: the {args.category} validation grid needs all of "
            f"{', '.join(cat['validation'])}; missing {', '.join(missing)}.",
            file=sys.stderr,
        )
        return 2

    order = {split_key(args.category, n): n for n in spec}
    names = [order[k] for k in cat["validation"]]

    data: dict[str, dict[tuple, dict[int, float]]] = {}
    shards: dict[str, set] = {}
    shorts: list[tuple[str, int]] = []
    for name in names:
        data[name], shards[name], short = collect(spec[name], args.category, name, budget)
        shorts.extend(short)
        if not data[name]:
            print(f"REFUSING: no scorable runs found for {name!r}.", file=sys.stderr)
            return 2

    # --- refusal 4: short runs -----------------------------------------------------
    if shorts:
        print(
            f"REFUSING: {len(shorts)} run(s) are not exactly {budget} rows and did not "
            f"spend their budget:",
            file=sys.stderr,
        )
        for path, n in shorts[:10]:
            print(f"  {n:>6} rows  {path}", file=sys.stderr)
        if len(shorts) > 10:
            print(f"  ... and {len(shorts) - 10} more", file=sys.stderr)
        return 2

    combos = sorted(
        set.intersection(*(set(d) for d in data.values())),
        key=lambda k: tuple(-1 if x is None else x for x in k),
    )
    partial = sorted(set().union(*(set(d) for d in data.values())) - set(combos))
    if not combos:
        print("REFUSING: no configuration is present on every validation task.", file=sys.stderr)
        return 2

    # --- refusal 2: a ragged grid --------------------------------------------------
    seed_sets = {tuple(sorted(data[t][c])) for t in names for c in combos}
    if len(seed_sets) != 1:
        print(
            "REFUSING: cells do not share one seed set, so their means are not "
            "comparable. Seed sets found:",
            file=sys.stderr,
        )
        for s in sorted(seed_sets):
            print(f"  {list(s)}", file=sys.stderr)
        return 2
    seeds = list(next(iter(seed_sets)))

    frozen = None
    if os.path.exists(frozen_path):
        with open(frozen_path, encoding="utf-8") as fh:
            frozen = config_key(json.load(fh))

    # --- the table -----------------------------------------------------------------
    print(f"{args.category} VALIDATION grid, per (task, configuration) cell   budget {budget}")
    print(f"metric: {cat['label']}  (score_phase2.score_run, category {args.category!r})")
    print(f"tasks: {', '.join(names)}   seeds: {seeds} ({len(seeds)} per cell)")
    print(f"configurations: {len(combos)}   cells: {len(combos) * len(names)}   "
          f"runs: {len(combos) * len(names) * len(seeds)}")
    if args.jobs:
        print(f"jobs: {args.jobs}")
    for t in names:
        print(f"  {t}: {len(shards[t])} shard(s)")
    if partial:
        print(f"!! {len(partial)} configuration(s) not present on all tasks, EXCLUDED: {partial}")
    if frozen is None:
        print(f"!! frozen config not readable at {frozen_path}; no row marked")
    print()

    width = max(17, max(len(n) for n in names) + 4)
    head = f"{'sigma':>6} {'batch':>6} {'bucket':>7} |"
    for n in names:
        head += f" {n:>{width}}"
    head += f" | {'MEAN':>8}"
    print(head)
    print("-" * len(head))

    out_rows = []
    for c in combos:
        stats = {t: cell_stats(data[t][c]) for t in names}
        row_mean = statistics.mean(stats[t]["mean"] for t in names)
        mark = "  <-- FROZEN" if frozen is not None and c == frozen else ""
        line = f"{str(c[0]):>6} {str(c[1]):>6} {str(c[2]):>7} |"
        for t in names:
            line += f" {stats[t]['mean']:{width - 8}.3f} ±{stats[t]['sd']:6.3f}"
        line += f" | {row_mean:8.3f}{mark}"
        print(line)
        out_rows.append({
            "sigma": c[0], "batch_size": c[1], "bucket_size": c[2],
            "frozen": frozen is not None and c == frozen,
            "mean_over_tasks": row_mean,
            "per_task": {t: stats[t] for t in names},
        })

    print()
    print("per task, over all configurations (the spread a test number is read against):")
    for t in names:
        cell_means = [statistics.mean(data[t][c].values()) for c in combos]
        print(f"  {t:>12}: mean {statistics.mean(cell_means):8.3f}   "
              f"min {min(cell_means):8.3f}   max {max(cell_means):8.3f}   "
              f"sd(config) {statistics.stdev(cell_means):6.3f}   "
              f"mean sd(seed) {statistics.mean(stat['sd'] for stat in (cell_stats(data[t][c]) for c in combos)):6.3f}")

    if frozen is not None and frozen in combos:
        print()
        fr = next(r for r in out_rows if r["frozen"])
        print(f"FROZEN configuration sigma={frozen[0]} batch_size={frozen[1]} "
              f"bucket_size={frozen[2]}  ({os.path.relpath(frozen_path, PROJECT_ROOT)})")
        for t in names:
            s = fr["per_task"][t]
            print(f"  {t:>12}: {s['mean']:8.3f} ± {s['sd']:.3f}   "
                  f"(n={s['n']}, min {s['min']:.3f}, max {s['max']:.3f})")
        print(f"  {'MEAN':>12}: {fr['mean_over_tasks']:8.3f}")
    elif frozen is not None:
        print()
        print(f"!! the frozen configuration {frozen} is NOT in this grid.")

    if args.json_out:
        payload = {
            "category": args.category,
            "budget": budget,
            "metric": cat["label"],
            "tasks": names,
            "seeds": seeds,
            "jobs": args.jobs,
            "roots": {t: list(spec[t]) for t in names},
            "shards_read": {t: sorted(shards[t]) for t in names},
            "frozen": None if frozen is None else
                      {"sigma": frozen[0], "batch_size": frozen[1], "bucket_size": frozen[2]},
            "excluded_partial": [list(p) for p in partial],
            "rows": out_rows,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
