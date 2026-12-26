#!/usr/bin/env python3
"""Score the Mol2Mol lead validation grid, keyed by every axis the grid varies.

    python reinvent4/tools/analyze_lead_grid.py \
        --roots '/mnt/weka/$USER/results/sweeps/lead-mol2mol-453185/shard-*' --budget 1000

WHY THIS EXISTS RATHER THAN analyze_lead_screen.py. That file's `arm_of` keys an arm by
(warmup, dock_gate, bucket_size), which is the MECHANISM screen's axis set. The
hyperparameter grid in `reinvent4/lead/hparams.yaml` varies five axes -- sigma,
batch_size, distance_threshold, temperature, bucket_size -- and `config_key` elsewhere in
`tools/` reads only three of them. Scoring this grid with either would silently average
over the axes it does not read, reporting a handful of arms where the grid ran 24. This
file reads all five from each run's own `config.json`, so the key is the configuration.

It chooses no thresholds and no metric of its own: the lead score comes from
`analyze_lead_screen.score_run`, which is the paper's rule (arXiv:2610.19011 s2.2) --
top-1 docking among molecules satisfying H, with the seed-score fallback.

BOTH FLOORS ARE REPORTED, AND WHICH ONE IS "THE" METRIC CHANGED ON 2026-12-21.

`floor="seed"` is now THE LEAD METRIC. The user dropped the per-target hit docking floor
from the lead filter that day, leaving QED, SA and similarity; filtering on those and
taking `max(seed_ds, best passer)` is exactly what `floor="seed"` computes. Job 471684
confirmed it agrees with `score_lead_qedsa.py` on all 81 lead Phase 2 runs.

`floor="hit"` is the SUPERSEDED rule -- the paper's (arXiv:2610.19011 s2.2). It is still
printed, and still the one to use when comparing against `benchmark/paper_figure_rows.json`,
whose rows were produced with the floor in.

The reason for the change was already visible here: no lead seed clears its own target's
hit floor (measured, job 437378; re-measured across all 15 tasks as 13 of 15 by jobs
464229/464241/464244), so the old rule asked a lead run to beat a bar its starting
molecule fails, and whole sweeps came back 100 % fallback (job 436591: 432 of 432). A
table that is all fallback has measured nothing, and the fallback count is what says so.

Runs that did not spend their budget are counted and scored SEPARATELY. Their metric is
computed over fewer oracle calls than the benchmark specifies and is not comparable.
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

from reinvent4.tools.analyze_lead_screen import FLOOR_HIT, FLOOR_SEED, score_run  # noqa: E402

RUN_RE = re.compile(r"start_mol_idx-(\d+)/([^/]+)/seed-(\d+)")

AXES = ("sigma", "batch_size", "distance_threshold", "temperature", "bucket_size")


def grid_key(cfg: dict) -> tuple:
    """Every axis `lead/hparams.yaml` varies, read from the run's own config."""
    params = cfg.get("parameters") or {}
    learning = cfg.get("learning_strategy") or {}
    dfilter = cfg.get("diversity_filter") or {}
    return (
        learning.get("sigma"),
        params.get("batch_size"),
        params.get("distance_threshold"),
        params.get("temperature"),
        dfilter.get("bucket_size"),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--budget", type=int, default=1000)
    args = ap.parse_args()

    histories: list[str] = []
    for root in args.roots:
        for base in sorted(glob.glob(root)):
            histories.extend(sorted(glob.glob(os.path.join(base, "**", "history.csv"),
                                              recursive=True)))
    histories = sorted(set(histories))
    if not histories:
        print("no history.csv found under the given roots", file=sys.stderr)
        return 2

    by_key: dict[tuple, dict] = {}
    unreadable: list[str] = []

    for path in histories:
        m = RUN_RE.search(path)
        if not m:
            unreadable.append(f"{path}: path does not name (start_mol, target, seed)")
            continue
        start_idx, target, seed = int(m.group(1)), m.group(2), int(m.group(3))

        cfg_path = os.path.join(os.path.dirname(path), "config.json")
        if not os.path.exists(cfg_path):
            unreadable.append(f"{path}: no config.json beside it; axes unknown")
            continue
        with open(cfg_path) as fh:
            key = grid_key(json.load(fh))
        if any(v is None for v in key):
            unreadable.append(f"{cfg_path}: config does not carry all of {AXES}")
            continue

        try:
            hit = score_run(path, target, start_idx, floor=FLOOR_HIT)
            seed_floor = score_run(path, target, start_idx, floor=FLOOR_SEED)
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            unreadable.append(f"{path}: {type(exc).__name__}: {exc}")
            continue
        if hit is None or seed_floor is None:
            unreadable.append(f"{path}: empty history")
            continue

        score_h, fb_h, passers_h, n_rows = hit
        score_s, fb_s, passers_s, _ = seed_floor
        full = n_rows >= args.budget

        rec = by_key.setdefault(key, {"full": [], "short": [], "fb_hit": 0, "fb_seed": 0,
                                      "seed_scores": [], "passers": [], "calls": []})
        rec["calls"].append(n_rows)
        (rec["full"] if full else rec["short"]).append(score_h)
        if full:
            rec["seed_scores"].append(score_s)
            rec["fb_hit"] += int(fb_h)
            rec["fb_seed"] += int(fb_s)
            rec["passers"].append(passers_h)

    def sd(xs):
        return statistics.stdev(xs) if len(xs) > 1 else 0.0

    print(f"{len(histories)} runs under {len(by_key)} configurations; budget {args.budget}")
    print()
    print("benchmark metric = lead score at the HIT docking floor (`floor=hit`).")
    print("`seed-floor` IS the lead metric as of 2026-12-21 -- it asks whether the agent")
    print("improved on its own starting molecule. Both carry the paper's fallback rule.")
    print()
    hdr = (f"{'sigma':>6} {'batch':>6} {'dist':>7} {'temp':>5} {'bucket':>7} |"
           f" {'full':>4} {'short':>5} {'calls/run':>10} |"
           f" {'fb(hit)':>8} {'lead':>7} {'sd':>6} |"
           f" {'fb(seed)':>9} {'seed-fl':>8} {'sd':>6} | {'H-pass':>7}")
    print(hdr)
    print("-" * len(hdr))
    for key in sorted(by_key, key=lambda k: tuple(float(x) for x in k)):
        r = by_key[key]
        full = r["full"]
        mean_calls = statistics.mean(r["calls"]) if r["calls"] else 0
        lead = statistics.mean(full) if full else float("nan")
        seedfl = statistics.mean(r["seed_scores"]) if r["seed_scores"] else float("nan")
        passers = statistics.mean(r["passers"]) if r["passers"] else float("nan")
        print(f"{key[0]:>6} {key[1]:>6} {key[2]:>7} {key[3]:>5} {key[4]:>7} |"
              f" {len(full):>4} {len(r['short']):>5} {mean_calls:>10.0f} |"
              f" {r['fb_hit']:>8} {lead:>7.3f} {sd(full):>6.3f} |"
              f" {r['fb_seed']:>9} {seedfl:>8.3f} {sd(r['seed_scores']):>6.3f} |"
              f" {passers:>7.1f}")

    print()
    print("`full`/`short` = runs that did and did not spend the budget; only `full` runs")
    print("are scored into the columns right of `calls/run`.")
    print("`fb(...)` counts runs whose reported score IS the seed's docking score. An arm")
    print("whose fallback count equals its `full` count has measured nothing.")

    if unreadable:
        print()
        print(f"{len(unreadable)} run(s) could not be scored:", file=sys.stderr)
        for line in unreadable:
            print(f"  {line}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
