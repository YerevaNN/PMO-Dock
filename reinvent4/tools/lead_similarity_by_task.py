#!/usr/bin/env python3
"""Similarity-to-the-seed distributions, per task and per hyperparameter combination.

    python reinvent4/tools/lead_similarity_by_task.py \
        --roots '/mnt/weka/$USER/results/sweeps/lead-reinvent-435534/shard-*' \
                '/mnt/weka/$USER/results/sweeps/lead-reinvent-436257/shard-*' \
                '/mnt/weka/$USER/results/phase2/lead_reinvent-436089' \
        --out /mnt/weka/$USER/results/lead-sim/figures.json

WHAT THIS ADDS over `lead_distributions.py`. That tool pools every validation molecule
into one similarity distribution. Pooling is the right default for "where are the
molecules", and it is the wrong one for "is this failure uniform". A single pooled curve
cannot distinguish a generator that is equally far from every seed from one that is close
on `parp1` and hopeless on `5ht1b` -- and those have different next steps. This tool
keeps the (task x combination) cell intact: 6 validation tasks x 24 combinations, plus
the held-out tasks at whatever configuration they were run with.

THE SPLITS ARE NEVER POOLED. Validation and test live in separate branches of the output
and are never summed, averaged or histogrammed together. A task in neither split is a
hard error rather than a third bucket: `benchmark/splits.py` is the authority, and a
lead task is a (target, start molecule) PAIR -- `parp1` appears in both splits at
different indices, so a target-level check would silently merge them.

THE LEAD MOLECULE IS EXCLUDED throughout, via `inception_seed.lead_forms`. An
inception-seeded run holds the lead in replay memory and resamples it, scoring it at
similarity 1.0 by construction. Left in, every seeded run shows a spike at 1.0 and the
per-task panels would differ by which tasks happen to be seeded -- the artefact of job
436060, which read as a treatment effect of inception seeding. Rows at similarity >=
0.999 are canonicalised and matched; below that no generated molecule can be the lead,
so the expensive canonicalisation is skipped.

This file computes the numbers. `render_lead_similarity.py` draws them and computes
nothing, so a figure cannot disagree with its caption.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmark.splits import LEAD_TEST_TASKS, LEAD_VALIDATION_TASKS  # noqa: E402
from reinvent4.tools.analyze_lead_screen import RUN_RE, arm_of as _mech_arm  # noqa: E402,F401
from reinvent4.tools.select_lead_config import arm_of  # noqa: E402

SIM_COL = "raw_similarity"
LEAD_SIM_EXACT = 0.999     # a molecule identical to the lead has Tanimoto exactly 1.0
SIM_FLOOR = 0.6            # lead.sim_06
SIM_FLOOR_LOW = 0.4        # the sim_04 tier, reported for context only
BINS = 50
DRIFT_N = 50


def _stats(vals, np):
    """Everything the page shows for one cell, computed once, here."""
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None
    counts, _edges = np.histogram(a, bins=BINS, range=(0.0, 1.0))
    return {
        "n": int(a.size),
        "hist": [int(c) for c in counts],
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)) if a.size > 1 else None,
        "min": float(a.min()),
        "max": float(a.max()),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p99": float(np.percentile(a, 99)),
        "n_ge_06": int((a >= SIM_FLOOR).sum()),
        "n_ge_04": int((a >= SIM_FLOOR_LOW).sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=int, default=1000)
    args = ap.parse_args()

    import numpy as np
    import pandas as pd

    from benchmark.actives_loader import lead_seed_ds, lead_seed_smiles
    from reinvent4.inception_seed import canonical, lead_forms

    split_of = {}
    for t in LEAD_VALIDATION_TASKS:
        split_of[tuple(t)] = "validation"
    for t in LEAD_TEST_TASKS:
        split_of[tuple(t)] = "test"

    histories: list[str] = []
    for root in args.roots:
        for base in sorted(glob.glob(root)):
            histories.extend(sorted(glob.glob(os.path.join(base, "**", "history.csv"),
                                              recursive=True)))
    histories = sorted(set(histories))
    if not histories:
        print("no history.csv found under the given roots", file=sys.stderr)
        return 2

    cells: dict[tuple, dict] = {}
    forms_cache: dict[tuple, set] = {}
    short_runs = 0
    unknown: set[tuple] = set()

    for h in histories:
        m = RUN_RE.search(h)
        cfg_path = os.path.join(os.path.dirname(h), "config.json")
        if m is None or not os.path.exists(cfg_path):
            continue
        start_idx, target = int(m.group(1)), m.group(2)
        task = (target, start_idx)
        split = split_of.get(task)
        if split is None:
            unknown.add(task)
            continue

        with open(cfg_path, encoding="utf-8") as fh:
            arm = arm_of(json.load(fh))

        df = pd.read_csv(h)
        if df.empty or SIM_COL not in df.columns:
            continue
        if len(df) < args.budget:
            short_runs += 1
        sim = pd.to_numeric(df[SIM_COL], errors="coerce")
        keep = sim.notna()

        # Only rows that could BE the lead are canonicalised; nothing below 0.999 can be.
        if "smiles" in df.columns:
            if task not in forms_cache:
                forms_cache[task] = set(lead_forms(lead_seed_smiles(*task)))
            suspect = keep & (sim >= LEAD_SIM_EXACT)
            if bool(suspect.any()):
                canon = df.loc[suspect, "smiles"].astype(str).map(
                    lambda x: canonical(x.strip()))
                keep.loc[suspect] = ~canon.isin(forms_cache[task])

        vals = sim[keep]
        if vals.empty:
            continue

        key = (split, task, arm)
        rec = cells.setdefault(key, {"vals": [], "drift": [], "runs": 0})
        rec["vals"].extend(float(v) for v in vals)
        rec["runs"] += 1
        rec["drift"].append((float(vals.iloc[:DRIFT_N].mean()),
                             float(vals.iloc[-DRIFT_N:].mean())))

    if unknown:
        print("REFUSING: these runs are in neither lead split:", file=sys.stderr)
        for t in sorted(unknown):
            print(f"  {t[0]} mol {t[1]}", file=sys.stderr)
        return 2
    if not cells:
        print("no usable similarity columns found", file=sys.stderr)
        return 2

    out = {
        "provenance": {
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
            "roots": list(args.roots),
            "budget": args.budget,
            "histories_read": len(histories),
            "short_runs": short_runs,
            "bins": BINS,
            "sim_floor": SIM_FLOOR,
            "sim_floor_low": SIM_FLOOR_LOW,
            "lead_excluded_at": LEAD_SIM_EXACT,
            "drift_n": DRIFT_N,
        },
        "edges": [round(i / BINS, 6) for i in range(BINS + 1)],
        "splits": {},
    }

    for split in ("validation", "test"):
        keys = [k for k in cells if k[0] == split]
        if not keys:
            continue
        tasks = sorted({k[1] for k in keys})
        arms = sorted({k[2] for k in keys}, key=lambda a: tuple(-1 if v is None else v
                                                               for v in a))
        branch = {
            "tasks": [{"target": t[0], "idx": t[1],
                       "seed_ds": float(lead_seed_ds(*t)),
                       "seed_smiles": lead_seed_smiles(*t)} for t in tasks],
            "arms": [list(a) for a in arms],
            "cells": {},
            "by_task": {},
            "by_arm": {},
            "by_axis": {"sigma": {}, "batch_size": {}, "bucket_size": {}},
        }

        for (_s, task, arm), rec in sorted((k, v) for k, v in cells.items() if k[0] == split):
            st = _stats(rec["vals"], np)
            if st is None:
                continue
            st["runs"] = rec["runs"]
            if rec["drift"]:
                st["first50"] = sum(d[0] for d in rec["drift"]) / len(rec["drift"])
                st["last50"] = sum(d[1] for d in rec["drift"]) / len(rec["drift"])
                st["drift"] = st["last50"] - st["first50"]
            branch["cells"][f"{task[0]}:{task[1]}|{arm[0]}:{arm[1]}:{arm[2]}"] = st

        def pooled(pred):
            vals, drift, runs = [], [], 0
            for (s, task, arm), rec in cells.items():
                if s != split or not pred(task, arm):
                    continue
                vals.extend(rec["vals"])
                drift.extend(rec["drift"])
                runs += rec["runs"]
            st = _stats(vals, np)
            if st is None:
                return None
            st["runs"] = runs
            if drift:
                st["first50"] = sum(d[0] for d in drift) / len(drift)
                st["last50"] = sum(d[1] for d in drift) / len(drift)
                st["drift"] = st["last50"] - st["first50"]
            return st

        for t in tasks:
            branch["by_task"][f"{t[0]}:{t[1]}"] = pooled(lambda task, arm, t=t: task == t)
        for a in arms:
            branch["by_arm"][f"{a[0]}:{a[1]}:{a[2]}"] = pooled(
                lambda task, arm, a=a: arm == a)
        for i, axis in enumerate(("sigma", "batch_size", "bucket_size")):
            for level in sorted({a[i] for a in arms},
                                key=lambda v: -1 if v is None else v):
                branch["by_axis"][axis][str(level)] = pooled(
                    lambda task, arm, i=i, level=level: arm[i] == level)
        branch["all"] = pooled(lambda task, arm: True)
        out["splits"][split] = branch

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)

    for split, br in out["splits"].items():
        a = br["all"]
        print(f"{split:>10}: {len(br['tasks'])} tasks x {len(br['arms'])} combinations, "
              f"{a['runs']} runs, {a['n']:,} molecules, mean {a['mean']:.4f}, "
              f"max {a['max']:.3f}, >= {SIM_FLOOR}: {a['n_ge_06']}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
