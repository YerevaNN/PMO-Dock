#!/usr/bin/env python3
"""Emit the distribution figure data for the lead validation grid.

    python reinvent4/tools/lead_distributions.py \
        --roots '/mnt/weka/$USER/results/sweeps/lead-reinvent-435534/shard-*' \
                '/mnt/weka/$USER/results/sweeps/lead-reinvent-436257/shard-*' \
        --budget 1000 --out /mnt/weka/$USER/results/lead-dist/figures.json

**Why this exists.** `select_lead_config.py` answers "which arm wins" and gets the honest
answer "none, every run fell back". That tells you the grid is a null; it does not tell
you *where* the molecules actually are. This script emits the four per-molecule
distributions the lead task is scored on -- docking score, similarity to the lead, QED and
SA -- so the null can be read as a picture rather than taken on trust.

It computes NO new thresholds. H comes from `verify_phase0.constraints_for`, the same
function `analyze_lead_screen.py` and `analyze_sweep.py` use, and the history columns are
renamed through the same `HISTORY_TO_METRIC` map. If this file disagreed with the scorer
about what passes, the picture would be of a different experiment than the number.

**The cascade is the point.** Reporting four marginal pass rates invites the reader to
multiply them, which is wrong -- the constraints are correlated, and the whole question on
lead is whether a molecule can be similar to the seed AND drug-like AND dock well at the
same time. So the conditional cascade is computed on the real joint: of the molecules
passing QED, how many also pass SA, then docking, then similarity.

**The lead molecule is excluded**, for the reason spelled out in
`select_lead_config.similarity_of`: an inception-seeded run resamples the lead out of
replay memory and it scores 1.0 by construction, so counting it puts a spike at the right
edge of the similarity histogram in exactly the runs that have inception. The fast path
here only canonicalises rows at similarity >= `LEAD_SIM_EXACT`, since a molecule identical
to the lead has Tanimoto exactly 1.0; `test_lead_distributions.py` pins that against
`select_lead_config`'s exhaustive comparison, so the shortcut cannot silently diverge.

The validation-split guard is the same one every other tool in this family carries: the
lead split is BY (target, start molecule) PAIR, and `parp1` is both a validation and a
test target at different start molecules.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmark.splits import LEAD_BUDGET, LEAD_VALIDATION_TASKS  # noqa: E402
from reinvent4.tools.analyze_lead_screen import RUN_RE  # noqa: E402
from reinvent4.tools.select_lead_config import arm_of, lead_forms  # noqa: E402
from reinvent4.tools.verify_phase0 import HISTORY_TO_METRIC, constraints_for  # noqa: E402

# A molecule identical to the lead has Tanimoto exactly 1.0; floating point makes
# "exactly" worth a tolerance. Only rows at or above this are canonicalised.
LEAD_SIM_EXACT = 0.999

TASK_NAME = "lead.sim_06"
TREND_BINS = 20

# (metric column after renaming, history column, label, bin lo, bin hi, n bins, higher_is_better)
MEASURES = (
    ("docking_score", "raw_vina", "Docking score", 0.0, 16.0, 80, True),
    ("similarity_score", "raw_similarity", "Similarity to the lead", 0.0, 1.0, 50, True),
    ("qed_score", "qed", "QED", 0.0, 1.0, 50, True),
    ("sa_score", "raw_sa", "SA score", 1.0, 10.0, 45, False),
)


def histogram(values, lo, hi, nbins):
    import numpy as np

    counts, edges = np.histogram(np.clip(values, lo, hi), bins=nbins, range=(lo, hi))
    return {"edges": [float(e) for e in edges], "counts": [int(c) for c in counts]}


def describe(values):
    import numpy as np

    v = np.asarray(values, dtype=float)
    q = np.percentile(v, [1, 5, 25, 50, 75, 95, 99])
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if v.size > 1 else float("nan"),
        "min": float(v.min()),
        "max": float(v.max()),
        "p1": float(q[0]), "p5": float(q[1]), "p25": float(q[2]), "median": float(q[3]),
        "p75": float(q[4]), "p95": float(q[5]), "p99": float(q[6]),
    }


def read_run(path, lead):
    """The run's molecules with the lead's own rows dropped, renamed to metric columns."""
    import numpy as np
    import pandas as pd

    from rdkit import Chem, RDLogger

    df = pd.read_csv(path).rename(columns=HISTORY_TO_METRIC)
    if df.empty:
        return None, 0
    drop = np.zeros(len(df), dtype=bool)
    have_cols = "similarity_score" in df.columns and "smiles" in df.columns
    if lead is not None and have_cols:
        sim = pd.to_numeric(df["similarity_score"], errors="coerce")
        candidates = (sim >= LEAD_SIM_EXACT).fillna(False).to_numpy()
        if candidates.any():
            RDLogger.DisableLog("rdApp.*")
            forms = lead_forms(lead)
            for i in np.flatnonzero(candidates):
                mol = Chem.MolFromSmiles(str(df["smiles"].iloc[i]).strip())
                if mol is not None and Chem.MolToSmiles(mol) in forms:
                    drop[i] = True
    return df.loc[~drop], int(drop.sum())


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--budget", type=int, default=LEAD_BUDGET)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import numpy as np
    import pandas as pd

    from benchmark.actives_loader import lead_seed_ds, lead_seed_smiles

    histories: list[str] = []
    shards: set[str] = set()
    for root in args.roots:
        for base in sorted(glob.glob(root)):
            found = sorted(glob.glob(os.path.join(base, "**", "history.csv"), recursive=True))
            if found:
                shards.add(base)
            histories.extend(found)
    histories = sorted(set(histories))
    if not histories:
        print("no history.csv found under the given roots", file=sys.stderr)
        return 2

    validation = {(t, i) for t, i in LEAD_VALIDATION_TASKS}
    offenders: set[tuple] = set()

    cols = {name: [] for name, *_ in MEASURES}
    task_ix: list = []
    batch_ix: list = []
    call_ix: list = []
    runs = 0
    short = 0
    dropped_lead_rows = 0
    seen_tasks: set[tuple] = set()
    arms: set[tuple] = set()
    per_task_rows: dict = defaultdict(int)

    for h in histories:
        m = RUN_RE.search(h)
        cfg_path = os.path.join(os.path.dirname(h), "config.json")
        if m is None or not os.path.exists(cfg_path):
            continue
        start_idx, target = int(m.group(1)), m.group(2)
        task = (target, start_idx)
        if task not in validation:
            offenders.add(task)
            continue

        with open(cfg_path, encoding="utf-8") as fh:
            arm = arm_of(json.load(fh))
        arms.add(arm)

        df, n_dropped = read_run(h, lead_seed_smiles(target, start_idx))
        if df is None:
            continue
        runs += 1
        dropped_lead_rows += n_dropped
        if len(df) + n_dropped < args.budget:
            short += 1
        seen_tasks.add(task)
        per_task_rows[task] += len(df)

        missing = [c for c, *_ in MEASURES if c not in df.columns]
        if missing:
            raise KeyError(f"{h}: history lacks {missing}")
        for name, *_ in MEASURES:
            cols[name].append(pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float))
        calls = pd.to_numeric(df["oracle_calls"], errors="coerce").to_numpy(dtype=float)
        call_ix.append(calls)
        task_ix.append(np.full(len(df), f"{target}-{start_idx}", dtype=object))
        batch_ix.append(np.full(len(df), arm[1], dtype=object))

    if offenders:
        print("REFUSING: these runs are NOT lead validation tasks -- plotting a", file=sys.stderr)
        print("held-out task is the failure benchmark/splits.py exists to prevent:", file=sys.stderr)
        for t in sorted(offenders):
            print(f"  {t[0]} mol {t[1]}", file=sys.stderr)
        return 2
    if runs == 0:
        print("no lead validation runs under the given roots", file=sys.stderr)
        return 2

    data = {name: np.concatenate(v) for name, v in cols.items()}
    task_arr = np.concatenate(task_ix)
    batch_arr = np.concatenate(batch_ix)
    call_arr = np.concatenate(call_ix)
    n_mol = int(task_arr.size)

    # ---- H, applied exactly as the scorer applies it -------------------------------
    # The docking floor is per TARGET, so the pass mask is built task by task.
    ok = {name: np.zeros(n_mol, dtype=bool) for name, *_ in MEASURES}
    floors: dict = {}
    for target, idx in sorted(seen_tasks):
        cons = constraints_for(TASK_NAME, target)
        floors[f"{target}-{idx}"] = {k: [float(v[0]), float(v[1])] for k, v in cons.items()}
        sel = task_arr == f"{target}-{idx}"
        for name, *_ in MEASURES:
            lo, hi = cons[name]
            ok[name] |= sel & (data[name] >= float(lo)) & (data[name] <= float(hi))

    order = ["qed_score", "sa_score", "docking_score", "similarity_score"]
    cascade = []
    running = np.ones(n_mol, dtype=bool)
    for name in order:
        running = running & ok[name]
        cascade.append({"after": name, "n": int(running.sum())})
    marginal = {name: int(ok[name].sum()) for name in order}
    all_pass = int(running.sum())

    # ---- figure data ----------------------------------------------------------------
    measures_out = {}
    for name, hist_col, label, lo, hi, nbins, higher in MEASURES:
        v = data[name]
        finite = v[np.isfinite(v)]
        measures_out[name] = {
            "label": label,
            "history_column": hist_col,
            "higher_is_better": higher,
            "range": [lo, hi],
            "hist": histogram(finite, lo, hi, nbins),
            "stats": describe(finite),
            "n_pass": marginal[name],
            "pass_fraction": marginal[name] / n_mol,
            "hist_by_task": {
                t: histogram(v[(task_arr == t) & np.isfinite(v)], lo, hi, nbins)
                for t in sorted(set(task_arr.tolist()))
            },
            "stats_by_task": {
                t: describe(v[(task_arr == t) & np.isfinite(v)])
                for t in sorted(set(task_arr.tolist()))
            },
        }

    # ---- trend over the budget, by batch_size --------------------------------------
    bin_ix = np.clip(((call_arr - 1) // (args.budget / TREND_BINS)).astype(int), 0, TREND_BINS - 1)
    batches = sorted({int(b) for b in batch_arr.tolist()})
    trends = {}
    for name, *_ in MEASURES:
        v = data[name]
        series = {}
        for b in batches:
            sel = batch_arr == b
            series[str(b)] = [
                float(np.nanmean(v[sel & (bin_ix == k)])) if (sel & (bin_ix == k)).any() else None
                for k in range(TREND_BINS)
            ]
        series["all"] = [
            float(np.nanmean(v[bin_ix == k])) if (bin_ix == k).any() else None
            for k in range(TREND_BINS)
        ]
        trends[name] = series

    # ---- the seed molecules themselves ----------------------------------------------
    from rdkit import Chem

    from benchmark.computers import QED, SA

    seeds = {}
    for target, idx in sorted(seen_tasks):
        smi = lead_seed_smiles(target, idx)
        mol = Chem.MolFromSmiles(smi)
        qed = float(QED([mol], verb=False)[0]) if mol is not None else float("nan")
        sa = float(SA([mol], verb=False)[0]) if mol is not None else float("nan")
        ds = float(lead_seed_ds(target, idx))
        cons = constraints_for(TASK_NAME, target)
        seeds[f"{target}-{idx}"] = {
            "smiles": smi,
            "docking_score": ds,
            "qed": qed,
            "sa": sa,
            "passes_qed": bool(cons["qed_score"][0] <= qed <= cons["qed_score"][1]),
            "passes_sa": bool(cons["sa_score"][0] <= sa <= cons["sa_score"][1]),
            "passes_docking": bool(cons["docking_score"][0] <= ds <= cons["docking_score"][1]),
            "n_molecules": int(per_task_rows[(target, idx)]),
        }

    out = {
        "provenance": {
            "roots": list(args.roots),
            "n_shards": len(shards),
            "n_runs": runs,
            "n_short_runs": short,
            "n_arms": len(arms),
            "n_tasks": len(seen_tasks),
            "budget": args.budget,
            "n_molecules": n_mol,
            "n_lead_rows_excluded": dropped_lead_rows,
            "task_name": TASK_NAME,
            "trend_bins": TREND_BINS,
        },
        "constraints": floors,
        "measures": measures_out,
        "cascade": cascade,
        "marginal": marginal,
        "n_all_pass": all_pass,
        "trends": trends,
        "batches": [str(b) for b in batches],
        "seeds": seeds,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, allow_nan=True)

    print(f"runs {runs}   arms {len(arms)}   tasks {len(seen_tasks)}   "
          f"molecules {n_mol}   lead rows excluded {dropped_lead_rows}   short {short}")
    print()
    print(f"{'measure':>22} | {'mean':>8} {'median':>8} {'p95':>8} {'max':>8} | "
          f"{'pass':>8} {'pass %':>8}")
    print("-" * 82)
    for name, _h, label, *_ in MEASURES:
        s = measures_out[name]["stats"]
        print(f"{label:>22} | {s['mean']:8.3f} {s['median']:8.3f} {s['p95']:8.3f} "
              f"{s['max']:8.3f} | {marginal[name]:8d} {100 * marginal[name] / n_mol:7.3f}%")
    print()
    print("cascade (conditional, in order):")
    for step in cascade:
        print(f"  after {step['after']:>18}: {step['n']:>8}  "
              f"({100 * step['n'] / n_mol:.4f}%)")
    print(f"satisfying all of H: {all_pass}")
    print()
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
