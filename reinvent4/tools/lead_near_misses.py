#!/usr/bin/env python3
"""Every validation molecule that came closest to satisfying H, and what stopped it.

    python reinvent4/tools/lead_near_misses.py \
        --roots '/mnt/weka/$USER/results/sweeps/lead-reinvent-435534/shard-*' \
                '/mnt/weka/$USER/results/sweeps/lead-reinvent-436257/shard-*'

WHY THIS EXISTS. The lead validation grid reports the same score for all twenty-four
combinations, because every run falls back to its seed's docking score. A tie that wide
invites one specific error: concluding "the generator produced nothing good" when the
truth might be "the generator produced good molecules that missed H on one axis". Those
are different findings with different next steps, and the aggregate tables cannot tell
them apart -- a run with 28,000 molecules failing only on similarity and a run with
28,000 molecules failing on everything both report `H-passers: 0`.

So this walks the same histories and reports, per constraint, how many molecules failed
on THAT axis alone. A molecule failing exactly one constraint is one axis away from
breaking the tie; a molecule failing three is not. It also prints every molecule that
cleared the similarity floor, whatever else it failed, because across this grid there
are few enough to list individually and each one is evidence about whether the
similarity constraint is reachable at all.

The lead molecule itself is EXCLUDED throughout (`inception_seed.lead_forms`): it
satisfies similarity by construction and would dominate every table here.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmark.splits import LEAD_TEST_TASKS, LEAD_VALIDATION_TASKS  # noqa: E402
from reinvent4.tools.analyze_lead_screen import RUN_RE  # noqa: E402
from reinvent4.tools.verify_phase0 import HISTORY_TO_METRIC, constraints_for  # noqa: E402

SIM_FLOOR = 0.6


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--floor", choices=("hit", "seed"), default="hit")
    ap.add_argument("--split", choices=("validation", "test"), default="validation",
                    help="which lead split the given roots belong to. Reporting the "
                         "held-out split is allowed -- nothing here selects anything -- "
                         "but it is named explicitly so a tree cannot be read as the "
                         "wrong split by accident, and the two are never pooled.")
    args = ap.parse_args()

    import pandas as pd

    from benchmark.actives_loader import lead_seed_ds, lead_seed_smiles
    from reinvent4.inception_seed import canonical, lead_forms

    wanted = {(t, i) for t, i in (LEAD_VALIDATION_TASKS if args.split == "validation"
                                  else LEAD_TEST_TASKS)}
    histories: list[str] = []
    for root in args.roots:
        for base in sorted(glob.glob(root)):
            histories.extend(sorted(glob.glob(os.path.join(base, "**", "history.csv"),
                                              recursive=True)))
    histories = sorted(set(histories))
    if not histories:
        print("no history.csv found under the given roots", file=sys.stderr)
        return 2

    axes = ("qed_score", "sa_score", "docking_score", "similarity_score")
    sole = dict.fromkeys(axes, 0)      # failed on this axis and no other
    n_fail = dict.fromkeys(axes, 0)    # failed on this axis, alone or not
    by_n_failed = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    total = 0
    sim_clears = []
    offenders = set()

    for h in histories:
        m = RUN_RE.search(h)
        if m is None:
            continue
        start_idx, target = int(m.group(1)), m.group(2)
        if (target, start_idx) not in wanted:
            offenders.add((target, start_idx))
            continue

        df = pd.read_csv(h)
        if df.empty:
            continue
        renamed = df.rename(columns=HISTORY_TO_METRIC)
        if not all(a in renamed.columns for a in axes):
            continue

        constraints = dict(constraints_for("lead.sim_06", target))
        if args.floor == "seed":
            upper = constraints["docking_score"][1]
            constraints["docking_score"] = [float(lead_seed_ds(target, start_idx)), upper]

        keep = pd.Series(True, index=renamed.index)
        if "smiles" in renamed.columns:
            forms = lead_forms(lead_seed_smiles(target, start_idx))
            canon = renamed["smiles"].astype(str).map(lambda x: canonical(x.strip()))
            keep = ~canon.isin(forms)
        sub = renamed.loc[keep]
        if sub.empty:
            continue

        fails = {}
        for axis in axes:
            lo, hi = constraints[axis]
            v = pd.to_numeric(sub[axis], errors="coerce")
            fails[axis] = ~((v >= float(lo)) & (v <= float(hi)))

        n_failed = sum(fails[a].astype(int) for a in axes)
        total += len(sub)
        for k in by_n_failed:
            by_n_failed[k] += int((n_failed == k).sum())
        for axis in axes:
            n_fail[axis] += int(fails[axis].sum())
            sole[axis] += int((fails[axis] & (n_failed == 1)).sum())

        sim = pd.to_numeric(sub["similarity_score"], errors="coerce")
        for i in sub.index[sim >= SIM_FLOOR]:
            sim_clears.append((
                float(sim[i]), target, start_idx,
                float(pd.to_numeric(sub.at[i, "docking_score"], errors="coerce")),
                float(pd.to_numeric(sub.at[i, "qed_score"], errors="coerce")),
                float(pd.to_numeric(sub.at[i, "sa_score"], errors="coerce")),
                str(sub.at[i, "smiles"])[:48] if "smiles" in sub.columns else "?",
                [a for a in axes if bool(fails[a][i])],
            ))

    if offenders:
        print(f"REFUSING: these runs are not lead {args.split} tasks:", file=sys.stderr)
        for t in sorted(offenders):
            print(f"  {t[0]} mol {t[1]}", file=sys.stderr)
        return 2

    print(f"lead {args.split} split: {total:,} generated molecules "
          f"(the lead itself excluded)")
    print(f"docking floor: {args.floor}")
    print()
    print("how many of H's four constraints each molecule failed")
    for k in sorted(by_n_failed):
        n = by_n_failed[k]
        label = "satisfies H" if k == 0 else f"failed {k}"
        print(f"  {label:>12}: {n:>9,}  ({100.0 * n / total if total else 0:6.3f} %)")
    print()
    print("per constraint: failures in total, and failures where it was the ONLY one")
    print(f"{'constraint':>18} | {'failed':>10} {'% of all':>9} | "
          f"{'sole reason':>12} {'% of all':>9}")
    print("-" * 68)
    for axis in axes:
        print(f"{axis:>18} | {n_fail[axis]:>10,} {100.0 * n_fail[axis] / total:9.3f} | "
              f"{sole[axis]:>12,} {100.0 * sole[axis] / total:9.3f}")
    print()
    print("A molecule in the 'sole reason' column is ONE constraint away from scoring.")
    print()
    print(f"every molecule clearing similarity >= {SIM_FLOOR} ({len(sim_clears)} of "
          f"{total:,})")
    if not sim_clears:
        print("  none.")
    else:
        print(f"{'sim':>6} {'task':>12} {'docking':>8} {'QED':>6} {'SA':>6} | also failed")
        print("-" * 78)
        for s in sorted(sim_clears, reverse=True):
            also = ", ".join(a for a in s[7] if a != "similarity_score") or "nothing"
            print(f"{s[0]:6.3f} {s[1] + ' mol ' + str(s[2]):>12} {s[3]:8.3f} {s[4]:6.3f} "
                  f"{s[5]:6.3f} | {also}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
