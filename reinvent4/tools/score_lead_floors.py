#!/usr/bin/env python3
"""Score the lead VALIDATION grid under two docking floors, side by side.

    python reinvent4/tools/score_lead_floors.py \
        --roots '/mnt/weka/$USER/results/sweeps/lead-reinvent-435534/shard-*' \
                '/mnt/weka/$USER/results/sweeps/lead-reinvent-436257/shard-*' \
        --budget 1000

**The question.** The benchmark scores a lead run against the per-target HIT docking
floor (`parp1` 10.00, `fa7` 8.50, `5ht1b` 8.7845). Job 437378 measured something that
makes that rule worth looking at twice: not one of the six lead seeds clears its own
target's hit floor -- they fall short by between 1.18 and 4.28 -- so the benchmark asks a
lead run to beat a bar its own starting molecule fails, while also staying within
Tanimoto 0.6 of that molecule.

So this tool reports the same runs twice:

- `hit`  -- the benchmark's own rule. **This is the metric. Numbers from here are the
           leaderboard numbers, and nothing else is.**
- `seed` -- the docking floor replaced by the seed's own recorded docking score, which
           asks whether the agent IMPROVED on the molecule it was handed. QED, SA and the
           similarity floor are untouched.

The second is a DIAGNOSTIC, not an alternative leaderboard. It is reported so the null
can be attributed: if the seed floor also yields nothing, the hit floor was never the
binding constraint and the docking bar is not what the lead family is failing on.

Both columns come from `analyze_lead_screen.score_run`, one code path with a `floor`
argument, so the two cannot drift apart. The molecule-level cascade is computed here from
`verify_phase0.constraints_for` with the same substitution, and the validation-split guard
is the one every tool in this family carries.
"""

from __future__ import annotations

import argparse
import glob
import os
import statistics
import sys
from collections import defaultdict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmark.splits import LEAD_BUDGET, LEAD_VALIDATION_TASKS  # noqa: E402
from reinvent4.tools.analyze_lead_screen import (  # noqa: E402
    FLOOR_HIT, FLOOR_SEED, RUN_RE, score_run,
)
from reinvent4.tools.lead_distributions import TASK_NAME, read_run  # noqa: E402
from reinvent4.tools.verify_phase0 import constraints_for  # noqa: E402

CASCADE_ORDER = ("qed_score", "sa_score", "docking_score", "similarity_score")
PRETTY = {"qed_score": "QED", "sa_score": "SA", "docking_score": "docking",
          "similarity_score": "similarity"}


def floors_for(target: str, start_idx: int, floor: str):
    from benchmark.actives_loader import lead_seed_ds

    cons = dict(constraints_for(TASK_NAME, target))
    if floor == FLOOR_SEED:
        cons["docking_score"] = [float(lead_seed_ds(target, start_idx)), cons["docking_score"][1]]
    return cons


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--budget", type=int, default=LEAD_BUDGET)
    args = ap.parse_args()

    import numpy as np
    import pandas as pd

    from benchmark.actives_loader import lead_seed_ds, lead_seed_smiles

    histories: list[str] = []
    for root in args.roots:
        for base in sorted(glob.glob(root)):
            histories.extend(
                sorted(glob.glob(os.path.join(base, "**", "history.csv"), recursive=True))
            )
    histories = sorted(set(histories))
    if not histories:
        print("no history.csv found under the given roots", file=sys.stderr)
        return 2

    validation = {(t, i) for t, i in LEAD_VALIDATION_TASKS}
    offenders: set[tuple] = set()

    # [(floor, exclude_lead)][task] -> per-run records; plus molecule-level counters
    variants = [(FLOOR_HIT, False), (FLOOR_HIT, True), (FLOOR_SEED, False), (FLOOR_SEED, True)]
    runs = {v: defaultdict(list) for v in variants}
    cascade = {f: dict.fromkeys(CASCADE_ORDER, 0) for f in (FLOOR_HIT, FLOOR_SEED)}
    marginal = {f: dict.fromkeys(CASCADE_ORDER, 0) for f in (FLOOR_HIT, FLOOR_SEED)}
    n_mol = 0

    for h in histories:
        m = RUN_RE.search(h)
        if m is None or not os.path.exists(os.path.join(os.path.dirname(h), "config.json")):
            continue
        start_idx, target = int(m.group(1)), m.group(2)
        task = (target, start_idx)
        if task not in validation:
            offenders.add(task)
            continue

        for floor, excl in variants:
            got = score_run(h, target, start_idx, floor=floor, exclude_lead=excl)
            if got is None:
                continue
            score, fb, n_pass, n_rows = got
            runs[(floor, excl)][task].append({"score": score, "fallback": fb,
                                              "passers": n_pass, "rows": n_rows})

        # Molecule-level, with the lead's own rows excluded exactly as the figures do.
        df, _dropped = read_run(h, lead_seed_smiles(target, start_idx))
        if df is None:
            continue
        n_mol += len(df)
        vals = {c: pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
                for c in CASCADE_ORDER}
        for floor in (FLOOR_HIT, FLOOR_SEED):
            cons = floors_for(target, start_idx, floor)
            running = np.ones(len(df), dtype=bool)
            for c in CASCADE_ORDER:
                lo, hi = cons[c]
                ok = (vals[c] >= float(lo)) & (vals[c] <= float(hi))
                marginal[floor][c] += int(ok.sum())
                running &= ok
                cascade[floor][c] += int(running.sum())

    if offenders:
        print("REFUSING: these runs are NOT lead validation tasks -- scoring a", file=sys.stderr)
        print("held-out task is the failure benchmark/splits.py exists to prevent:", file=sys.stderr)
        for t in sorted(offenders):
            print(f"  {t[0]} mol {t[1]}", file=sys.stderr)
        return 2

    tasks = sorted(runs[(FLOOR_HIT, False)])
    if not tasks:
        print("no lead validation runs under the given roots", file=sys.stderr)
        return 2

    total_runs = sum(len(runs[(FLOOR_HIT, False)][t]) for t in tasks)
    print(f"lead VALIDATION grid   budget {args.budget}   {len(tasks)} tasks   "
          f"{total_runs} runs   {n_mol:,} molecules (lead excluded)")
    print()
    print("THE DOCKING FLOOR, PER TASK")
    print(f"{'task':>10} | {'hit floor':>10} {'seed DS':>9} {'shortfall':>10}")
    print("-" * 46)
    for target, idx in tasks:
        hit_floor = constraints_for(TASK_NAME, target)["docking_score"][0]
        seed = float(lead_seed_ds(target, idx))
        print(f"{target + '-' + str(idx):>10} | {hit_floor:10.4f} {seed:9.2f} "
              f"{hit_floor - seed:+10.2f}")

    captions = {
        (FLOOR_HIT, False): "THE BENCHMARK METRIC -- every recorded lead number is this row",
        (FLOOR_HIT, True): "benchmark floor, lead molecule excluded from its own passers",
        (FLOOR_SEED, False): "DIAGNOSTIC -- seed floor, lead NOT excluded",
        (FLOOR_SEED, True): "DIAGNOSTIC -- seed floor, lead excluded (the honest version)",
    }
    summary = {}
    # ---- where the lead could ever count as its own passer -------------------------
    # Seed properties only (actives.csv + RDKit). No run data is read, so this covers the
    # held-out split without looking at any held-out result.
    from benchmark.computers import QED, SA
    from benchmark.splits import LEAD_TEST_TASKS
    from rdkit import Chem

    print()
    print("CAN THE LEAD COUNT AS ITS OWN H-PASSER? (seed properties, actives.csv only)")
    print(f"{'task':>10} {'split':>11} | {'DS':>7} {'floor':>8} {'QED':>6} {'SA':>6} | "
          f"{'seed passes H':>14}")
    print("-" * 74)
    danger = []
    for grp, label in ((LEAD_VALIDATION_TASKS, "validation"), (LEAD_TEST_TASKS, "TEST")):
        for target, idx in grp:
            cons = constraints_for(TASK_NAME, target)
            ds = float(lead_seed_ds(target, idx))
            mol = Chem.MolFromSmiles(lead_seed_smiles(target, idx))
            qed = float(QED([mol], verb=False)[0])
            sa = float(SA([mol], verb=False)[0])
            ok_d = cons["docking_score"][0] <= ds <= cons["docking_score"][1]
            ok_q = cons["qed_score"][0] <= qed <= cons["qed_score"][1]
            ok_s = cons["sa_score"][0] <= sa <= cons["sa_score"][1]
            # similarity to itself is 1.0, always inside the window
            passes = ok_d and ok_q and ok_s
            if passes:
                danger.append(f"{target}-{idx} ({label})")
            print(f"{target + '-' + str(idx):>10} {label:>11} | {ds:7.2f} "
                  f"{cons['docking_score'][0]:8.4f} {qed:6.3f} {sa:6.2f} | "
                  f"{('YES -- TRAP' if passes else 'no'):>14}")
    print()
    if danger:
        print("  The seed satisfies H on: " + ", ".join(danger))
        print("  On those tasks a seeded run would report its own seed as its best")
        print("  generated molecule unless the lead is excluded.")
    else:
        print("  No lead seed satisfies H anywhere, so the lead can never be an H-passer")
        print("  under the benchmark floor. That is why exclude_lead changes nothing today.")

    for floor, excl in variants:
        caption = captions[(floor, excl)]
        print()
        print(f"=== docking floor = {floor}   exclude_lead = {excl}   ({caption}) ===")
        print(f"{'task':>10} | {'runs':>4} {'fallback':>8} {'pass/run':>9} | "
              f"{'score':>8} {'sd':>7}")
        print("-" * 56)
        all_scores, all_fb, all_pass = [], 0, []
        for t in tasks:
            recs = runs[(floor, excl)][t]
            sc = [r["score"] for r in recs]
            fb = sum(r["fallback"] for r in recs)
            ps = [r["passers"] for r in recs]
            all_scores.extend(sc)
            all_fb += fb
            all_pass.extend(ps)
            sd = statistics.stdev(sc) if len(sc) > 1 else float("nan")
            print(f"{t[0] + '-' + str(t[1]):>10} | {len(recs):>4} {fb:>8} "
                  f"{statistics.mean(ps):9.2f} | {statistics.mean(sc):8.3f} {sd:7.3f}")
        sd = statistics.stdev(all_scores) if len(all_scores) > 1 else float("nan")
        print("-" * 56)
        print(f"{'ALL':>10} | {len(all_scores):>4} {all_fb:>8} "
              f"{statistics.mean(all_pass):9.2f} | {statistics.mean(all_scores):8.3f} "
              f"{sd:7.3f}")
        print(f"  non-fallback runs: {len(all_scores) - all_fb} of {len(all_scores)}")
        summary[(floor, excl)] = {"mean": statistics.mean(all_scores), "fallback": all_fb,
                                  "runs": len(all_scores),
                                  "passers": statistics.mean(all_pass)}
        if excl:
            print("  cascade (conditional, lead excluded):  ", end="")
            print("  ".join(f"{PRETTY[c]} {cascade[floor][c]:,}" for c in CASCADE_ORDER))
            print("  marginal:                              ", end="")
            print("  ".join(f"{PRETTY[c]} {marginal[floor][c]:,}" for c in CASCADE_ORDER))

    print()
    print("DOES EXCLUDING THE LEAD CHANGE ANY RECORDED NUMBER?")
    print(f"{'floor':>6} | {'score (lead in)':>16} {'score (lead out)':>17} "
          f"{'fallback in/out':>17} {'identical?':>11}")
    print("-" * 78)
    for floor in (FLOOR_HIT, FLOOR_SEED):
        a, b = summary[(floor, False)], summary[(floor, True)]
        same = (abs(a["mean"] - b["mean"]) < 1e-9) and (a["fallback"] == b["fallback"])
        print(f"{floor:>6} | {a['mean']:16.6f} {b['mean']:17.6f} "
              f"{str(a['fallback']) + '/' + str(b['fallback']):>17} "
              f"{'YES' if same else 'NO -- CHANGED':>11}")

    hit_dock = cascade[FLOOR_HIT]["docking_score"]
    seed_dock = cascade[FLOOR_SEED]["docking_score"]
    print()
    print("WHAT CHANGING THE FLOOR BOUGHT")
    print("  molecules that are drug-like, synthesisable AND over the docking floor:")
    ratio = f"   ({seed_dock / hit_dock:.2f}x)" if hit_dock else ""
    print(f"    hit floor  {hit_dock:,}   seed floor  {seed_dock:,}{ratio}")
    print(f"  molecules satisfying ALL of H (lead excluded): "
          f"hit {cascade[FLOOR_HIT]['similarity_score']:,}   "
          f"seed {cascade[FLOOR_SEED]['similarity_score']:,}")
    if cascade[FLOOR_SEED]["similarity_score"] == 0:
        print()
        print("  The seed floor changes nothing at the end of the cascade. The docking bar")
        print("  was never the binding constraint -- similarity is, under either floor.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
