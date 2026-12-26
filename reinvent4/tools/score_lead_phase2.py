#!/usr/bin/env python3
"""Score a lead Phase 2 (test / leaderboard) run.

    python reinvent4/tools/score_lead_phase2.py \
        --root /mnt/weka/$USER/results/phase2/lead_reinvent-436089 --budget 1000

`score_phase2.py` handles hit and spec only. Lead needs its own entry point because its
score is not a hit rate or a top-k margin: it is the top-1 docking score among molecules
satisfying H *including a similarity floor*, with the seed molecule's own docking score
as the fallback when nothing qualifies. That rule lives in
`analyze_lead_screen.score_run` and is imported here rather than restated, so the
leaderboard number is computed by the same code that scores the validation sweep.

THE GUARD IS THE MIRROR IMAGE OF THE SWEEP'S. `select_lead_config.py` refuses any run
that is not a lead VALIDATION task; this refuses any run that is not a lead TEST task.
The lead split is by **(target, start molecule) pair** -- `parp1` is a validation target
at molecules 0 and 1 and a held-out one at molecule 2 -- so a target-level check would
pass a leaked run straight through.

FALLBACK IS REPORTED, NEVER HIDDEN. A lead row made entirely of fallbacks is a row of
seed molecules: it says the generator never cleared the constraint, not that it scored
well. The per-task table prints the fallback count beside every number, and the summary
refuses to present a mean as a generator result when every run fell back.

INCEPTION DISPOSITION IS REPORTED TOO. A run whose lead could not be spelled by the
prior's vocabulary ran without inception (see reinvent4/inception_seed.py). That is not
the same experiment as a seeded run, so it is shown rather than averaged in silently.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmark.splits import LEAD_TEST_TASKS  # noqa: E402
from reinvent4.tools.analyze_lead_screen import RUN_RE, score_run  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--root", required=True, help="the per-job Phase 2 root")
    ap.add_argument("--budget", type=int, required=True)
    args = ap.parse_args()

    histories = sorted(
        glob.glob(os.path.join(args.root, "**", "history.csv"), recursive=True)
    )
    if not histories:
        print(f"no history.csv under {args.root}", file=sys.stderr)
        return 2

    test_tasks = {(t, i) for t, i in LEAD_TEST_TASKS}
    by_task: dict[tuple, dict] = {}
    offenders: set[tuple] = set()

    for h in histories:
        m = RUN_RE.search(h)
        if m is None:
            continue
        start_idx, target = int(m.group(1)), m.group(2)
        task = (target, start_idx)
        if task not in test_tasks:
            offenders.add(task)
            continue
        got = score_run(h, target, start_idx)
        if got is None:
            continue
        score, fb, n_pass, n_rows = got
        rec = by_task.setdefault(
            task, {"scores": [], "short": 0, "fallback": 0, "passers": [], "disp": set()}
        )
        if n_rows >= args.budget:
            rec["scores"].append(score)
        else:
            rec["short"] += 1
        rec["fallback"] += int(fb)
        rec["passers"].append(n_pass)
        d = os.path.join(os.path.dirname(h), "inception_seed.json")
        if os.path.exists(d):
            with open(d, encoding="utf-8") as fh:
                rec["disp"].add(json.load(fh).get("disposition", "?"))

    if offenders:
        print("REFUSING: these runs are NOT lead TEST tasks. Reporting a validation task",
              file=sys.stderr)
        print("as a leaderboard number is the leak benchmark/splits.py exists to prevent:",
              file=sys.stderr)
        for t in sorted(offenders):
            print(f"  {t[0]} mol {t[1]}", file=sys.stderr)
        return 2

    missing = sorted(test_tasks - set(by_task))
    print(f"lead PHASE 2 (test)   budget {args.budget}   root {args.root}")
    print("metric: top-1 docking among H-passers, seed-score fallback")
    print()
    print(f"{'target':>8} {'mol':>4} | {'runs':>4} {'short':>5} {'fallback':>8} |"
          f" {'score':>8} {'sd':>7} | {'H-pass/run':>10} | inception")
    print("-" * 94)
    for task in sorted(by_task):
        r = by_task[task]
        v = r["scores"]
        mean = statistics.mean(v) if v else float("nan")
        sd = f"{statistics.stdev(v):7.3f}" if len(v) > 1 else "     --"
        pas = statistics.mean(r["passers"]) if r["passers"] else float("nan")
        print(f"{task[0]:>8} {task[1]:>4} | {len(v):>4} {r['short']:>5} {r['fallback']:>8} |"
              f" {mean:8.3f} {sd} | {pas:10.2f} | {','.join(sorted(r['disp'])) or '-'}")

    print()
    if missing:
        print("INCOMPLETE -- these held-out tasks produced no run:")
        for t in missing:
            print(f"  {t[0]} mol {t[1]}")
        print()
        return 1

    all_scores = [s for r in by_task.values() for s in r["scores"]]
    total_runs = sum(len(r["scores"]) + r["short"] for r in by_task.values())
    total_fb = sum(r["fallback"] for r in by_task.values())
    per_task = [statistics.mean(r["scores"]) for r in by_task.values() if r["scores"]]

    print(f"runs {total_runs}   fallback {total_fb}/{total_runs}")
    print(f"LEADERBOARD lead score = mean over the {len(per_task)} held-out tasks "
          f"= {statistics.mean(per_task):.3f}")
    if len(per_task) > 1:
        print(f"  sd across tasks {statistics.stdev(per_task):.3f}   "
              f"pooled over runs {statistics.mean(all_scores):.3f}")
    print()
    if total_fb == total_runs:
        print("*** EVERY RUN FELL BACK TO ITS SEED MOLECULE. ***")
        print("This number is the mean docking score of the nine held-out LEAD molecules.")
        print("It measures that the generator never cleared the similarity floor on any")
        print("held-out task. It is NOT a measurement of lead optimisation, and it must")
        print("not be reported as one or compared with a method that did clear the floor.")
    seeded = {t: r for t, r in by_task.items() if "omitted" in r["disp"]}
    if seeded:
        print()
        print("Ran WITHOUT inception seeding (the prior cannot spell these leads, and")
        print("neutralising them would cost real Tanimoto -- see reinvent4/inception_seed.py):")
        for t in sorted(seeded):
            print(f"  {t[0]} mol {t[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
