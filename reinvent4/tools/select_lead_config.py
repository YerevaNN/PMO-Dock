#!/usr/bin/env python3
"""Pick one lead configuration by its MEAN over the lead validation tasks.

    python reinvent4/tools/select_lead_config.py \
        --roots '/mnt/weka/$USER/results/sweeps/lead-reinvent-435534/shard-*' --budget 1000

`analyze_lead_screen.py` groups runs by the warm-up MECHANISM axes (warm-up, dock gate,
bucket size), which is what the 2026-12-07 screen swept. The validation grid sweeps
`sigma` and `batch_size` instead, so every one of its twelve combinations collapses into
a single row under that grouping. This tool is the grid's aggregation step.

It reuses `analyze_lead_screen.score_run` rather than reimplementing it, so the lead
score here is the same number that tool prints, fallback rule and all: top-1 docking
among molecules satisfying H, falling back to the seed's own docking score when nothing
passes or the best passer is worse than the seed.

WHY THERE IS A SECOND, NON-SCORE TABLE. On lead the headline metric saturates: if no
generated molecule ever clears the similarity floor, every run reports the seed's score
and every arm ties at exactly the same number. A tie is not a null result -- it is an
unmeasurable one, and an argmax over twelve identical means is pure index noise. So this
tool also reports what the runs did on the constraint that is actually binding:
similarity to the lead. That table can discriminate between arms when the score table
cannot, and it is the only way to tell "nothing worked" from "nothing worked, but the
low-batch arms got measurably closer".

The lead molecule itself is EXCLUDED from the similarity table. It is scored at
`oracle_calls == 1` with similarity 1.0 by construction; counting it would report every
arm as having produced a perfect match.

Three guards, each of which has cost something in this project before:

1. **Every (target, start molecule) pair must be a lead VALIDATION task**
   (`benchmark/splits.py`). The lead split is BY PAIR, so a target-level check is not
   enough -- `parp1` is both a validation and a test target at different start molecules.
2. **A combination must appear on every task**, or its mean is over a different set than
   its neighbour's and the comparison is void.
3. **The arm is read from each run's `config.json`**, never from the `exp-N` directory
   name, which is numbered within a shard and would silently align different
   configurations across shards.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmark.splits import LEAD_VALIDATION_TASKS  # noqa: E402
from reinvent4.inception_seed import canonical, lead_forms  # noqa: E402,F401
from reinvent4.tools.analyze_lead_screen import RUN_RE, score_run  # noqa: E402

SIM_COL = "raw_similarity"
DRIFT_N = 50


def arm_of(cfg: dict) -> tuple:
    """(sigma, batch_size, bucket_size) as the run was actually configured.

    `bucket_size` joined the arm on 2026-12-10, when the second half of the grid
    (lead/rnn_hparams_bucket.yaml, job 436257) was run. Without it the two halves pool
    into the same twelve arms and the axis being measured disappears into the average --
    which is the same class of mistake as grouping this grid by the mechanism screen's
    axes. It is read from the config, so a tree that swept only one level simply reports
    that level.
    """
    sigma = (cfg.get("learning_strategy") or {}).get("sigma")
    batch = (cfg.get("parameters") or {}).get("batch_size")
    bucket = (cfg.get("diversity_filter") or {}).get("bucket_size")
    return (sigma, batch, bucket)


# Both re-exported from reinvent4.inception_seed, which owns the rule. They keep their
# names here because this module's tests and callers import them from this path.
_canon = canonical


def similarity_of(path: str, lead: str | None):
    """(best, mean, n_at_06, n_at_04, first50_mean, last50_mean, n) excluding the lead.

    EXCLUDING THE LEAD IS NOT COSMETIC. An inception-seeded run holds the lead in its
    replay memory and resamples it, so the lead is scored repeatedly at similarity 1.0.
    Counted, it makes every seeded run look as though it produced a perfect match --
    and it does so for exactly the runs that HAVE inception, which would read as a
    treatment effect of inception seeding rather than the artefact it is.
    """
    import pandas as pd

    df = pd.read_csv(path)
    if df.empty or SIM_COL not in df.columns:
        return None
    sim = pd.to_numeric(df[SIM_COL], errors="coerce")
    keep = sim.notna()
    if lead is not None and "smiles" in df.columns:
        forms = lead_forms(lead)
        canon = df["smiles"].astype(str).map(lambda x: _canon(x.strip()))
        keep &= ~canon.isin(forms)
    sim = sim[keep]
    if sim.empty:
        return None
    head = sim.iloc[:DRIFT_N]
    tail = sim.iloc[-DRIFT_N:]
    return (
        float(sim.max()),
        float(sim.mean()),
        int((sim >= 0.6).sum()),
        int((sim >= 0.4).sum()),
        float(head.mean()),
        float(tail.mean()),
        int(sim.size),
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--floor", choices=("hit", "seed"), default="hit",
                    help="docking floor: 'hit' is the benchmark's per-target threshold; "
                         "'seed' is the seed molecule's own docking score, i.e. score the "
                         "best molecule that satisfies QED, SA and similarity and beats "
                         "the seed. 'seed' IS the lead metric as of 2026-12-21.")
    ap.add_argument("--exclude-lead", action="store_true",
                    help="drop the lead molecule's own rows before H is applied")
    ap.add_argument("--strict", action="store_true",
                    help="fall back unless the best passer is strictly HIGHER than the "
                         "seed; a tie falls back. Changes no score, only the fallback count.")
    args = ap.parse_args()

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
    by_arm: dict[tuple, dict] = {}
    by_task: dict[tuple, dict] = {}
    seen_tasks: set[tuple] = set()
    offenders: set[tuple] = set()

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
        seen_tasks.add(task)

        with open(cfg_path, encoding="utf-8") as fh:
            cfg = json.load(fh)
        arm = arm_of(cfg)

        got = score_run(h, target, start_idx, floor=args.floor,
                        exclude_lead=args.exclude_lead, strict=args.strict)
        if got is None:
            continue
        score, fb, n_pass, n_rows = got

        trec = by_task.setdefault(task, {"seed_ds": lead_seed_ds(target, start_idx),
                                         "scores": [], "fallback": 0, "passers": 0})
        trec["scores"].append(score)
        trec["fallback"] += int(fb)
        trec["passers"] += n_pass

        rec = by_arm.setdefault(
            arm,
            {"full": [], "short": 0, "fallback": 0, "passers": [], "sim": [], "tasks": set(),
             "omitted": 0},
        )
        if n_rows >= args.budget:
            rec["full"].append(score)
        else:
            rec["short"] += 1
        rec["fallback"] += int(fb)
        rec["passers"].append(n_pass)
        rec["tasks"].add(task)

        # Was this run inception-seeded at all? Recorded by the runner.
        disp = os.path.join(os.path.dirname(h), "inception_seed.json")
        if os.path.exists(disp):
            with open(disp, encoding="utf-8") as fh:
                if json.load(fh).get("disposition") == "omitted":
                    rec["omitted"] += 1

        s = similarity_of(h, lead_seed_smiles(target, start_idx))
        if s is not None:
            rec["sim"].append(s)

    if offenders:
        print("REFUSING: these runs are NOT lead validation tasks -- selecting on a", file=sys.stderr)
        print("held-out task is the failure benchmark/splits.py exists to prevent:", file=sys.stderr)
        for t in sorted(offenders):
            print(f"  {t[0]} mol {t[1]}", file=sys.stderr)
        return 2

    missing_task_arms = {a: sorted(seen_tasks - r["tasks"]) for a, r in by_arm.items()}
    partial = {a: miss for a, miss in missing_task_arms.items() if miss}

    floor_desc = ("the benchmark's per-target hit threshold"
                  if args.floor == "hit" else "the seed molecule's own docking score")
    beat = "strictly higher than" if args.strict else "at least"
    print(f"lead validation grid   budget {args.budget}   {len(seen_tasks)} validation tasks")
    print(f"metric: highest docking score among molecules satisfying QED [0.6, 1.0], "
          f"SA [1.0, 4.0],")
    print(f"        similarity >= 0.6 and docking >= {floor_desc};")
    print(f"        reported only if it is {beat} the seed's docking score, else the "
          f"seed's score.")
    print(f"rule:   --floor {args.floor}"
          f"{'  --exclude-lead' if args.exclude_lead else ''}"
          f"{'  --strict' if args.strict else ''}")
    if args.floor == "seed":
        print("        NOTE: --floor seed IS the lead metric as of 2026-12-21; it may be "
              "reported as one.")
    print()
    print(f"{'sigma':>6} {'batch':>6} {'bucket':>7} | {'runs':>4} {'short':>5} {'fallback':>8} "
          f"{'no-incep':>8} | {'lead score':>11} {'sd':>7} | {'H-pass/run':>11}")
    print("-" * 100)
    for arm in sorted(by_arm):
        r = by_arm[arm]
        vals = r["full"]
        mean = statistics.mean(vals) if vals else float("nan")
        sd = statistics.stdev(vals) if len(vals) > 1 else float("nan")
        sd_s = "     --" if len(vals) < 2 else f"{sd:7.3f}"
        pas = statistics.mean(r["passers"]) if r["passers"] else float("nan")
        print(f"{arm[0]:>6} {arm[1]:>6} {arm[2]:>7} | {len(vals):>4} {r['short']:>5} "
              f"{r['fallback']:>8} {r['omitted']:>8} | {mean:11.3f} {sd_s} | {pas:11.2f}")

    print()
    print("per validation task, pooled over all combinations and seeds")
    print("(`seed DS` is what a fallback run reports, from actives.csv -- not from the run)")
    print(f"{'task':>12} | {'seed DS':>8} | {'runs':>5} {'fallback':>8} {'H-passers':>10} | "
          f"{'mean score':>11} {'best score':>11}")
    print("-" * 78)
    for task in sorted(by_task, key=lambda t: (t[0], t[1])):
        r = by_task[task]
        vals = r["scores"]
        label = f"{task[0]} mol {task[1]}"
        print(f"{label:>12} | {r['seed_ds']:8.3f} | {len(vals):>5} {r['fallback']:>8} "
              f"{r['passers']:>10} | {statistics.mean(vals):11.3f} {max(vals):11.3f}")
    all_scores = [s for r in by_task.values() for s in r["scores"]]
    print(f"{'ALL':>12} | {'':>8} | {len(all_scores):>5} "
          f"{sum(r['fallback'] for r in by_task.values()):>8} "
          f"{sum(r['passers'] for r in by_task.values()):>10} | "
          f"{statistics.mean(all_scores):11.3f} {max(all_scores):11.3f}")

    print()
    print("similarity to the lead (the binding constraint), lead molecule EXCLUDED")
    print(f"{'sigma':>6} {'batch':>6} {'bucket':>7} | {'best':>6} {'mean':>6} | {'n>=0.6':>7} "
          f"{'n>=0.4':>7} | {'first50':>8} {'last50':>8} {'drift':>7} | {'mols':>7}")
    print("-" * 100)
    for arm in sorted(by_arm):
        s = by_arm[arm]["sim"]
        if not s:
            continue
        best = max(x[0] for x in s)
        mean = statistics.mean(x[1] for x in s)
        n06 = sum(x[2] for x in s)
        n04 = sum(x[3] for x in s)
        first = statistics.mean(x[4] for x in s)
        last = statistics.mean(x[5] for x in s)
        n = sum(x[6] for x in s)
        print(f"{arm[0]:>6} {arm[1]:>6} {arm[2]:>7} | {best:6.3f} {mean:6.3f} | {n06:>7} "
              f"{n04:>7} | {first:8.3f} {last:8.3f} {last - first:+7.3f} | {n:>7}")

    print()
    if partial:
        print("EXCLUDED from selection -- these combinations did not run on every task,")
        print("so their mean is over a different set than their neighbours':")
        for a, miss in sorted(partial.items()):
            print(f"  sigma={a[0]} batch_size={a[1]} bucket_size={a[2]}: "
                  f"missing {', '.join(f'{t[0]} mol {t[1]}' for t in miss)}")
        print()

    eligible = {a: r for a, r in by_arm.items() if not partial.get(a) and r["full"]}
    if not eligible:
        print("NO SELECTION: no combination ran completely on every validation task.")
        return 1

    total_runs = sum(len(r["full"]) + r["short"] for r in eligible.values())
    total_fb = sum(r["fallback"] for r in eligible.values())
    total_06 = sum(x[2] for r in eligible.values() for x in r["sim"])

    means = {a: statistics.mean(r["full"]) for a, r in eligible.items()}
    best_arm = max(means, key=means.get)
    spread = max(means.values()) - min(means.values())

    if total_fb == total_runs:
        print(f"NO SELECTION IS POSSIBLE ON THE HEADLINE METRIC.")
        print(f"All {total_runs} runs fell back to the seed's own docking score, and "
              f"{total_06} molecules")
        print(f"out of {sum(x[6] for r in eligible.values() for x in r['sim'])} cleared the "
              f"similarity floor. Every arm therefore reports the")
        print("same number by construction, and its argmax is the index of a tie, not a winner.")
        print("Report this as a measured null and select on nothing. The similarity table above")
        print("is the result; read it for whether any arm moved the constraint at all.")
        return 0

    print(f"argmax: sigma={best_arm[0]}  batch_size={best_arm[1]}  "
          f"bucket_size={best_arm[2]}   mean {means[best_arm]:.3f}")
    print(f"spread across combinations: {spread:.3f}")
    pooled = [statistics.stdev(r["full"]) for r in eligible.values() if len(r["full"]) > 1]
    if pooled:
        noise = statistics.mean(pooled)
        print(f"mean within-combination sd: {noise:.3f}")
        if spread < noise:
            print("NO SELECTION RECOMMENDED: the spread between combinations is inside the")
            print("run-to-run noise. A maximum over noisy means is not a finding.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
