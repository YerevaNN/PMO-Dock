#!/usr/bin/env python3
"""Score a lead validation grid, one row per hyperparameter combination.

    python reinvent4/tools/score_lead_qedsa.py \
        --roots '/mnt/weka/$USER/results/sweeps/lead-reinvent-436089/shard-*' --budget 1000

THE METRIC. Among the molecules of a run that satisfy the lead constraints, report the
top-1 docking score; if that does not beat the seed molecule's own docking score, report
the seed's score instead. Then, per hyperparameter combination, the mean +- sd of that
score over all task x seed runs.

The filter is QED, SA and similarity >= 0.60. The per-target hit DOCKING floor is NOT
part of it: 13 of the 15 lead tasks have a seed below their own target's floor
(`5ht1b` [0] by 4.3 kcal/mol), so including it asked every run to beat a bar its own
starting molecule failed, and about half of all runs came back as fallbacks for that
reason. `--no-similarity` drops the similarity term as well.

NOT COMPARABLE with the rows in `benchmark/paper_figure_rows.json`, which were produced
with the floor in. `analyze_lead_screen.score_run(floor="hit")` still computes that rule
and should be used wherever the paper is being compared against.

Equivalent to `analyze_lead_screen.score_run(floor="seed")`: both equal
`max(seed_ds, best passer)`. The two implementations were compared on all 81 lead
Phase 2 runs with zero disagreement.

Thresholds are not chosen here. They come from `benchmark.tasks.lead_constraints`, the
same source `analyze_lead_screen.py` uses; this file selects keys from that dict rather
than restating any number. The seed's docking score comes from
`benchmark.actives_loader.lead_seed_ds`.

`earned` IS THE COLUMN THAT MEASURES THE MODEL. A lead run holds its own seed in
inception's replay memory and resamples it, so the seed is normally in the passer set at
its own docking score. The oracle is not deterministic, so a re-dock can land above the
stored reference and trip `best > seed_ds` with no new molecule involved -- on the
REINVENT RNN, 42 of 42 recorded improvements were exactly that, and none was a molecule
the RNN generated. So `runs = earned + seed-win + no-improve`, where `earned` counts
only runs whose reported score came from a molecule the generator PRODUCED.

TWO MEANS, over the same runs. `mean+-sd` is the raw average. `centred` subtracts each
task's own mean across the grid first: the tasks dock on different scales and account
for most of the raw variance (task block F=118.98), so the raw sd is mostly task spread.
Every arm runs the same tasks and seeds, so the raw mean still ranks arms fairly.

THE SEED DOES NOT ALWAYS QUALIFY. The fallback reports the seed's own score, which reads
as a floor -- but 10 of the 15 lead tasks have a seed that fails the filter itself (9 on
QED, 1 on SA). On those tasks a run that "scored its seed" did not score a valid answer.
`--by-task` prints the caveat per task rather than leaving it to a caption.

SCORING A PHASE 2 ROOT. `--by-task` breaks the score down per (target, start molecule),
the only readable view when a root holds a single configuration. `--require-test-split`
refuses any run outside `LEAD_TEST_TASKS`, the same guard `score_lead_phase2.py`
applies, so this file cannot quietly average a validation task into a test row.

Runs that did not spend their budget are reported and counted in `short`; their score is
computed over fewer oracle calls than the benchmark specifies.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import statistics
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

RUN_RE = re.compile(r"start_mol_idx-(\d+)/([^/]+)/seed-(\d+)")

AXES = ("sigma", "batch_size", "distance_threshold", "temperature", "bucket_size")

# The filter. `similarity_score` is in by default: the original
# specification named QED and SA only, and scoring that way showed the
# reported molecule averaging 0.551 similarity to its seed -- below the 0.6 the lead
# task requires -- so the winners were not valid lead-optimization products. The docking
# floor stays OUT, which is what stops the 53 % fallback of the benchmark rule.
# `--no-similarity` reproduces that rule.
KEEP_BASE = ("qed_score", "sa_score")
KEEP_SIM = ("qed_score", "sa_score", "similarity_score")


def grid_key(cfg: dict) -> tuple:
    """Every axis the grid varies, read from the run's own config."""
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


def score_run_qedsa(path: str, target: str, start_idx: int, exclude_lead: bool = False,
                    with_similarity: bool = True):
    """(score, improved, n_passers, n_rows, sim_of_top1, winner_is_seed) for a history.

    `winner_is_seed` is True when the molecule that earned the reported score is the
    seed itself, resampled out of replay memory and re-docked above its stored
    reference; None when the run fell back. See the module docstring: without it,
    `not improved` reads as the complement of "the model found something" and it is not.
    """
    import pandas as pd

    from benchmark.actives_loader import lead_seed_ds, lead_seed_smiles
    from reinvent4.inception_seed import canonical, lead_forms
    from reinvent4.tools.verify_phase0 import HISTORY_TO_METRIC, constraints_for

    df = pd.read_csv(path)
    n_rows = len(df)
    if df.empty:
        return None
    renamed = df.rename(columns=HISTORY_TO_METRIC)

    full = constraints_for("lead.sim_06", target)
    keep = KEEP_SIM if with_similarity else KEEP_BASE
    constraints = {k: full[k] for k in keep}  # by selection, never by restating a threshold
    missing = [c for c in constraints if c not in renamed.columns]
    if missing:
        raise KeyError(f"{path}: history lacks {missing}; cannot apply the QED/SA filter")

    ok = None
    for col, (lo, hi) in constraints.items():
        v = pd.to_numeric(renamed[col], errors="coerce")
        hit = (v >= float(lo)) & (v <= float(hi))
        ok = hit if ok is None else (ok & hit)

    forms = lead_forms(lead_seed_smiles(target, start_idx))
    if exclude_lead and "smiles" in renamed.columns:
        is_lead = renamed["smiles"].astype(str).map(lambda x: canonical(x.strip())).isin(forms)
        ok = ok & ~is_lead

    ds = pd.to_numeric(renamed["docking_score"], errors="coerce")
    passers = ds.loc[ok].dropna()
    seed_ds = float(lead_seed_ds(target, start_idx))

    if passers.empty:
        return seed_ds, False, 0, n_rows, float("nan"), None

    win = passers.idxmax()
    best = float(passers.loc[win])
    sim = float("nan")
    if "similarity_score" in renamed.columns:
        sim = float(pd.to_numeric(renamed.loc[win, "similarity_score"], errors="coerce"))

    if best > seed_ds:
        winner = str(renamed.loc[win, "smiles"]).strip() if "smiles" in renamed.columns else ""
        return best, True, int(passers.size), n_rows, sim, canonical(winner) in forms
    return seed_ds, False, int(passers.size), n_rows, sim, None


def sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--exclude-lead", action="store_true",
                    help="drop the seed molecule's own resampled rows before the filter")
    ap.add_argument("--no-similarity", dest="with_similarity", action="store_false",
                    help="filter on QED and SA only, dropping similarity >= 0.6 "
                         "(reproduces the QED+SA-only rule)")
    ap.add_argument("--by-task", action="store_true",
                    help="also break the score down per (target, start molecule); the "
                         "only readable view when the roots hold one configuration")
    ap.add_argument("--allow-partial-axes", action="store_true",
                    help="keep runs whose config does not carry every axis of "
                         "the grid. Axes a generator does not have are absent from "
                         "its configs; "
                         "without this flag every RNN run is dropped as unreadable. "
                         "Unsafe on a grid, where two arms would collapse into one key")
    ap.add_argument("--require-test-split", action="store_true",
                    help="refuse any run that is not a lead TEST task -- the same guard "
                         "score_lead_phase2.py applies, for scoring a Phase 2 root here")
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

    test_tasks = None
    if args.require_test_split:
        from benchmark.splits import LEAD_TEST_TASKS
        test_tasks = {(i, t) for t, i in LEAD_TEST_TASKS}  # this file keys (idx, target)

    runs: list[dict] = []
    unreadable: list[str] = []
    offenders: set = set()

    for path in histories:
        m = RUN_RE.search(path)
        if not m:
            unreadable.append(f"{path}: path does not name (start_mol, target, seed)")
            continue
        start_idx, target, seed = int(m.group(1)), m.group(2), int(m.group(3))
        if test_tasks is not None and (start_idx, target) not in test_tasks:
            offenders.add((start_idx, target))
            continue
        cfg_path = os.path.join(os.path.dirname(path), "config.json")
        if not os.path.exists(cfg_path):
            unreadable.append(f"{path}: no config.json beside it; axes unknown")
            continue
        with open(cfg_path, encoding="utf-8") as fh:
            key = grid_key(json.load(fh))
        if any(v is None for v in key) and not args.allow_partial_axes:
            unreadable.append(f"{cfg_path}: config does not carry all of {AXES}; "
                              "pass --allow-partial-axes if the axis does not apply")
            continue
        try:
            got = score_run_qedsa(path, target, start_idx, exclude_lead=args.exclude_lead,
                                  with_similarity=args.with_similarity)
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            unreadable.append(f"{path}: {type(exc).__name__}: {exc}")
            continue
        if got is None:
            unreadable.append(f"{path}: empty history")
            continue
        score, improved, n_pass, n_rows, sim, winner_is_seed = got
        runs.append({"key": key, "task": (start_idx, target), "seed": seed, "score": score,
                     "improved": improved, "passers": n_pass, "rows": n_rows, "sim": sim,
                     # earned: a molecule the GENERATOR produced beat the seed.
                     # seed_win: the seed itself re-docked above its stored reference.
                     "earned": bool(improved and winner_is_seed is False),
                     "seed_win": bool(improved and winner_is_seed)})

    if offenders:
        print("REFUSING: these runs are NOT lead TEST tasks. Reporting a validation task",
              file=sys.stderr)
        print("as a held-out number is the leak benchmark/splits.py exists to prevent:",
              file=sys.stderr)
        for idx, tgt in sorted(offenders):
            print(f"  {tgt} mol {idx}", file=sys.stderr)
        return 2

    # Task means over the WHOLE grid, for the centred column.
    task_mean: dict[tuple, float] = {}
    for t in {r["task"] for r in runs}:
        xs = [r["score"] for r in runs if r["task"] == t]
        task_mean[t] = statistics.mean(xs)

    by_key: dict[tuple, list] = {}
    for r in runs:
        by_key.setdefault(r["key"], []).append(r)

    partial = sorted({AXES[i] for r in runs for i in range(len(AXES))
                      if r["key"][i] is None})
    if partial:
        print(f"NOTE: {', '.join(partial)} absent from these configs and shown as None. "
              "Arms are\n      NOT distinguished on those axes here.")
        print()

    simtxt = " and similarity >= 0.60" if args.with_similarity else ""
    print(f"{len(runs)} runs under {len(by_key)} configurations; budget {args.budget}; "
          f"exclude_lead={args.exclude_lead}; similarity_in_filter={args.with_similarity}")
    print()
    print(f"METRIC: top-1 docking score among molecules satisfying QED [0.60, 1.00],")
    print(f"        SA [1.00, 4.00]{simtxt}; if that does not beat the seed")
    print("        molecule's own docking score, the seed's score is reported instead.")
    print("THIS IS the lead metric: the per-target hit docking floor was")
    print("dropped from the filter that day (13 of 15 seeds failed it). For the OLD rule,")
    print()
    print("ranked by mean score over all task x seed runs, best first.")
    print()
    hdr = (f"{'#':>2} {'sigma':>5} {'batch':>5} {'dist':>6} {'temp':>4} {'bucket':>6} |"
           f" {'runs':>4} {'full':>4} {'short':>5} |"
           f" {'mean':>6} {'+-':>2} {'sd':>5} |"
           f" {'centred':>7} {'+-':>2} {'sd':>5} |"
           f" {'earned':>6} {'seed-win':>8} {'no-improve':>10} |"
           f" {'pass/run':>8} {'sim(top1)':>9}")
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for key, rs in by_key.items():
        scores = [r["score"] for r in rs]
        centred = [r["score"] - task_mean[r["task"]] for r in rs]
        sims = [r["sim"] for r in rs if not math.isnan(r["sim"])]
        rows.append({
            "key": key, "n": len(rs),
            "full": sum(1 for r in rs if r["rows"] >= args.budget),
            "short": sum(1 for r in rs if r["rows"] < args.budget),
            "mean": statistics.mean(scores), "sd": sd(scores),
            "cmean": statistics.mean(centred), "csd": sd(centred),
            "noimp": sum(1 for r in rs if not r["improved"]),
            "earned": sum(1 for r in rs if r["earned"]),
            "seedwin": sum(1 for r in rs if r["seed_win"]),
            "pass": statistics.mean(r["passers"] for r in rs),
            "sim": statistics.mean(sims) if sims else float("nan"),
        })
    rows.sort(key=lambda r: -r["mean"])

    for i, r in enumerate(rows, 1):
        k = r["key"]
        kk = ["--" if v is None else v for v in k]
        print(f"{i:>2} {kk[0]:>5} {kk[1]:>5} {kk[2]:>6} {kk[3]:>4} {kk[4]:>6} |"
              f" {r['n']:>4} {r['full']:>4} {r['short']:>5} |"
              f" {r['mean']:>6.3f} {'+-':>2} {r['sd']:>5.3f} |"
              f" {r['cmean']:>+7.3f} {'+-':>2} {r['csd']:>5.3f} |"
              f" {r['earned']:>6} {r['seedwin']:>8} {r['noimp']:>4}/{r['n']:<5} |"
              f" {r['pass']:>8.1f} {r['sim']:>9.3f}")

    print()
    if len(by_key) < 2:
        print("`centred` is identically zero here: it subtracts the task mean taken over")
        print("the roots given, and these roots hold ONE configuration, so that mean is")
        print("the arm's own. The centred column is only meaningful across a grid.")
        print()
    print("`centred` subtracts each task's own grid-wide mean before averaging, so it is")
    print("the arm's offset from the grid in that task's units. `no-improve` counts runs")
    print("whose best QED+SA-valid molecule did not beat the seed they started from.")
    print("`earned` counts runs whose reported score came from a molecule the GENERATOR")
    print("produced; `seed-win` runs that beat the reference only because the seed itself")
    print("was resampled and re-docked higher. runs = earned + seed-win + no-improve. An")
    print("arm with earned=0 measured its seeds, not the model.")
    total_earned = sum(r["earned"] for r in rows)
    total_seedwin = sum(r["seedwin"] for r in rows)
    if total_earned == 0:
        print()
        print(f"*** earned = 0 over all {len(runs)} runs: NO reported score here came "
              f"from a molecule")
        print(f"*** the generator produced. {total_seedwin} run(s) scored above the "
              f"reference on a re-dock of")
        print("*** the seed. These numbers measure the starting molecules.")
    if args.with_similarity:
        print("`sim(top1)` is the mean ECFP4 similarity of the molecule actually reported;")
        print("it is >= 0.60 by construction here, since similarity is in the filter.")
    else:
        print("`sim(top1)` is the mean ECFP4 similarity of the molecule actually reported;")
        print("the lead task would require it to be >= 0.60, and it is NOT enforced here.")

    if args.by_task:
        print()
        print(f"per task, over the {len(by_key)} configuration(s) above:")
        from benchmark.lead_seed_vs_constraints import seed_qualifies

        thdr = (f"{'target':>8} {'mol':>4} | {'runs':>4} {'full':>4} {'short':>5} |"
                f" {'mean':>7} {'sd':>7} | {'earned':>6} {'no-improve':>10} |"
                f" {'pass/run':>8} {'sim(top1)':>9} | {'seed ok?':>8}")
        print(thdr)
        print("-" * len(thdr))
        per_task_mean = []
        seed_bad = []
        for task in sorted({r["task"] for r in runs}, key=lambda t: (t[1], t[0])):
            rs = [r for r in runs if r["task"] == task]
            full = [r for r in rs if r["rows"] >= args.budget]
            scores = [r["score"] for r in full]
            sims = [r["sim"] for r in rs if not math.isnan(r["sim"])]
            mean = statistics.mean(scores) if scores else float("nan")
            if scores:
                per_task_mean.append(mean)
            sdtxt = f"{sd(scores):7.3f}" if len(scores) > 1 else "     --"
            ok, why = seed_qualifies(task[1], task[0],
                                     with_similarity=args.with_similarity)
            if not ok:
                seed_bad.append((task[1], task[0], why))
            print(f"{task[1]:>8} {task[0]:>4} | {len(rs):>4} {len(full):>4}"
                  f" {len(rs) - len(full):>5} | {mean:7.3f} {sdtxt} |"
                  f" {sum(1 for r in rs if r['earned']):>6}"
                  f" {sum(1 for r in rs if not r['improved']):>4}/{len(rs):<5} |"
                  f" {statistics.mean(r['passers'] for r in rs):>8.1f}"
                  f" {statistics.mean(sims) if sims else float('nan'):>9.3f} |"
                  f" {'yes' if ok else 'NO':>8}")
        print()
        if per_task_mean:
            pooled = [r["score"] for r in runs if r["rows"] >= args.budget]
            print(f"mean over the {len(per_task_mean)} task(s) = "
                  f"{statistics.mean(per_task_mean):.3f}"
                  f"   sd across tasks {sd(per_task_mean):.3f}"
                  f"   pooled over runs {statistics.mean(pooled):.3f}")
            print("Tasks dock on different scales, so the across-task sd is scale spread,")
            print("not run-to-run noise. The per-task sd columns are the noise.")
        if seed_bad:
            print()
            print(f"CAVEAT -- {len(seed_bad)} of {len(per_task_mean) or len(seed_bad)} "
                  "task(s) have a SEED THAT FAILS THE FILTER, so on those the fallback")
            print("reports a molecule the filter would reject. A run that 'scored its "
                  "seed' there")
            print("did not score a valid answer. This travels with the number; do not "
                  "drop it.")
            for tgt, idx, why in seed_bad:
                print(f"  {tgt} [{idx}]: seed fails {', '.join(why)}")

    # Per-axis marginals on the centred score.
    print()
    print("per-axis marginals on the centred score (mean over every run at that level):")
    levels = {ax: sorted({r["key"][i] for r in rows}) for i, ax in enumerate(AXES)}
    for i, ax in enumerate(AXES):
        parts = []
        for lv in levels[ax]:
            xs = [r["score"] - task_mean[r["task"]] for r in runs if r["key"][i] == lv]
            parts.append(f"{lv}: {statistics.mean(xs):+.3f} +- {sd(xs):.3f} (n={len(xs)})")
        print(f"  {ax:<20} " + "   ".join(parts))

    if unreadable:
        print()
        print(f"{len(unreadable)} run(s) could not be scored:", file=sys.stderr)
        for line in unreadable:
            print(f"  {line}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
