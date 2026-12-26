#!/usr/bin/env python3
"""Score the lead mechanism screen: one lead score per arm, over runs.

    python reinvent4/tools/analyze_lead_screen.py \
        --roots '/mnt/weka/$USER/results/sweeps/lead-426165/shard-*' --budget 1000

The lead score follows arXiv:2610.19011 section 2.2 as transcribed in
`reports/2026-12-04-arubani-port/07-validation-to-leaderboard.md`:

    H(x) = 1  iff  QED in [0.6, 1.0]  and  SA in [1.0, 4.0]
                   and  s(x) >= s_min(target)  and  sim(x, x0) >= 0.6

and the reported score is **the highest docking score among molecules satisfying every
constraint in H** -- top-1, not a top-k mean and not a hit rate. The paper then specifies
a fallback: *"If no generated molecule satisfies the constraints, or if the best
constrained score is worse than the seed's docking score, we report the seed's score."*

Both halves of that fallback matter and are applied here. A sweep in which no arm ever
clears the docking floor reports the seed's score for every arm and measures nothing, so
`fallback` is counted and printed per arm: an arm whose runs are mostly fallback has not
been measured, however tight its standard deviation looks.

Constraints come from `verify_phase0.constraints_for`, the same function
`analyze_sweep.py` uses, so this file chooses no thresholds of its own. The seed
molecule's docking score comes from `benchmark/actives_loader.lead_seed_ds`, i.e. from
`actives.csv`, not from the run.

Runs that did not spend their budget are reported separately rather than pooled: their
metric is computed over fewer oracle calls than the benchmark specifies.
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

from reinvent4.tools.verify_phase0 import HISTORY_TO_METRIC  # noqa: E402

RUN_RE = re.compile(r"start_mol_idx-(\d+)/([^/]+)/seed-(\d+)")
SHARD_RE = re.compile(r"shard-(\d+)-\d+")


def arm_of(cfg: dict) -> tuple:
    """(warmup, dock_gate, bucket_size) as the run was actually configured."""
    stages = cfg.get("stage") or []
    warmup = len(stages) > 1
    gate = None
    for st in stages:
        for comp in (st.get("scoring") or {}).get("component") or []:
            for name, body in comp.items():
                if name != "PMODock":
                    continue
                for ep in body.get("endpoint") or []:
                    g = (ep.get("params") or {}).get("dock_gate")
                    if g is not None:
                        gate = g
    bucket = (cfg.get("diversity_filter") or {}).get("bucket_size")
    return (warmup, gate, bucket)


FLOOR_HIT = "hit"
FLOOR_SEED = "seed"


def score_run(path: str, target: str, start_idx: int, floor: str = FLOOR_HIT,
              exclude_lead: bool = False, strict: bool = False):
    """(lead score, used_fallback, n_passers, n_rows) for one history.csv.

    `exclude_lead` drops the lead molecule's own rows before H is applied. A seeded run
    holds the lead in inception's replay memory and resamples it, so it is scored
    repeatedly -- at similarity 1.0 by construction, and at its own docking score. Left
    in, the seed can be reported as the run's best "generated" molecule, which makes the
    paper's fallback rule circular: the rule exists to say what to report when nothing
    was found, and counting the seed as a find defeats it. The default is `False`, the
    behaviour every number recorded before 2026-12-10 was computed with; see
    `reports/2026-12-08-yerevann-port/15-lead-seed-floor.md` for the measurement of what
    flipping it does and does not change.

    `floor` selects the DOCKING constraint only; QED, SA and similarity are untouched.

    - `"hit"` (the default, and the benchmark's own rule) uses the per-target floor from
      `HIT_DOCKING_THRESHOLDS` -- `parp1` 10.00, `fa7` 8.50, `5ht1b` 8.7845.
    - `"seed"` uses the seed molecule's own recorded docking score instead. This is NOT
      the benchmark metric and must never be reported as one. It exists because no lead
      seed in this benchmark clears its own target's hit floor (measured, job 437378), so
      the default rule asks a lead run to beat a bar its own starting molecule fails. The
      seed floor asks the narrower question the task name suggests: did the agent IMPROVE
      on the molecule it was given, while staying similar to it?

    `strict` decides the fallback comparison. The paper's wording is "worse than the
    seed's docking score", which this file read as `best < seed_ds` -- so a tie counts as
    a win. `strict=True` reads it as "not HIGHER than the seed", `best <= seed_ds`, so a
    tie falls back. **This never changes a reported score**: when `best == seed_ds` both
    branches report `seed_ds`. It changes only the fallback COUNT, and under `floor="seed"`
    it changes it a lot, because there the seed sits in the passer set at exactly the
    floor and ties with itself by construction. Both guards exist for the same artefact;
    `strict` catches it even where the lead is spelled in a form `lead_forms` misses.

    The default is positional-compatible, so every existing caller keeps the benchmark
    rule without edit; `test_lead_seed_floor.py` pins that.
    """
    import pandas as pd

    from benchmark.actives_loader import lead_seed_ds
    from reinvent4.tools.verify_phase0 import constraints_for

    if floor not in (FLOOR_HIT, FLOOR_SEED):
        raise ValueError(f"floor must be {FLOOR_HIT!r} or {FLOOR_SEED!r}, got {floor!r}")

    df = pd.read_csv(path)
    n_rows = len(df)
    if df.empty:
        return None
    renamed = df.rename(columns=HISTORY_TO_METRIC)
    constraints = dict(constraints_for("lead.sim_06", target))
    if floor == FLOOR_SEED:
        upper = constraints["docking_score"][1]
        constraints["docking_score"] = [float(lead_seed_ds(target, start_idx)), upper]
    missing = [c for c in constraints if c not in renamed.columns]
    if missing:
        raise KeyError(f"{path}: history lacks {missing}; cannot apply H")

    ok = None
    for col, (lo, hi) in constraints.items():
        v = pd.to_numeric(renamed[col], errors="coerce")
        hit = (v >= float(lo)) & (v <= float(hi))
        ok = hit if ok is None else (ok & hit)

    if exclude_lead and "smiles" in renamed.columns:
        from benchmark.actives_loader import lead_seed_smiles
        from reinvent4.inception_seed import canonical, lead_forms

        forms = lead_forms(lead_seed_smiles(target, start_idx))
        is_lead = renamed["smiles"].astype(str).map(lambda x: canonical(x.strip())).isin(forms)
        ok = ok & ~is_lead
    passers = renamed.loc[ok, "docking_score"]
    passers = pd.to_numeric(passers, errors="coerce").dropna()

    seed_ds = float(lead_seed_ds(target, start_idx))
    if passers.empty:
        return seed_ds, True, 0, n_rows
    best = float(passers.max())
    beat = (best > seed_ds) if strict else (best >= seed_ds)
    if not beat:
        return seed_ds, True, int(passers.size), n_rows
    return best, False, int(passers.size), n_rows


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

    by_arm: dict[tuple, dict] = {}
    for h in histories:
        m = RUN_RE.search(h)
        cfg_path = os.path.join(os.path.dirname(h), "config.json")
        if m is None or not os.path.exists(cfg_path):
            continue
        start_idx, target, _seed = int(m.group(1)), m.group(2), int(m.group(3))
        with open(cfg_path, encoding="utf-8") as fh:
            arm = arm_of(json.load(fh))
        got = score_run(h, target, start_idx)
        if got is None:
            continue
        score, fb, n_pass, n_rows = got
        sm = SHARD_RE.search(h)
        rec = by_arm.setdefault(arm, {"shard": sm.group(1) if sm else "?", "full": [],
                                      "short": [], "fallback": 0, "passers": []})
        (rec["full"] if n_rows >= args.budget else rec["short"]).append(score)
        rec["fallback"] += int(fb)
        rec["passers"].append(n_pass)

    print(f"lead screen   budget {args.budget}   metric: top-1 docking among H-passers, "
          f"seed-score fallback")
    print()
    print(f"{'shard':>5} {'warm-up':>8} {'gate':>5} {'bucket':>7} | {'full':>4} {'short':>5} "
          f"{'fallback':>8} | {'lead score':>11} {'sd':>6} | {'H-passers/run':>14}")
    print("-" * 104)
    for arm in sorted(by_arm, key=lambda a: by_arm[a]["shard"]):
        r = by_arm[arm]
        warmup, gate, bucket = arm
        vals = r["full"]
        mean = statistics.mean(vals) if vals else float("nan")
        sd = statistics.stdev(vals) if len(vals) > 1 else float("nan")
        sd_s = "    --" if len(vals) < 2 else f"{sd:6.3f}"
        pas = statistics.mean(r["passers"]) if r["passers"] else float("nan")
        print(f"{r['shard']:>5} {str(warmup):>8} {str(gate):>5} {str(bucket):>7} |"
              f" {len(r['full']):>4} {len(r['short']):>5} {r['fallback']:>8} |"
              f" {mean:11.3f} {sd_s} | {pas:14.1f}")
    print()
    print("`fallback` counts runs whose reported score IS the seed's docking score, either")
    print("because nothing satisfied H or because the best passer was worse than the seed.")
    print("`short` runs did not spend the budget and are EXCLUDED from the mean and sd.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
