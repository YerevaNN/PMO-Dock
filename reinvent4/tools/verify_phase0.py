#!/usr/bin/env python3
"""Check a Phase 0 smoke run against every gate criterion in 04-experiment-plan.md.

`smoke.slurm` used to check one of them in bash: that `history.csv` has exactly `BUDGET`
data rows. The other criteria -- "the column set matches Saturn's and
`benchmark/metrics/task_metrics.py` works unmodified", "an agent checkpoint and a summary
CSV are written" -- were left for a human to confirm by eye, which means in practice they
would have been confirmed by assertion.

This runs them. The metrics check in particular is not a column-name comparison: it calls
`compute_binary_hits` and `metric_hit_rate` from `benchmark/metrics/task_metrics.py` on
the real history, with the real per-target constraints from `benchmark/tasks.py`, and
fails if either raises. That is what "works unmodified" has to mean to be worth checking.

    python reinvent4/tools/verify_phase0.py --run-dir <dir> --budget 300 --target parp1

Exits 0 when every criterion holds, 1 otherwise, printing one line per criterion either
way. Nothing here is REINVENT4-specific apart from the artefact names, so it is equally
usable on a re-run at a different budget or target.
"""

from __future__ import annotations

import argparse
import os
import sys

# history.csv's column names are the component's (comp_pmodock.HISTORY_COLUMNS); the
# metrics module speaks the benchmark's. This is the whole of the translation, and
# keeping it in one place is what lets task_metrics.py stay unmodified.
HISTORY_TO_METRIC = {
    "raw_vina": "docking_score",
    "qed": "qed_score",
    "raw_sa": "sa_score",
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True, help="directory holding history.csv")
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--target", required=True, help="e.g. parp1 (for the hit constraints)")
    ap.add_argument("--runner-rc", type=int, default=None, help="the runner's exit code")
    args = ap.parse_args(argv)

    import pandas as pd

    from benchmark.metrics.task_metrics import HitRange, compute_binary_hits, metric_hit_rate
    from benchmark.tasks import task_name2constraints

    failures: list[str] = []

    def check(ok: bool, label: str, detail: str = "") -> None:
        print(f"{'PASS' if ok else 'FAIL'}  {label}{(': ' + detail) if detail else ''}")
        if not ok:
            failures.append(label)

    run_dir = os.path.abspath(args.run_dir)
    history = os.path.join(run_dir, "history.csv")

    # --- criterion 1: the runner exited 0, through the graceful BudgetExhausted path ----
    if args.runner_rc is not None:
        check(args.runner_rc == 0, "runner exited 0", f"rc={args.runner_rc}")

    if not os.path.isfile(history):
        check(False, "history.csv exists", history)
        return 1
    check(True, "history.csv exists", history)

    df = pd.read_csv(history)

    # --- criterion 2: exactly `budget` data rows ---------------------------------------
    # The invariant the unit tests pin against a fake sampler, here against the real one.
    check(
        len(df) == args.budget,
        "history.csv has exactly the budgeted number of rows",
        f"{len(df)} rows, expected {args.budget}",
    )

    # One scored molecule is one distinct canonical SMILES, so a duplicate row would mean
    # the budget counter and the history disagree about what a call is.
    n_unique = df["smiles"].nunique() if "smiles" in df.columns else -1
    check(
        n_unique == len(df),
        "every history row is a distinct molecule",
        f"{n_unique} distinct smiles in {len(df)} rows",
    )

    # --- criterion 3: task_metrics.py reads it unmodified ------------------------------
    missing = [c for c in HISTORY_TO_METRIC if c not in df.columns]
    check(
        not missing,
        "history carries the property columns the metrics need",
        f"missing {missing}; present {list(df.columns)}" if missing else ", ".join(df.columns),
    )

    if not missing:
        constraints = task_name2constraints(f"hit.{args.target}")
        renamed = df.rename(columns=HISTORY_TO_METRIC)
        prop_cols = list(constraints)
        try:
            scored = compute_binary_hits(
                renamed,
                prop_cols=prop_cols,
                hit_ranges={c: HitRange(*constraints[c]) for c in prop_cols},
                out_col="score",
            )
            rate = metric_hit_rate(scored, score_col="score", max_calls=args.budget)
            check(True, "task_metrics.py computes a hit rate unmodified", f"{rate:.2f}%")
            print(f"      (constraints used: {constraints})")
        except Exception as exc:  # noqa: BLE001 - the failure is the result
            check(False, "task_metrics.py computes a hit rate unmodified", repr(exc))

    # --- criterion 4: the artefacts REINVENT4 is supposed to leave behind ---------------
    # The checkpoint is the evidence the stop went through StageInterruptedControlled
    # rather than a crash: Handler.__exit__ writes it on the graceful path only.
    names = os.listdir(run_dir)
    chkpt = [n for n in names if n.endswith(".chkpt")]
    summary = [n for n in names if n.startswith("summary") and n.endswith(".csv")]
    check(bool(chkpt), "agent checkpoint written", ", ".join(chkpt) or f"none in {run_dir}")
    check(bool(summary), "REINVENT4 summary CSV written", ", ".join(summary) or f"none in {run_dir}")

    print()
    if failures:
        print(f"PHASE 0 FAILED: {len(failures)} criterion/criteria not met: {failures}")
        return 1
    print("PHASE 0 PASSED: every criterion in 04-experiment-plan.md holds.")
    print("Still to record by hand from the SLURM accounting: walltime and peak GPU memory.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
