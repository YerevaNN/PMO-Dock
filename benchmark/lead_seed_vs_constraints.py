#!/usr/bin/env python3
"""For each lead task, does the SEED molecule itself satisfy the lead filter?

    python benchmark/lead_seed_vs_constraints.py

WHY THIS MATTERS. The lead metric says "report the best qualifying molecule, or the
seed's own docking score if nothing qualifies". That fallback is only coherent if the
seed itself qualifies -- otherwise the metric reports a value its own filter rejects,
and every method that fails to clear the bar by a wide margin scores identically.

MEASURED 2026-12-19 (jobs 464229, 464241, 464244), with the per-target DOCKING FLOOR in
the filter: 13 of the 15 lead tasks had a seed below their own floor, `5ht1b` [0] by
4.3 kcal/mol. That finding is why the floor was dropped from the lead filter on
2026-12-21 at the user's instruction: the task is now "optimise docking as far as you
can, subject to staying drug-like, synthesisable and similar to the seed".

This file reports BOTH, per constraint, so the decision stays checkable:
  * `docking_score` -- no longer in the filter. Kept in the output as the record of
    why it was dropped.
  * `qed_score`, `sa_score` -- the filter as it now stands. If a seed fails one of
    these, the fallback is incoherent for that task under the NEW rule too, and that
    must be known rather than assumed.
  * `similarity_score` -- a molecule's similarity to itself is 1.0, so the seed passes
    this by construction. Stated, not measured.

QED AND SA ARE COMPUTED FROM THE SEED SMILES, not read from `actives.csv`. That file's
`SA` column is the *reward* `(10 - raw_sa) / 9`, not raw SA -- a first version of this
file compared it against the raw [1.00, 4.00] window and reported all 15 seeds failing,
which is an artefact of mixing two quantities. The constraint is on raw SA, so this
computes `sascorer.calculateScore` and `QED.qed` directly, the same two functions
`reinvent4/plugins/reinvent_plugins/components/comp_pmodock.py:370-372` calls to fill
the `qed` and `raw_sa` columns every run is scored on. The CSV's own columns are printed
beside them as a cross-check. Thresholds come from `benchmark.tasks.lead_constraints`;
no number is restated here.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rdkit import Chem  # noqa: E402
from rdkit.Chem import QED  # noqa: E402

from benchmark.actives_loader import lead_seed_row, lead_seed_smiles  # noqa: E402
from benchmark.splits import LEAD_TEST_TASKS, LEAD_VALIDATION_TASKS  # noqa: E402
from benchmark.synthesizability.sascorer import calculateScore  # noqa: E402
from benchmark.tasks import lead_constraints  # noqa: E402

SIM = "06"


def seed_properties(target: str, idx: int) -> dict:
    """The seed's DS, QED and raw SA on the same scales a run's history.csv carries."""
    row = lead_seed_row(target, idx)
    mol = Chem.MolFromSmiles(lead_seed_smiles(target, idx))
    if mol is None:
        raise ValueError(f"{target} [{idx}]: seed SMILES does not parse")
    raw_sa = float(calculateScore(mol))
    return {
        "docking_score": float(row["DS"]),
        "qed_score": float(QED.qed(mol)),
        "sa_score": raw_sa,
        "csv_qed": float(row["QED"]),
        "csv_sa_reward": float(row["SA"]),
        "sa_reward": (10.0 - raw_sa) / 9.0,
    }


CHECKS = (
    ("docking_score", "dropped from the filter 2026-12-21"),
    ("qed_score", "in the filter"),
    ("sa_score", "in the filter"),
)

# The filter as it stands after 2026-12-21. `similarity_score` is omitted deliberately:
# a molecule's similarity to itself is 1.0, so the seed passes it by construction and
# checking it would only invite someone to "fix" a constraint that cannot fail.
FILTER_KEYS = ("qed_score", "sa_score")


def seed_qualifies(target: str, idx: int, with_similarity: bool = True):
    """(does the seed satisfy the lead filter, which keys it fails).

    Callers use this to mark the tasks where the metric's fallback is not a valid
    answer -- the seed is reported when nothing qualifies, and on 10 of the 15 lead
    tasks the seed does not qualify either. `with_similarity` is accepted so the caller
    can pass its own filter setting through honestly; it does not change the result,
    because similarity to self is 1.0.
    """
    props = seed_properties(target, idx)
    cons = lead_constraints(target, SIM)
    failed = []
    for key in FILTER_KEYS:
        lo, hi = (float(x) for x in cons[key])
        if not lo <= props[key] <= hi:
            failed.append(key)
    return (not failed), failed


def main() -> int:
    totals = {key: 0 for key, _ in CHECKS}
    n_tasks = 0
    new_rule_fail = []
    drift = []

    for label, tasks in (("VALIDATION", LEAD_VALIDATION_TASKS), ("TEST", LEAD_TEST_TASKS)):
        print()
        print(f"=== {label} tasks ===")
        print(f"{'target':>8} {'mol':>4} | {'DS':>7} {'floor':>7} {'ok':>3} |"
              f" {'QED':>6} {'min':>5} {'ok':>3} | {'rawSA':>6} {'max':>5} {'ok':>3}")
        print("-" * 78)
        for target, idx in tasks:
            n_tasks += 1
            props = seed_properties(target, idx)
            cons = lead_constraints(target, SIM)
            cells, fails = [], []
            for key, _ in CHECKS:
                lo, hi = (float(x) for x in cons[key])
                val = props[key]
                ok = lo <= val <= hi
                totals[key] += not ok
                if not ok:
                    fails.append(key)
                cells.append((val, hi if key == "sa_score" else lo, ok))
            ok, filter_fails = seed_qualifies(target, idx)
            if not ok:
                new_rule_fail.append((target, idx, filter_fails))
            if abs(props["qed_score"] - props["csv_qed"]) > 5e-3:
                drift.append(f"{target} [{idx}]: QED computed {props['qed_score']:.3f} "
                             f"vs actives.csv {props['csv_qed']:.3f}")
            if abs(props["sa_reward"] - props["csv_sa_reward"]) > 5e-3:
                drift.append(f"{target} [{idx}]: SA reward computed "
                             f"{props['sa_reward']:.3f} vs actives.csv "
                             f"{props['csv_sa_reward']:.3f}")
            (ds, dsb, dsok), (q, qb, qok), (sa, sab, saok) = cells
            print(f"{target:>8} {idx:>4} | {ds:7.3f} {dsb:7.3f} {'yes' if dsok else 'NO':>3} |"
                  f" {q:6.3f} {qb:5.2f} {'yes' if qok else 'NO':>3} |"
                  f" {sa:6.2f} {sab:5.2f} {'yes' if saok else 'NO':>3}")

    print()
    print(f"Across all {n_tasks} lead tasks:")
    for key, note in CHECKS:
        print(f"  {key:<16} {totals[key]:>2} seed(s) fail  ({note})")
    print("  similarity_score  0 seed(s) fail  (a molecule's similarity to itself is 1.0)")
    print()
    if drift:
        print("CROSS-CHECK AGAINST actives.csv DISAGREES -- the computed property and the")
        print("stored column are not the same number, so one of them is not what runs see:")
        for line in drift:
            print(f"  {line}")
        print()
    else:
        print("Cross-check: computed QED and SA reward match actives.csv's own columns on")
        print("all 15 seeds, so the stored columns and the runtime computation agree.")
        print()
    if new_rule_fail:
        print("UNDER THE CURRENT FILTER (QED + SA + similarity) these seeds do NOT qualify,")
        print("so the fallback is still reporting a value the filter would reject:")
        for target, idx, fails in new_rule_fail:
            print(f"  {target} [{idx}]: fails {', '.join(fails)}")
        return 1
    print("UNDER THE CURRENT FILTER (QED + SA + similarity) EVERY seed qualifies, so the")
    print("fallback reports a value the filter admits. A method now scores above its seed")
    print("exactly when it improves on it -- which is what the fallback was meant to mean.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
