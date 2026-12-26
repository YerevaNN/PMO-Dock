#!/usr/bin/env python3
"""Can Mol2Mol and LibInvent take each lead task's seed molecule as INPUT?

    python -m reinvent4.tools.seeded_generator_feasibility

`lead_vocab_feasibility.py` asks this of the de-novo Reinvent RNN, where the seed enters
through inception's replay memory and a missing token raises at run time. The two seeded
generators fail differently and earlier:

* **Mol2Mol** writes the seed to `seed.smi` and resamples it every RL step, so the seed
  is the model's *input*. A token the transformer's vocabulary lacks is NOT a run that
  cannot start -- the encoder deletes it and the run proceeds (job 449672). This tool
  reports what `reinvent4/m2m_seed.py` would hand the model instead, and what that
  substitute costs in the benchmark's own similarity measure.

* **LibInvent** needs a Bemis-Murcko scaffold with explicit attachment points.
  `reinvent_lead_runner.scaffold_with_attachment_points` RAISES for a lead whose Murcko
  scaffold is the whole molecule, because then there are no R-groups to decorate.

Runs no model and spends no oracle call: it reads `benchmark/actives.csv`, the priors'
own vocabularies, and RDKit. A refusal here is a task that generator cannot be run on at
all, which is a fact about the leaderboard row rather than about the configuration.
"""

from __future__ import annotations

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmark.actives_loader import lead_seed_smiles  # noqa: E402
from benchmark.splits import (  # noqa: E402
    LEAD_SIM_THRESHOLD,
    LEAD_TEST_TASKS,
    LEAD_VALIDATION_TASKS,
)
from reinvent4.m2m_seed import (  # noqa: E402
    SEED_AS_IS,
    UnspellableLead,
    m2m_missing_tokens,
    m2m_seed_for,
    m2m_vocabulary,
)

# The two Mol2Mol priors `reinvent_lead_runner.m2m_prior_for` can choose between. Both
# are checked, because the similarity floor selects the prior and a tier the vocabulary
# cannot spell would only surface when that tier is run.
M2M_PRIOR_KEYS = (".m2m_high", ".m2m_medium")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--sim-thr",
        type=float,
        default=LEAD_SIM_THRESHOLD,
        help="Similarity floor a substitute seed must itself clear (default: the task's).",
    )
    args = ap.parse_args()

    from reinvent4.reinvent_lead_runner import prior_path, scaffold_with_attachment_points

    paths = {key: prior_path(key) for key in M2M_PRIOR_KEYS}
    for key, path in paths.items():
        if not os.path.isfile(path):
            print(f"prior not found for {key}: {path!r}", file=sys.stderr)
            return 2
        print(f"{key:<14} {len(m2m_vocabulary(path)):>5} tokens   {path}")
    print(f"\nsubstitute seeds must clear sim_thr = {args.sim_thr}\n")

    splits = [("validation", LEAD_VALIDATION_TASKS), ("TEST (held out)", LEAD_TEST_TASKS)]
    tally = {}
    for split_name, tasks in splits:
        print(f"--- {split_name} " + "-" * (70 - len(split_name)))
        as_is = runnable = ok_lib = 0
        for target, idx in tasks:
            smiles = lead_seed_smiles(target, idx)
            label = f"{target} {idx}"

            # Checked against BOTH priors; the worse answer is the one that matters,
            # since the similarity floor picks the prior at run time.
            missing = sorted(set().union(*(set(m2m_missing_tokens(p, smiles)) for p in paths.values())))
            try:
                records = [m2m_seed_for(smiles, p, args.sim_thr) for p in paths.values()]
            except UnspellableLead as exc:
                m2m = f"REFUSED: {exc}"
            else:
                runnable += 1
                worst = min(records, key=lambda r: r["similarity_to_lead"])
                if worst["disposition"] == SEED_AS_IS:
                    as_is += 1
                    m2m = "ok, as-is"
                else:
                    m2m = (
                        f"REPAIRED missing={' '.join(missing)} -> {worst['disposition']}, "
                        f"Tanimoto {worst['similarity_to_lead']:.4f} to the lead"
                    )

            try:
                scaffold = scaffold_with_attachment_points(smiles)
                lib = f"ok, {scaffold.count('*')} attachment point(s)"
                ok_lib += 1
            except Exception as exc:  # the runner raises for a lead with no R-groups
                lib = f"REFUSED: {exc}"

            print(f"  {label:<12} mol2mol:   {m2m}")
            print(f"  {'':<12} libinvent: {lib}")
        tally[split_name] = (as_is, runnable, ok_lib, len(tasks))
        print()

    print("summary")
    for split_name, (a, r, l, n) in tally.items():
        print(
            f"  {split_name:<18} mol2mol {r}/{n} runnable ({a}/{n} with the lead itself)"
            f"   libinvent {l}/{n}"
        )
    print()
    print("For comparison, the de-novo RNN (job 432675, lead_vocab_feasibility.py):")
    print("  validation 3/6 as-is, 4/6 after stereo-stripping;")
    print("  TEST       7/9 as-is, 8/9 after stereo-stripping.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
