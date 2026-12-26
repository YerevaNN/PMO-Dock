"""Can the Reinvent RNN prior even represent the lead tasks' seed molecules?

Background. `reinvent.prior` is a 34-token de-novo RNN vocabulary with no stereocentre
and no charged-atom tokens. REINVENT4 validates every inception seed against it and
RAISES rather than skipping (`runmodes/RL/memories/inception.py:129`), so a lead whose
SMILES needs a token the prior does not have cannot be run at all. An early pilot lost 3 of
the 6 lead VALIDATION tasks to exactly this.

This tool answers the question the pilot left open (`06-...md`, open decision 2): does the
same hold on the HELD-OUT lead tasks? It reads only the seed molecules from
`benchmark/actives.csv` and the prior's vocabulary. It runs no model, scores nothing,
tunes nothing and reads no result, so it leaks nothing from the test split -- but it does
touch held-out task definitions, which is why it is a tool with a report rather than a
line in a sweep.

For every lead that the vocabulary refuses, it also prices the obvious repair: hand
inception a FLATTENED copy of the lead (stereo stripped, optionally neutralised) while the
reward keeps scoring against the real one. The question is what that costs in the
benchmark's own similarity measure, so the fingerprint here is deliberately identical to
the one the reward and the metric use --
`GetMorganFingerprintAsBitVect(mol, 2, 2048)`, `comp_pmodock.py:188`. RDKit's default is
`useChirality=False`, so stereo stripping is expected to be free; charge is not, because a
formal charge changes the Morgan atom invariants.

A neutralised lead's similarity to its own real self is also a close ESTIMATE of the
CEILING on similarity for anything this generator can emit, since the RNN cannot produce a
charged atom at all. It is an estimate, not a proven maximum: the flattened parent is the
obvious nearest neutral molecule but is not shown to be the maximiser over all neutral
molecules.

Usage:
    python -m reinvent4.tools.lead_vocab_feasibility [--prior PATH]
"""

from __future__ import annotations

import argparse
import os
import sys

from benchmark.actives_loader import lead_seed_smiles
from benchmark.splits import LEAD_SIM_THRESHOLD, LEAD_TEST_TASKS, LEAD_VALIDATION_TASKS


def load_vocabulary(prior_path: str) -> set[str]:
    import torch

    blob = torch.load(prior_path, map_location="cpu", weights_only=False)
    vocab = blob["vocabulary"]
    # REINVENT's Vocabulary exposes its tokens as a dict-like; fall back to iterating.
    for attr in ("tokens", "_tokens"):
        if hasattr(vocab, attr):
            got = getattr(vocab, attr)
            return set(got() if callable(got) else got)
    return set(vocab)


def tokenize(prior_path: str, smiles: str) -> list[str]:
    import torch

    blob = torch.load(prior_path, map_location="cpu", weights_only=False)
    return blob["tokenizer"].tokenize(smiles)


def flatten(smiles: str, *, neutralise: bool) -> str:
    """Stereo stripped, and optionally every formal charge removed."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(mol)
    if neutralise:
        for atom in mol.GetAtoms():
            if atom.GetFormalCharge():
                atom.SetFormalCharge(0)
                atom.SetNumExplicitHs(0)
                # `SetNoImplicit(False)` lets RDKit re-derive the hydrogen count from the
                # now-neutral valence. Without it a quaternary [NH2+] keeps its explicit
                # count and sanitization fails. (It is SetNoImplicit, not SetNoImplicitHs.)
                atom.SetNoImplicit(False)
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol, catchErrors=True)
    return Chem.MolToSmiles(mol)


def tanimoto(a: str, b: str) -> float:
    """The benchmark's own fingerprint -- see comp_pmodock.py:188."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem

    fa = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(a), 2, 2048)
    fb = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(b), 2, 2048)
    return DataStructs.TanimotoSimilarity(fa, fb)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--prior",
        default=os.path.join(
            os.environ.get("REINVENT_PRIOR_BASE", ""), "reinvent.prior"
        ),
    )
    args = ap.parse_args()

    if not os.path.isfile(args.prior):
        sys.exit(f"prior not found: {args.prior!r} (set REINVENT_PRIOR_BASE or --prior)")

    vocab = load_vocabulary(args.prior)
    print(f"prior:            {args.prior}")
    print(f"vocabulary size:  {len(vocab)}")
    print(f"vocabulary:       {sorted(vocab)}")
    print(f"lead threshold:   delta = {LEAD_SIM_THRESHOLD}")
    print()

    splits = [("validation", LEAD_VALIDATION_TASKS), ("TEST (held out)", LEAD_TEST_TASKS)]
    summary = {}

    for split_name, tasks in splits:
        print("=" * 78)
        print(f"{split_name}: {len(tasks)} tasks")
        print("=" * 78)
        runnable = 0
        for target, idx in tasks:
            smiles = lead_seed_smiles(target, idx)
            missing = sorted({t for t in tokenize(args.prior, smiles) if t not in vocab})
            label = f"{target} mol {idx}"
            if not missing:
                runnable += 1
                print(f"  {label:<16} OK")
                continue
            flat = flatten(smiles, neutralise=False)
            neut = flatten(smiles, neutralise=True)
            t_flat = tanimoto(smiles, flat)
            t_neut = tanimoto(smiles, neut)
            flat_missing = sorted(
                {t for t in tokenize(args.prior, flat) if t not in vocab}
            )
            repair = "stereo only" if not flat_missing else "needs neutralising"
            print(
                f"  {label:<16} REFUSED  missing={missing}\n"
                f"  {'':<16} repair: {repair};  Tanimoto(real, stereo-stripped) = {t_flat:.4f}"
                f";  Tanimoto(real, neutralised) = {t_neut:.4f}"
            )
            if flat_missing and t_neut < LEAD_SIM_THRESHOLD:
                print(
                    f"  {'':<16} ** the estimated CEILING {t_neut:.4f} is BELOW the task "
                    f"threshold {LEAD_SIM_THRESHOLD}: no molecule this generator can emit "
                    f"is expected to pass **"
                )
        summary[split_name] = (runnable, len(tasks))
        print()

    print("=" * 78)
    for split_name, (runnable, total) in summary.items():
        print(f"{split_name:<18} {runnable}/{total} seeds the prior can represent")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
