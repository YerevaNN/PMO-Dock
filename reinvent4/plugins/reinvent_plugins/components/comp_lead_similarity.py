"""Tanimoto similarity to the lead, computed with the BENCHMARK's fingerprint.

REINVENT4 ships its own ``TanimotoSimilarity`` component, and it is not interchangeable
with this one. Measured on job 500441: upstream, asked for radius 2 with neither counts
nor features, returns UNFOLDED sparse fingerprints, while the benchmark's reward and the
leaderboard metric use ``GetMorganFingerprintAsBitVect(mol, 2, 2048)`` -- folded to 2048
bits. Folding collides bits, so the two disagree:

    molecule                        upstream   benchmark
    c1ccc(cc1)C(=O)Nc1ccc(C)cc1      0.73077     0.73077
    CCO                              0.0         0.04

They agree exactly where molecules are genuinely similar and diverge in the near-zero
tail, which is collision noise rather than signal. That is a small difference, and it
would almost certainly not have changed a result -- but "almost certainly" is not a
reason to optimize a different quantity than the one being scored. This component exists
so the warm-up stage climbs exactly the hill `comp_pmodock` measures.

Used only by the lead warm-up stage (`runner_common.apply_warmup_stage`), which spends no
oracle budget: similarity is free, docking is not.
"""

from __future__ import annotations

__all__ = ["LeadSimilarity"]

from typing import List

import numpy as np
from pydantic.dataclasses import dataclass
from rdkit import Chem

from .add_tag import add_tag
from .component_results import ComponentResults

# Kept identical to comp_pmodock by the differential test in
# reinvent4/tests/test_warmup_and_gate.py, which fails if either side moves.
FP_RADIUS = 2
FP_BITS = 2048


def lead_fingerprint(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Unparsable SMILES for similarity reference: {smiles!r}")
    return Chem.AllChem.GetMorganFingerprintAsBitVect(mol, FP_RADIUS, FP_BITS)


@add_tag("__parameters")
@dataclass
class Parameters:
    lead_smiles: List[str]


@add_tag("__component")
class LeadSimilarity:
    number_of_endpoints = 1

    def __init__(self, params: Parameters):
        self.lead_smiles = params.lead_smiles[0]
        self.lead_fp = lead_fingerprint(self.lead_smiles)

    def __call__(self, smilies: List[str]) -> ComponentResults:
        scores = np.zeros(len(smilies), dtype=float)
        valid, fps = [], []

        for i, smiles in enumerate(smilies):
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            if mol is None:
                # Invalid SMILES score 0, matching how the rest of the pipeline treats
                # them; REINVENT4 masks them out of the update anyway.
                continue
            valid.append(i)
            fps.append(Chem.AllChem.GetMorganFingerprintAsBitVect(mol, FP_RADIUS, FP_BITS))

        if fps:
            sims = Chem.AllChem.DataStructs.BulkTanimotoSimilarity(self.lead_fp, fps)
            for i, sim in zip(valid, sims):
                scores[i] = float(sim)

        return ComponentResults([scores])
