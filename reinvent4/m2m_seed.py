"""Choosing what to hand Mol2Mol as its input molecule for a lead task.

THE DEFECT THIS EXISTS TO CLOSE. Mol2Mol takes the lead as model INPUT: the runner
writes it to ``seed.smi`` and REINVENT4 re-encodes that file every RL step. The encoder
is ``reinvent/models/transformer/core/vocabulary.py:82``::

    if token not in self._tokens:
        if hasattr(self, "unk_token") and (self.unk_token is not None):
            ohe_vect[i] = self._tokens[self[self.unk_token]]
        else:
            ohe_keep_mask[i] = False          # <- the token is DELETED

The shipped Mol2Mol vocabularies have no ``unk_token`` attribute at all (job 449672), so
an out-of-vocabulary token takes the second branch and is dropped from the sequence. The
run then starts normally, spends its whole budget and writes a full ``history.csv`` --
having optimized around a molecule with an atom missing. Nothing in the logs says so.
This is the opposite of the de-novo RNN path, where ``inception.py:129`` RAISES; see
``inception_seed.py``.

WHAT IS AFFECTED. Measured on job 449667 and job 449672: the ``.m2m_high`` and
``.m2m_medium`` vocabularies are 128 tokens and carry ``[N+] [N@+] [N@@+] [n+] [nH]
[O-]`` but none of the protonated amines. Three of the fifteen lead seeds need one:

    5ht1b mol 0   [N@H+]     72 tokens in, 71 encoded
    5ht1b mol 1   [NH2+]     26 tokens in, 25 encoded
    5ht1b mol 2   [NH+]      49 tokens in, 48 encoded   <- a HELD-OUT TEST task

The other twelve encode whole. The damage is visible in the generated distributions
(job 449674): the four clean validation tasks put 63-86 % of their molecules over the
0.6 similarity floor, the two truncated ones 8-22 %.

THE RULE IMPLEMENTED HERE, in order, stopping at the first form the vocabulary spells:

1. **As-is.** The usual case -- twelve of the fifteen leads.

2. **Stereo-stripped.** Free: the reward and the metric both fingerprint with
   ``GetMorganFingerprintAsBitVect(mol, 2, 2048)`` (``comp_pmodock.py:188``) and RDKit's
   default is ``useChirality=False``, so stereochemistry sets no bit. By the benchmark's
   own measure the stripped molecule IS the lead. No current lead needs this rung --
   ``[N@H+]`` stripped is ``[NH+]``, equally absent -- but it is tried first because it
   costs nothing and a future seed may need only it.

3. **Neutralised.** Not free, and the cost is recorded rather than hidden. Job 451725
   measured ``Tanimoto(real, neutralised)`` at 0.8472, 0.6571 and 0.7931 for the three
   leads above. All three clear ``sim_thr`` (0.6), which is the test applied below: a
   substitute seed that would not itself satisfy the task's similarity constraint is not
   a starting point, it is a different task, and this module refuses it.

4. **Neutralised and stereo-stripped**, when neutralising alone leaves a stereo token
   the vocabulary lacks.

Otherwise ``UnspellableLead``. A refusal here is a lead Mol2Mol cannot be run on at all,
which is a fact about the leaderboard row rather than about the configuration.

ALTERNATIVES REJECTED, each measured rather than assumed:

* *Another prior.* All six Mol2Mol priors were checked (job 451725): 126-128 tokens,
  and not one carries ``[NH+]``, ``[NH2+]``, ``[NH3+]``, ``[N@H+]``, ``[N@@H+]`` or
  ``[nH+]``. The gap is a property of the Mol2Mol vocabulary, not of the checkpoint.

* *Respelling the same molecule.* ``[NH+]`` can be written ``[N+]([H])`` with the
  hydrogen as an explicit atom, which would be the identical molecule and therefore
  free. ``[H]`` is not in the vocabulary either (job 451725), so this does not exist.

* *Extending the vocabulary.* The token embedding is sized to the vocabulary; a new
  token is an untrained row. It would encode without dropping and mean nothing.

* *Letting it truncate.* The status quo, and the reason this module exists.

WHAT THIS DOES NOT DO. It does not touch ``lead_smiles`` in ``comp_pmodock`` or in the
warm-up stage's ``LeadSimilarity``. The reward, the similarity gate and the leaderboard
metric all keep measuring against the real lead, charge and all. Only the copy handed to
the model is ever substituted, and ``m2m_seed.json`` in each run directory records which
copy that was.
"""

from __future__ import annotations

import functools

# Identical to comp_pmodock.py:188 and comp_lead_similarity.FP_RADIUS/FP_BITS, and held
# identical by the differential test in reinvent4/tests/test_m2m_seed.py. Defined here
# rather than imported so this module needs nothing from the plugin path.
FP_RADIUS = 2
FP_BITS = 2048

# What was handed to the model, recorded in each run directory.
SEED_AS_IS = "as-is"
SEED_STEREO_STRIPPED = "stereo-stripped"
SEED_NEUTRALISED = "neutralised"
SEED_NEUTRALISED_FLAT = "neutralised+stereo-stripped"

# The dispositions that leave the molecule unchanged under the benchmark's fingerprint.
FREE_DISPOSITIONS = (SEED_AS_IS, SEED_STEREO_STRIPPED)


class UnspellableLead(ValueError):
    """Mol2Mol's vocabulary cannot represent the lead, and no repair brings it back."""


@functools.lru_cache(maxsize=8)
def m2m_vocabulary(prior_path: str) -> frozenset[str]:
    """Token set of a Mol2Mol prior.

    A transformer prior stores ``vocabulary``, ``network_parameter`` and
    ``network_state`` and -- unlike an RNN prior -- NO ``tokenizer``, so
    ``inception_seed._prior_blob`` raises ``KeyError`` on one (measured, job 449665).
    ``Vocabulary._tokens`` is a two-way map holding both ``token -> id`` and
    ``id -> token``, so the strings are filtered out rather than taken whole.

    Cached: a lead sweep assembles up to 216 configs in one process and the checkpoint is
    80 MB.
    """
    import torch

    vocab = torch.load(prior_path, map_location="cpu", weights_only=False)["vocabulary"]
    tokens = vocab.tokens() if hasattr(vocab, "tokens") else list(vocab)
    return frozenset(t for t in tokens if isinstance(t, str))


def m2m_tokenize(smiles: str) -> list[str]:
    """Tokens of ``smiles`` under Mol2Mol's tokenizer.

    The transformer's tokenizer is a stateless regex splitter, built here the same way
    ``reinvent.models.transformer.core.dataset`` builds it, so these are the tokens the
    model would be handed. ``with_begin_and_end=False`` because ``^`` and ``$`` are added
    by the dataset and are in every vocabulary by construction.
    """
    from reinvent.models.transformer.core.vocabulary import SMILESTokenizer

    return SMILESTokenizer().tokenize(smiles, with_begin_and_end=False)


def m2m_missing_tokens(prior_path: str, smiles: str) -> list[str]:
    """Tokens of ``smiles`` that the prior's vocabulary would silently drop."""
    vocabulary = m2m_vocabulary(prior_path)
    return sorted({t for t in m2m_tokenize(smiles) if t not in vocabulary})


def _mol(smiles: str):
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Unparsable lead SMILES: {smiles!r}")
    return mol


def strip_stereo(smiles: str) -> str:
    """``smiles`` with all stereochemistry removed. Identical under the reward's FP."""
    from rdkit import Chem

    mol = _mol(smiles)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def neutralise(smiles: str) -> str:
    """``smiles`` with every formal charge removed. Stereochemistry is left alone.

    ``SetNoImplicit(False)`` lets RDKit re-derive the hydrogen count from the now-neutral
    valence; without it a ``[NH2+]`` keeps its explicit count and sanitization fails.
    Sanitization is checked rather than swallowed -- ``catchErrors=True`` returns a flag
    instead of raising, and a silently unsanitized molecule is the class of bug this
    whole module is about.
    """
    from rdkit import Chem

    mol = _mol(smiles)
    for atom in mol.GetAtoms():
        if atom.GetFormalCharge():
            atom.SetFormalCharge(0)
            atom.SetNumExplicitHs(0)
            atom.SetNoImplicit(False)
    mol.UpdatePropertyCache(strict=False)
    problems = Chem.SanitizeMol(mol, catchErrors=True)
    if problems != Chem.SanitizeFlags.SANITIZE_NONE:
        raise ValueError(f"Neutralising {smiles!r} produced an unsanitizable molecule: {problems}")
    return Chem.MolToSmiles(mol)


def benchmark_similarity(a: str, b: str) -> float:
    """Tanimoto between two SMILES under the fingerprint the benchmark scores with."""
    from rdkit import Chem, DataStructs

    fps = [Chem.AllChem.GetMorganFingerprintAsBitVect(_mol(s), FP_RADIUS, FP_BITS) for s in (a, b)]
    return float(DataStructs.TanimotoSimilarity(*fps))


def m2m_seed_for(lead: str, prior_path: str, sim_thr: float) -> dict:
    """Pick the SMILES to hand Mol2Mol for ``lead``.

    Returns a record meant to be written verbatim into the run directory: the real lead,
    the disposition, the tokens that forced it, what the model will actually be given,
    and that substitute's similarity to the real lead under the benchmark's own
    fingerprint.

    Raises ``UnspellableLead`` when no form the vocabulary accepts is similar enough to
    the lead to satisfy ``sim_thr`` -- running then would optimize toward a molecule the
    task does not score.
    """
    missing = m2m_missing_tokens(prior_path, lead)
    if not missing:
        candidates = [(SEED_AS_IS, lead)]
    else:
        candidates = [
            (SEED_STEREO_STRIPPED, strip_stereo(lead)),
            (SEED_NEUTRALISED, neutralise(lead)),
            (SEED_NEUTRALISED_FLAT, strip_stereo(neutralise(lead))),
        ]

    for disposition, smiles in candidates:
        if m2m_missing_tokens(prior_path, smiles):
            continue
        similarity = 1.0 if disposition in FREE_DISPOSITIONS else benchmark_similarity(lead, smiles)
        if similarity < sim_thr:
            raise UnspellableLead(
                f"Mol2Mol cannot spell {lead!r} (missing {missing}); the nearest form it "
                f"can spell, {smiles!r}, is only {similarity:.4f} similar to the lead, "
                f"below this run's sim_thr={sim_thr}. Running would seed the model with a "
                f"molecule that does not itself satisfy the task."
            )
        return {
            "lead": lead,
            "disposition": disposition,
            "missing_tokens": missing,
            "seeded_with": smiles,
            "similarity_to_lead": similarity,
            "sim_thr": sim_thr,
            "prior": prior_path,
        }

    raise UnspellableLead(
        f"Mol2Mol cannot spell {lead!r}: tokens {missing} are absent from the vocabulary "
        f"at {prior_path!r} and neither stereo-stripping nor neutralising removes them. "
        f"The encoder would DELETE them and the run would look normal -- refusing."
    )
