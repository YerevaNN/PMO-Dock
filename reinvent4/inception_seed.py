"""Choosing what, if anything, to put in Reinvent's inception memory for a lead task.

THE PROBLEM. ``--generator reinvent`` is the de-novo RNN. It takes no seed as model
input, so the lead molecule reaches it only through ``inception``'s experience-replay
memory. REINVENT4 tokenizes every inception SMILES against the prior's vocabulary and
**raises** when a token is missing (``inception.py:129`` -- it does not skip the entry).
The ``.reinvent`` prior has a 34-token vocabulary with no stereocentre tokens and no
charged-atom tokens beyond ``[N+] [N-] [O-] [S+] [n+] [nH]``.

Measured by ``reinvent4/tools/lead_vocab_feasibility.py`` (job 435135): 3 of the 6 lead
validation leads and 7 of the 9 held-out test leads tokenize as they stand. The rest
would crash the run outright. That is why the RNN pilot (job 427588) covered only three
validation tasks -- not by design, but because the other three could not start.

THE RULE IMPLEMENTED HERE, in order:

1. **As-is** when the lead tokenizes. Nothing is changed.

2. **Stereo-stripped** when removing stereochemistry is enough. This is FREE, and the
   word is used precisely: the reward's similarity is
   ``GetMorganFingerprintAsBitVect(mol, 2, 2048)`` (``comp_pmodock.py:188``) with RDKit's
   default ``useChirality=False``, so stereochemistry sets no bit. Job 435135 measured
   ``Tanimoto(real, stereo-stripped) = 1.0000`` for every refused lead in both splits.
   By the benchmark's own metric the stripped molecule IS the lead.

3. **Omitted** when only neutralising would do it. Inception is skipped, the run proceeds,
   and the lead reaches the agent through the reward alone. Two alternatives were
   rejected:

   * *Neutralise anyway.* Formal charge changes Morgan invariants, so this is NOT free:
     job 435135 measured ``Tanimoto(real, neutralised)`` at 0.8472, 0.7931 and 0.6571 for
     the three charged leads. Seeding the memory with a 0.657-similar molecule would
     train the agent toward something the benchmark does not score as the lead, while
     the run still reported itself as seeded. That is a silent metric corruption, which
     is worse than no seed at all.
   * *Let it crash.* This is the status quo, and it is why 2 of 6 validation tasks and
     1 of 9 test tasks have no number. A missing row is not a conservative choice; it
     removes exactly the tasks the RNN finds hardest and would bias the lead row upward.

   The omission is recorded per run (see ``reinvent_lead_runner.py``), so no run can
   claim to be inception-seeded when it was not.

WHAT THIS DOES NOT DO. It does not touch ``lead_smiles`` in the scoring component. The
reward always measures similarity against the real lead, stereochemistry, charge and all.
Only the inception memory's copy is ever substituted.
"""

from __future__ import annotations

import functools

# What happened to the inception seed, recorded in each run directory.
SEED_AS_IS = "as-is"
SEED_STEREO_STRIPPED = "stereo-stripped"
SEED_OMITTED = "omitted"


@functools.lru_cache(maxsize=4)
def _prior_blob(prior_path: str):
    """Tokenizer and vocabulary from a REINVENT prior checkpoint.

    Cached: the lead sweep assembles up to 216 configs in one process and the checkpoint
    is tens of megabytes.
    """
    import torch

    blob = torch.load(prior_path, map_location="cpu", weights_only=False)
    vocab = blob["vocabulary"]
    tokens = None
    for attr in ("tokens", "_tokens"):
        if hasattr(vocab, attr):
            got = getattr(vocab, attr)
            tokens = set(got() if callable(got) else got)
            break
    if tokens is None:
        tokens = set(vocab)
    return blob["tokenizer"], tokens


def missing_tokens(prior_path: str, smiles: str) -> list[str]:
    """Tokens in ``smiles`` that the prior's vocabulary does not contain."""
    tokenizer, vocabulary = _prior_blob(prior_path)
    return sorted({t for t in tokenizer.tokenize(smiles) if t not in vocabulary})


def strip_stereo(smiles: str) -> str:
    """``smiles`` with all stereochemistry removed. Identical under the reward's FP."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Unparsable lead SMILES: {smiles!r}")
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def canonical(smiles: str) -> str | None:
    """RDKit canonical SMILES, or None if it does not parse."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else Chem.MolToSmiles(mol)


def lead_forms(lead: str) -> set[str]:
    """Canonical SMILES that ARE the lead, for exclusion purposes.

    Both the lead and its stereo-stripped form, because a seeded run is seeded with
    whichever of the two the prior can spell and then resamples THAT from replay memory.
    Matching raw strings is not enough: a history stores REINVENT's canonical form, which
    need not be the string `actives_loader` hands out. Job 436060 is what happens when
    this is got wrong -- the lead counted as its own perfect match, in exactly the runs
    that have inception.

    Lives here rather than in a tool because three different tools now need the same
    answer and they must not each have their own.
    """
    out = set()
    for form in (lead, strip_stereo(lead)):
        c = canonical(form)
        if c:
            out.add(c)
    return out


def inception_seed_for(lead: str, prior_path: str) -> tuple[str | None, str, list[str]]:
    """Pick the inception seed for ``lead``.

    Returns ``(smiles_or_None, disposition, missing)``. ``smiles_or_None`` is ``None``
    exactly when the disposition is ``SEED_OMITTED``; ``missing`` is the token list that
    forced stripping or omission, and is empty for ``SEED_AS_IS``.
    """
    missing = missing_tokens(prior_path, lead)
    if not missing:
        return lead, SEED_AS_IS, []

    flat = strip_stereo(lead)
    if not missing_tokens(prior_path, flat):
        return flat, SEED_STEREO_STRIPPED, missing

    return None, SEED_OMITTED, missing
