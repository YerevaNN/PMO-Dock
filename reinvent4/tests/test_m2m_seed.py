"""Mol2Mol must never be handed a molecule it cannot spell.

Mol2Mol takes the lead as model INPUT. Its encoder,
`reinvent/models/transformer/core/vocabulary.py:82`, checks for an `unk_token`
attribute, and the shipped vocabularies have none -- so an out-of-vocabulary token is
DELETED from the sequence rather than replaced or rejected. The run then starts, spends
its whole budget and writes a complete `history.csv`, having optimized around a molecule
with an atom missing. Nothing in the logs says so.

Three of the fifteen lead seeds trip it (`[N@H+]`, `[NH2+]`, `[NH+]`), one of them a
held-out TEST task. Four things are pinned here, and the first two fail on the runner as
it stood before `reinvent4/m2m_seed.py` existed:

* every seed the runner writes survives encoding with no token dropped;
* the substitution is recorded, and the reward still scores the real lead;
* the repair ladder prefers the least invasive form that works;
* a substitute too far from the lead to satisfy the task is refused, not used.
"""

from __future__ import annotations

import json
import os

import pytest

from benchmark.actives_loader import lead_seed_smiles
from benchmark.splits import LEAD_SIM_THRESHOLD, LEAD_TEST_TASKS, LEAD_VALIDATION_TASKS
from reinvent4 import m2m_seed

ALL_LEAD_TASKS = list(LEAD_VALIDATION_TASKS) + list(LEAD_TEST_TASKS)
BUDGET = 1000
CONFIG = "reinvent4/configs/lead_m2m.json"

# Measured on job 449667: the only three lead seeds Mol2Mol's vocabulary cannot spell.
TRUNCATED_SEEDS = {("5ht1b", 0): "[N@H+]", ("5ht1b", 1): "[NH2+]", ("5ht1b", 2): "[NH+]"}


def m2m_prior() -> str:
    """Path of the high-similarity prior, or skip if this box has no REINVENT4."""
    pytest.importorskip("torch")
    pytest.importorskip("rdkit")
    pytest.importorskip("reinvent")
    from reinvent4.reinvent_lead_runner import prior_path

    path = prior_path(".m2m_high")
    if not os.path.isfile(path):
        pytest.skip(f"Mol2Mol prior not on this machine: {path}")
    return path


def run_the_runner(tmp_path, monkeypatch, target: str, idx: int) -> dict:
    """Drive the real runner for one lead task and return the directory it wrote.

    End-to-end over `main()` on purpose: a test that rebuilt the config the way the
    runner does would pass while the runner was wrong.
    """
    from reinvent4 import reinvent_lead_runner

    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    monkeypatch.setenv("DOCKING_VINA_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(reinvent_lead_runner, "run_all", lambda jobs, max_workers=None: 0)
    monkeypatch.setattr(reinvent_lead_runner, "check_budget_spent", lambda path, budget: None)
    monkeypatch.setattr(
        "sys.argv",
        [
            "reinvent_lead_runner.py",
            "--config_file", CONFIG,
            "--generator", "mol2mol",
            "--oracle_name", target,
            "--start_mol_idx", str(idx),
            "--seeds", "0",
            "--max_oracle_calls", str(BUDGET),
        ],
    )
    reinvent_lead_runner.main()

    for root, _dirs, files in os.walk(tmp_path):
        if "config.json" in files:
            return root
    raise AssertionError("the runner wrote no config")


@pytest.mark.parametrize("target,idx", ALL_LEAD_TASKS)
def test_every_seed_the_runner_writes_encodes_whole(tmp_path, monkeypatch, target, idx):
    """THE regression. Before the fix the runner wrote the raw lead and three of these
    lost a token on the way into the model, silently."""
    prior = m2m_prior()
    import torch

    seed_dir = run_the_runner(tmp_path, monkeypatch, target, idx)
    with open(os.path.join(seed_dir, "seed.smi"), encoding="utf-8") as fh:
        written = fh.read().strip()

    assert m2m_seed.m2m_missing_tokens(prior, written) == []

    # Not just "every token is in the vocabulary" but the encoder's own verdict: the
    # exact call whose silent drop started this.
    vocabulary = torch.load(prior, map_location="cpu", weights_only=False)["vocabulary"]
    tokens = m2m_seed.m2m_tokenize(written)
    assert len(vocabulary.encode(tokens)) == len(tokens)


@pytest.mark.parametrize("target,idx", sorted(TRUNCATED_SEEDS))
def test_the_raw_lead_really_is_truncated(tmp_path, monkeypatch, target, idx):
    """The assertion above is not vacuous: the lead itself still loses exactly one token,
    and loses it without complaint. If upstream ever gains an `unk_token` this fails and
    the whole repair should be revisited."""
    prior = m2m_prior()
    import torch

    lead = lead_seed_smiles(target, idx)
    assert m2m_seed.m2m_missing_tokens(prior, lead) == [TRUNCATED_SEEDS[(target, idx)]]

    vocabulary = torch.load(prior, map_location="cpu", weights_only=False)["vocabulary"]
    tokens = m2m_seed.m2m_tokenize(lead)
    assert len(vocabulary.encode(tokens)) == len(tokens) - 1
    assert getattr(vocabulary, "unk_token", None) is None


@pytest.mark.parametrize("target,idx", sorted(TRUNCATED_SEEDS))
def test_a_substituted_seed_is_recorded_and_does_not_move_the_reward(
    tmp_path, monkeypatch, target, idx
):
    """A run seeded with a substitute must say so, and must still be scored against the
    real lead -- otherwise the substitution would be a metric change in disguise."""
    m2m_prior()
    from reinvent4.reinvent_lead_runner import pmodock_params

    lead = lead_seed_smiles(target, idx)
    seed_dir = run_the_runner(tmp_path, monkeypatch, target, idx)

    with open(os.path.join(seed_dir, "m2m_seed.json"), encoding="utf-8") as fh:
        record = json.load(fh)
    assert record["lead"] == lead
    assert record["disposition"] != m2m_seed.SEED_AS_IS
    assert record["missing_tokens"] == [TRUNCATED_SEEDS[(target, idx)]]
    assert record["seeded_with"] != lead
    assert record["similarity_to_lead"] >= record["sim_thr"]

    with open(os.path.join(seed_dir, "config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    assert pmodock_params(cfg)["lead_smiles"] == lead
    # Including the warm-up stage, when one is configured: it climbs similarity to the
    # lead, and climbing toward the substitute instead would be the silent version of
    # this same bug one layer up.
    for stage in cfg["stage"]:
        for component in stage["scoring"]["component"]:
            for endpoint in next(iter(component.values()))["endpoint"]:
                assert endpoint["params"].get("lead_smiles", lead) == lead


@pytest.mark.parametrize("target,idx", ALL_LEAD_TASKS)
def test_stripping_stereo_is_free_under_the_benchmark_fingerprint(target, idx):
    """Why rung 2 of the ladder costs nothing: the reward fingerprints with
    `useChirality=False`, so a stereo-stripped lead IS the lead by the benchmark's own
    measure. Asserted on every seed rather than argued from the RDKit default."""
    pytest.importorskip("rdkit")
    lead = lead_seed_smiles(target, idx)
    assert m2m_seed.benchmark_similarity(lead, m2m_seed.strip_stereo(lead)) == 1.0


def test_the_ladder_takes_the_least_invasive_form_that_works(monkeypatch):
    """Stereo-stripping before neutralising. No real lead exercises this rung -- stripping
    `[N@H+]` gives `[NH+]`, equally absent -- so it is exercised with a vocabulary built
    for the purpose, against the real tokenizer."""
    pytest.importorskip("reinvent")
    pytest.importorskip("rdkit")
    lead = "C[C@H]([NH2+]C)c1ccccc1"

    flat = m2m_seed.strip_stereo(lead)
    spellable = frozenset(m2m_seed.m2m_tokenize(flat))
    assert "[C@H]" not in spellable and "[NH2+]" in spellable  # only stereo is missing
    monkeypatch.setattr(m2m_seed, "m2m_vocabulary", lambda _path: spellable)

    record = m2m_seed.m2m_seed_for(lead, "/not/read", LEAD_SIM_THRESHOLD)
    assert record["disposition"] == m2m_seed.SEED_STEREO_STRIPPED
    assert record["seeded_with"] == flat
    assert record["similarity_to_lead"] == 1.0


def test_a_substitute_below_the_floor_is_refused_not_used():
    """The policy line. A neutralised seed is a real molecule and a legitimate starting
    point only while it still satisfies the task's own similarity constraint; below that
    it is a different task, and the run must not start. 5ht1b mol 1 neutralises to 0.6571
    (job 451725), so it is accepted at the task's 0.6 and refused at 0.9."""
    prior = m2m_prior()
    lead = lead_seed_smiles("5ht1b", 1)

    accepted = m2m_seed.m2m_seed_for(lead, prior, 0.6)
    assert accepted["disposition"] == m2m_seed.SEED_NEUTRALISED
    assert 0.6 <= accepted["similarity_to_lead"] < 0.9

    with pytest.raises(m2m_seed.UnspellableLead, match="below this run's sim_thr"):
        m2m_seed.m2m_seed_for(lead, prior, 0.9)


def test_prior_keys_resolve_the_way_reinvent_resolves_them():
    """`.m2m_high` is `mol2mol_high_similarity.prior`, not `m2m_high.prior`. The old
    strip-the-dot rule was right for `.reinvent` -- the only key it was called with -- and
    wrong for all six Mol2Mol keys, so a check could have loaded a different checkpoint
    from the one the run loads."""
    pytest.importorskip("reinvent")
    from reinvent4.reinvent_lead_runner import prior_path

    assert os.path.basename(prior_path(".m2m_high")) == "mol2mol_high_similarity.prior"
    assert os.path.basename(prior_path(".m2m_medium")) == "mol2mol_medium_similarity.prior"
    assert os.path.basename(prior_path(".reinvent")) == "reinvent.prior"  # unchanged
    assert prior_path("/an/absolute/path.prior") == "/an/absolute/path.prior"


def test_the_fingerprint_is_the_one_the_benchmark_scores_with():
    """A third copy of radius/bits exists here so this module needs nothing from the
    plugin path; it must not drift from the two that do the scoring."""
    from reinvent_plugins.components.comp_lead_similarity import FP_BITS, FP_RADIUS

    assert (m2m_seed.FP_RADIUS, m2m_seed.FP_BITS) == (FP_RADIUS, FP_BITS)
