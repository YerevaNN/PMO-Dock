"""The RNN lead validation grid: its axes, its inception-seed rule, its launcher guard.

Three things are pinned here, each of which has already gone wrong once in this repo or
would silently produce a meaningless number if it did.

1. ``lead/rnn_hparams.yaml`` must not acquire Mol2Mol's inert axes, and its index order
   must be the one its own comment table claims -- the launcher's ``--array`` indices are
   derived from that table by hand.
2. ``inception_seed_for`` must stereo-strip but never neutralise. Neutralising is a
   silent metric corruption: job 435135 measured Tanimoto(real, neutralised) as low as
   0.6571, so a neutralised seed trains the agent toward a molecule the benchmark does
   not score as the lead.
3. The launcher must refuse a generator/grid mismatch. Running the RNN against
   Mol2Mol's grid would sweep two inert axes and cost 6x for nothing, and it would not
   fail -- it would produce a full, plausible, meaningless table.
"""

from __future__ import annotations

import itertools
import os
import subprocess
import sys

import pytest
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from reinvent4.inception_seed import (  # noqa: E402
    SEED_AS_IS,
    SEED_OMITTED,
    SEED_STEREO_STRIPPED,
    inception_seed_for,
    strip_stereo,
)
from reinvent4.runner_common import extract_hparam_combinations  # noqa: E402

GRID = os.path.join(REPO, "reinvent4", "lead", "rnn_hparams.yaml")
LAUNCHER = os.path.join(REPO, "reinvent4", "slurm", "lead_sweep_array.slurm")


# --------------------------------------------------------------------------- the grid


def _pairs():
    with open(GRID, encoding="utf-8") as fh:
        return extract_hparam_combinations(yaml.safe_load(fh))


def test_the_grid_sweeps_only_axes_the_rnn_actually_reads():
    """`temperature` and `distance_threshold` are gated on TRANSFORMERS upstream.

    setup_sampler.py:62 applies `temperature` only for transformer priors, and
    `.reinvent` is an RNN. Including either would multiply the grid by 6 and measure
    nothing at all -- the runs would differ only by their seed.
    """
    paths = {p for p, _ in _pairs()}
    assert "parameters.temperature" not in paths
    assert "parameters.distance_threshold" not in paths
    assert paths == {"learning_strategy.sigma", "parameters.batch_size"}


def test_the_grid_is_twelve_combinations_in_the_documented_order():
    """The launcher's --array indices come from the comment table in the yaml."""
    pairs = _pairs()
    combos = list(itertools.product(*[v for _, v in pairs]))
    assert len(combos) == 12, "the cost note in the yaml assumes exactly 12"
    # index = sigma_index * 4 + batch_index
    assert combos[0] == (128, 8)
    assert combos[2] == (128, 32), "index 2 is the frozen hit/spec row and the screen corner"
    assert combos[3] == (128, 64)
    assert combos[11] == (512, 64)


def test_batch_size_reaches_below_the_hit_and_spec_range():
    """The whole point of this grid. Budget 1000 / batch 64 is ~16 gradient steps.

    The RNN pilot (job 427588, re-derived as 432679) did not move the mean similarity at
    all over ~31 steps. Step count is the only axis in this grid that addresses that, so
    if the low end ever disappears the grid stops asking its own question.
    """
    batches = dict(_pairs())["parameters.batch_size"]
    assert min(batches) <= 8
    assert {32, 64} <= set(batches), "the sanctioned hit/spec range must still be inside"


def test_sigma_matches_the_hit_and_spec_grids():
    """Lead is selected over the same sigma space as the other two families."""
    assert dict(_pairs())["learning_strategy.sigma"] == [128, 256, 512]


# ----------------------------------------------------------------- the inception rule


class _FakeTokenizer:
    """Tokenizes by single characters plus the bracket atoms that matter here."""

    def tokenize(self, smiles):
        out, i = [], 0
        while i < len(smiles):
            if smiles[i] == "[":
                j = smiles.index("]", i)
                out.append(smiles[i : j + 1])
                i = j + 1
            else:
                out.append(smiles[i])
                i += 1
        return out


@pytest.fixture
def prior(monkeypatch):
    """A 'prior' whose vocabulary mimics .reinvent: no stereo, no exotic charge.

    The real check needs a 40 MB torch checkpoint and the reinvent env; the rule being
    tested is pure string logic, so the vocabulary is stubbed and the real prior is
    exercised by reinvent4/tools/lead_vocab_feasibility.py under SLURM instead.
    """
    vocab = set("CNOScnos=#()123456-") | {"[nH]", "[N+]", "[O-]"}
    monkeypatch.setattr(
        "reinvent4.inception_seed._prior_blob",
        lambda path: (_FakeTokenizer(), vocab),
    )
    return "unused.prior"


def test_a_representable_lead_is_passed_through_untouched(prior):
    smiles, how, missing = inception_seed_for("CCO", prior)
    assert (smiles, how, missing) == ("CCO", SEED_AS_IS, [])


def test_a_stereocentre_is_stripped_rather_than_refused(prior):
    """Free by the benchmark's own measure: the reward FP has useChirality=False."""
    smiles, how, missing = inception_seed_for("C[C@H](N)CO", prior)
    assert how == SEED_STEREO_STRIPPED
    assert missing == ["[C@H]"]
    assert smiles == strip_stereo("C[C@H](N)CO")
    assert "@" not in smiles


def test_a_charged_lead_is_omitted_and_never_neutralised(prior):
    """The whole safety argument of inception_seed.py.

    Neutralising would hand inception a molecule measured at 0.6571-0.8472 Tanimoto to
    the real lead (job 435135) while the run still looked seeded. Omission is visible;
    a wrong seed is not.
    """
    smiles, how, missing = inception_seed_for("CC[NH2+]C", prior)
    assert how == SEED_OMITTED
    assert smiles is None
    assert "[NH2+]" in missing


def test_omission_requires_that_stripping_stereo_was_tried_first(prior):
    """A lead with BOTH a stereocentre and a charge is omitted, not half-repaired."""
    smiles, how, missing = inception_seed_for("C[C@H]([NH2+]C)CO", prior)
    assert how == SEED_OMITTED
    assert smiles is None
    assert set(missing) >= {"[C@H]", "[NH2+]"}


def test_stripping_stereo_does_not_change_the_benchmarks_similarity():
    """Morgan(2, 2048) with RDKit's default useChirality=False ignores stereo.

    This is the claim that makes step 2 of the rule 'free'. If a future RDKit or a
    change to comp_pmodock.py made the fingerprint chirality-aware, the rule would
    silently start seeding inception with a molecule that is NOT the lead.
    """
    rdkit = pytest.importorskip("rdkit")
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem

    real = "C[C@H](N)c1ccccc1"
    flat = strip_stereo(real)
    assert real != flat
    fp = lambda s: AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048)
    assert DataStructs.TanimotoSimilarity(fp(real), fp(flat)) == 1.0
    del rdkit


# ------------------------------------------------------------------- the launcher guard


GUARD_START = 'GENERATOR="${GENERATOR:-mol2mol}"'
GUARD_END = "not a sanctioned pairing"


def _guard_source() -> str:
    """The launcher's OWN guard code, cut out of the launcher.

    Extracted rather than copied, so the test cannot pass against a guard that has since
    been changed in the file, and rather than executed in place, because running the
    launcher past its guards starts a real docking oracle -- a unit test must not do
    that on whatever node it lands on.
    """
    text = open(LAUNCHER, encoding="utf-8").read()
    begin = text.index(GUARD_START)
    end = text.index("esac", text.index(GUARD_END)) + len("esac")
    return text[begin:end]


def _launch(**env):
    """Run the extracted guard with the given environment."""
    e = dict(os.environ)
    e.update(env)
    return subprocess.run(
        ["bash", "-c", "set -euo pipefail\n" + _guard_source() + "\necho GUARD_PASSED"],
        cwd=REPO,
        env=e,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_the_extracted_guard_is_really_the_launchers():
    """If the markers stop matching, every test below would vacuously pass."""
    src = _guard_source()
    assert "GENERATOR must be" in src
    assert "not a sanctioned pairing" in src
    assert src.count("esac") == 2


def test_an_unknown_generator_is_refused():
    r = _launch(GENERATOR="transformer", GRID="lead/rnn_hparams.yaml")
    assert r.returncode == 2
    assert "GENERATOR must be" in r.stderr


def test_the_rnn_against_mol2mols_grid_is_refused():
    """The expensive silent failure: 6x the cost, two inert axes, a plausible table."""
    r = _launch(GENERATOR="reinvent", GRID="lead/hparams.yaml")
    assert r.returncode == 2
    assert "not a sanctioned pairing" in r.stderr


def test_mol2mol_against_the_rnn_grid_is_refused():
    r = _launch(GENERATOR="mol2mol", GRID="lead/rnn_hparams.yaml")
    assert r.returncode == 2
    assert "not a sanctioned pairing" in r.stderr


def test_the_mechanism_screens_grid_is_still_allowed():
    """lead/screen_hparams.yaml is the warm-up mechanism screen and predates this guard."""
    r = _launch(GENERATOR="mol2mol", GRID="lead/screen_hparams.yaml")
    assert r.returncode == 0, r.stderr
    assert "GUARD_PASSED" in r.stdout


@pytest.mark.parametrize(
    "generator,grid",
    [("reinvent", "lead/rnn_hparams.yaml"), ("mol2mol", "lead/hparams.yaml")],
)
def test_the_two_sanctioned_pairings_pass(generator, grid):
    r = _launch(GENERATOR=generator, GRID=grid)
    assert r.returncode == 0, r.stderr
    assert "GUARD_PASSED" in r.stdout
