"""The docking oracle's one unseeded stage, and the backend that pins it.

Background. The oracle did not reproduce at a fixed seed. Job 500325 ran 16 fixed
ligands through ``predict(seed=0)`` twice at identical settings and the two runs
disagreed on 11/16 molecules on parp1 and 6/16 on 6nzp, by a mean of ~0.15 and up to
1.5 kcal/mol. Job 500350 split that across the two candidate stages:

* ``obabel --gen3D`` -- three repeats on the same 16 SMILES gave bit-identical
  coordinates for only **3 of 16**, mean worst-atom displacement 6.5 A.
* qvina02 with the ``.mol`` held fixed and ``--seed 0`` -- **0 of 16** molecules moved
  across three repeats, on both parp1 (exhaustiveness 1) and 6nzp (exhaustiveness 8,
  ``--cpu 2``).

So ``gen_3d`` is the whole story, and Open Babel offers no way out: every ``--gen3D``
speed setting the installed 3.1.0 build *accepts* still runs the stochastic conformer
search, and the two that would skip it are silently ignored. RDKit's ETKDGv3 at a fixed
``randomSeed`` does reproduce, and is the ``rdkit`` backend.

Four things are pinned here, and the first matters most:

1. **The default backend is unchanged.** Every number this benchmark has ever produced
   came from Open Babel geometry, across all five methods. If a future edit flips the
   default, this test is what says so.
2. The backend is selected by ``DOCKING_GEN3D_BACKEND``, and a typo is refused rather
   than silently falling back to the stochastic path.
3. ``predict``'s seed reaches ``gen_3d``. Before this work it did not: ``gen_3d`` took
   no seed at all, so the geometry was unseeded no matter what the caller passed.
4. The two backends really do behave as claimed on the installed libraries -- rdkit
   reproducible, bare obabel not. These run the real tools and are skipped where they
   are absent; they are the guard against a library upgrade moving either one.

See reports/2026-12-05-oracle-determinism/.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile

import pytest

pytest.importorskip("numpy")

from benchmark.docking_oracle import docking as dk

# Flexible molecules on purpose: a conformer search needs rotatable bonds to vary over,
# so a rigid molecule would pass a reproducibility test by accident. All four are from
# the 16 that jobs 500325 and 500350 measured.
SMI = "CC(C)NCC(O)COc1cccc2ccccc12"  # propranolol, 6 rotatable bonds
FLEXIBLE = [
    SMI,
    "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",
    "CCN(CC)CCNC(=O)c1ccc(N)cc1",
    "Cc1ccc(cc1)S(=O)(=O)NC(=O)NCCCC",
]

REPEATS = 3


def _bare_oracle(**attrs):
    """A DockingOracle without ``__init__``.

    Constructing one for real needs grids, a receptor and a temp dir, none of which
    these tests exercise -- but the methods under test call each other through ``self``
    (``gen_3d`` dispatches to ``_gen_3d_rdkit``), so a plain stand-in object will not do.
    """
    oracle = object.__new__(dk.DockingOracle)
    oracle.timeout_gen3d = 30
    for k, v in attrs.items():
        setattr(oracle, k, v)
    return oracle


# --- 1. the default ---------------------------------------------------------


def test_default_backend_is_obabel(monkeypatch):
    """What every existing number was produced under.

    This is not a style assertion. The oracle is shared by saturn/, genmol/,
    genetic_gfn/, genetic_chemllama/ and reinvent4/ -- and by the HTTP service in
    oracle_app.py, which wraps the same class -- so a changed default silently rebases
    every method's numbers at once.
    """
    monkeypatch.delenv("DOCKING_GEN3D_BACKEND", raising=False)
    assert dk.DEFAULT_GEN3D_BACKEND == "obabel"
    assert dk.gen3d_backend() == "obabel"


@pytest.mark.parametrize("backend", ["obabel", "rdkit"])
def test_env_var_selects_the_backend(monkeypatch, backend):
    monkeypatch.setenv("DOCKING_GEN3D_BACKEND", backend)
    assert dk.gen3d_backend() == backend


def test_backend_is_case_insensitive_and_trimmed(monkeypatch):
    monkeypatch.setenv("DOCKING_GEN3D_BACKEND", "  RDKit ")
    assert dk.gen3d_backend() == "rdkit"


def test_unknown_backend_is_refused(monkeypatch):
    """A typo must not fall back to the stochastic path in silence -- that would look
    exactly like a reproducible run and not be one."""
    monkeypatch.setenv("DOCKING_GEN3D_BACKEND", "rdkti")
    with pytest.raises(ValueError, match="DOCKING_GEN3D_BACKEND"):
        dk.gen3d_backend()


# --- 2. the seed reaches the geometry step ----------------------------------


def test_predict_seed_reaches_gen_3d(monkeypatch, tmp_path):
    """``_process_single_molecule`` must hand its seed to ``gen_3d``.

    The original bug in one line: qvina02 got ``--seed``, the geometry step got nothing,
    so two runs at the same seed started from different structures.
    """
    seen = {}

    def fake_gen_3d(self, smi, path, seed=0):
        seen["seed"] = seed
        with open(path, "w") as fh:
            fh.write("stub\n")

    def fake_docking(self, *a, **kw):
        return [-7.5]

    monkeypatch.setattr(dk.DockingOracle, "gen_3d", fake_gen_3d)
    monkeypatch.setattr(dk.DockingOracle, "docking", fake_docking)

    oracle = _bare_oracle(temp_dir=str(tmp_path), receptor_file="receptor.pdbqt")
    idx, aff = dk.DockingOracle._process_single_molecule(oracle, (0, SMI), seed=4242)
    assert aff == -7.5
    assert seen["seed"] == 4242, "gen_3d was called without the caller's seed"


# --- 3. the backends behave as claimed on the installed libraries ------------


def _digest(mol_block: str) -> str:
    """Hash the geometry only. Lines 1-3 are the header, which carries a program stamp
    and in some writers a timestamp; the counts line down is the structure."""
    return hashlib.md5("".join(mol_block.splitlines(True)[3:]).encode()).hexdigest()


_OBABEL = shutil.which("obabel") or os.environ.get("OBABEL_CMD") or ""
_needs_obabel = pytest.mark.skipif(
    not _OBABEL, reason="no obabel on PATH; run under the genmol env"
)


@pytest.mark.parametrize("smi", FLEXIBLE)
def test_rdkit_backend_is_reproducible(monkeypatch, smi, tmp_path):
    """ETKDGv3 at a fixed seed, through the oracle's own code path.

    Separate ``gen_3d`` calls, not separate processes -- but RDKit's embedding RNG is
    seeded per call from ``randomSeed``, so this catches a dropped or ignored seed,
    which is the realistic regression.
    """
    pytest.importorskip("rdkit")
    monkeypatch.setenv("DOCKING_GEN3D_BACKEND", "rdkit")

    oracle = _bare_oracle()
    digests = set()
    for r in range(REPEATS):
        path = tmp_path / f"m{r}.mol"
        oracle.gen_3d(smi, str(path), seed=0)
        digests.add(_digest(path.read_text()))
    assert len(digests) == 1, f"rdkit backend is no longer reproducible for {smi}"


@pytest.mark.parametrize("smi", FLEXIBLE)
def test_rdkit_backend_honours_the_seed(monkeypatch, smi, tmp_path):
    """Different seeds must give different geometry.

    Without this, a backend that ignored its seed entirely and always returned one fixed
    conformer would pass every other test in this file.
    """
    pytest.importorskip("rdkit")
    monkeypatch.setenv("DOCKING_GEN3D_BACKEND", "rdkit")

    oracle = _bare_oracle()
    digests = set()
    for seed in (0, 1, 2):
        path = tmp_path / f"s{seed}.mol"
        oracle.gen_3d(smi, str(path), seed=seed)
        digests.add(_digest(path.read_text()))
    assert len(digests) > 1, f"rdkit backend ignores its seed for {smi}"


@_needs_obabel
def test_bare_obabel_is_not_reproducible(monkeypatch, tmp_path):
    """The bug itself, pinned so it cannot be quietly forgotten.

    Guarding the negative matters: if an Open Babel upgrade makes the default
    deterministic, this fails, and that is the signal that the whole workaround -- the
    backend switch, the report, the recommendation -- may no longer be needed.

    Asserted over the set, not per molecule: the default does land on the same conformer
    for some molecules by chance (job 500350 saw 3 of 16 repeat exactly), so a
    per-molecule assertion would be flaky.
    """
    monkeypatch.setenv("DOCKING_GEN3D_BACKEND", "obabel")

    oracle = _bare_oracle()
    varied = []
    for i, smi in enumerate(FLEXIBLE):
        digests = set()
        for r in range(REPEATS):
            path = tmp_path / f"o{i}_{r}.mol"
            oracle.gen_3d(smi, str(path), seed=0)
            digests.add(_digest(path.read_text()))
        if len(digests) > 1:
            varied.append(smi)
    assert varied, (
        "bare --gen3D now reproduces on all four molecules; the reason for the rdkit "
        "backend may have gone away"
    )


@_needs_obabel
@pytest.mark.parametrize("level", ["fast", "fastest"])
def test_obabel_still_ignores_the_speed_levels(level, tmp_path):
    """Why there is no cheap fix inside Open Babel, pinned.

    ``obabel --gen3D fast`` is not rejected by the 3.1.0 build in the genmol env: it
    drops the whole --gen3D, writes a hydrogen-less file with every atom at the origin,
    and exits 0. That file is bit-identical run to run, which made ``fast`` and
    ``fastest`` look perfectly reproducible and twice as fast in the first pass of this
    investigation. Both readings were artefacts of a molecule that was never built.

    If an upgrade starts honouring these, there may be a cheaper deterministic path than
    changing geometry generator, and this test failing is the invitation to go look.
    """
    path = tmp_path / "lvl.mol"
    subprocess.run(
        [_OBABEL, f"-:{SMI}", "--gen3D", level, "-O", str(path)],
        capture_output=True,
        timeout=120,
        check=True,
    )
    lines = path.read_text().splitlines()
    natoms = int(lines[3][0:3])
    coords = [line[0:30] for line in lines[4 : 4 + natoms]]
    all_at_origin = all(not any(float(c[i : i + 10]) for i in (0, 10, 20)) for c in coords)
    assert all_at_origin, (
        f"obabel now honours --gen3D {level}; a cheaper deterministic path may exist"
    )
