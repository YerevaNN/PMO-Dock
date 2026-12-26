"""
Local DockingOracle implementation (qvina02 subprocess + OpenBabel 3D).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import cache
import logging
import multiprocessing
import os
import shutil
import subprocess
import tempfile
import threading
import time
from shutil import rmtree

import numpy as np

# OpenBabel is imported lazily in DockingOracle.docking(). It is only needed to actually
# run a dock, but this module also exports the receptor constants and predicates
# (ANTITARGET_RECEPTORS, is_antitarget_receptor, default_exhaustiveness, ...) that clients
# driving docking over HTTP need without a local OpenBabel. A module-level import would
# make those unreachable in any env that has no OpenBabel, e.g. reinvent4/.


# Antitarget receptors: one predict() call runs multiple stochastic docks (see below).
ANTITARGET_RECEPTORS = frozenset({"7uyt", "5ut5", "7uyw", "4l00", "5khw"})
# Receptors that use higher QuickVina exhaustiveness (spec / antitarget tasks).
HIGH_EXHAUSTIVENESS_RECEPTORS = frozenset({"6nzp", *ANTITARGET_RECEPTORS})
DEFAULT_HIT_EXHAUSTIVENESS = 1
DEFAULT_SPEC_EXHAUSTIVENESS = 8
DEFAULT_ANTITARGET_DOCK_REPEATS = 3
DEFAULT_ANTITARGET_DOCK_AGG = "max"  # best affinity among repeats (nanmin on raw scores)

_FAIL_AFFINITY = 99.9
_FAIL_THRESHOLD = 99.0


def is_antitarget_receptor(target: str) -> bool:
    return target in ANTITARGET_RECEPTORS


def default_exhaustiveness(target: str) -> int:
    if target in HIGH_EXHAUSTIVENESS_RECEPTORS:
        return DEFAULT_SPEC_EXHAUSTIVENESS
    return DEFAULT_HIT_EXHAUSTIVENESS


def antitarget_dock_settings() -> tuple[int, str]:
    """(repeat_count, aggregation) for antitarget predict(); env overrides defaults."""
    repeats = int(os.environ.get("ANTITARGET_DOCK_REPEATS", str(DEFAULT_ANTITARGET_DOCK_REPEATS)))
    repeats = max(1, repeats)
    agg = os.environ.get("ANTITARGET_DOCK_AGG", DEFAULT_ANTITARGET_DOCK_AGG)
    return repeats, agg


def _aggregate_antitarget_affinities(runs: list[list[float]], agg: str) -> list[float]:
    arr = np.asarray(runs, dtype=np.float64)
    fail = arr >= _FAIL_THRESHOLD
    masked = np.where(fail, np.nan, arr)
    agg = (agg or "max").strip().lower()
    if agg == "mean":
        per = np.nanmean(masked, axis=0)
    else:
        per = np.nanmin(masked, axis=0)
    all_fail = np.all(fail, axis=0)
    per = np.where(np.isnan(per) | all_fail, _FAIL_AFFINITY, per)
    return per.tolist()


# --- 3D geometry backend ----------------------------------------------------------
#
# `gen_3d` is the oracle's only unseeded stage, and it was the reason the oracle did not
# reproduce at a fixed seed (job 500325: 11/16 molecules disagreed between two identical
# parp1 runs, up to 1.5 kcal/mol). Job 500350 isolated it: with the .mol held fixed,
# qvina02 at `--seed 0` reproduced exactly, 0/16 moved on both parp1 (exhaustiveness 1)
# and 6nzp (exhaustiveness 8, --cpu 2).
#
# Open Babel offers no way out. On the installed build (3.1.0, genmol env) every
# `--gen3D` speed setting that it ACCEPTS still runs the stochastic conformer search --
# `medium`/`better`/`best`/`dist` all gave 3/16 or fewer bit-identical repeats -- and the
# two that would skip the search, `fast` and `fastest`, are silently IGNORED: obabel
# drops the whole --gen3D, emits a hydrogen-less all-zero-coordinate file, and exits 0.
# The Python API is no better: `pybel.make3D` and a bare `OBBuilder.Build` both differ
# across processes. Open Babel seeds its RNG from the clock and exposes no seed.
#
# RDKit's ETKDGv3 at a fixed `randomSeed` IS reproducible across processes, and RDKit is
# already a dependency of this repo. That is the deterministic backend.
#
# DEFAULT IS `obabel`, deliberately. Every number this benchmark has ever produced -- in
# saturn/, genmol/, genetic_gfn/, genetic_chemllama/ and reinvent4/ -- came through Open
# Babel geometry. Switching the default would silently rebase all of them at once, so it
# is an explicit opt-in. See reports/2026-12-05-oracle-determinism/.
DEFAULT_GEN3D_BACKEND = "obabel"
_VALID_GEN3D_BACKENDS = frozenset({"obabel", "rdkit"})


def gen3d_backend() -> str:
    """Which 3D-geometry generator `gen_3d` uses: DOCKING_GEN3D_BACKEND, default obabel."""
    backend = os.environ.get("DOCKING_GEN3D_BACKEND", DEFAULT_GEN3D_BACKEND).strip().lower()
    if backend not in _VALID_GEN3D_BACKENDS:
        raise ValueError(
            f"DOCKING_GEN3D_BACKEND={backend!r} is not one of {sorted(_VALID_GEN3D_BACKENDS)}"
        )
    return backend


def _obabel_executable() -> str:
    for key in ("OBABEL_CMD", "OBABEL"):
        p = os.environ.get(key)
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    w = shutil.which("obabel")
    return w if w else "obabel"


def _get_grids_dir():
    env = os.environ.get("DOCKING_GRIDS_DIR")
    if env:
        return os.path.abspath(env)
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docking_grids")
    if os.path.isdir(here):
        return here
    project_root = os.environ.get("PROJECT_ROOT")
    if project_root:
        legacy = os.path.join(project_root, "docking_oracle", "docking_grids")
        if os.path.isdir(legacy):
            return legacy
    return here


TARGET_BOX = {
    "fa7": {"center": (10.131, 41.879, 32.097), "size": (20.673, 20.198, 21.362)},
    "parp1": {"center": (26.413, 11.282, 27.238), "size": (18.521, 17.479, 19.995)},
    "5ht1b": {"center": (-26.602, 5.277, 17.898), "size": (22.5, 22.5, 22.5)},
    "jak2": {"center": (114.758, 65.496, 11.345), "size": (19.033, 17.929, 20.283)},
    "braf": {"center": (84.194, 6.949, -7.081), "size": (22.032, 19.211, 14.106)},
    "5ut5": {"center": (-8.5, 12.0, 22.0), "size": (18.0, 20.0, 18.0)},
    "6nzp": {"center": (13.0, -5.4, 27.3), "size": (20.0, 22.0, 18.0)},
    "7uyt": {"center": (6.1, 8.6, -19.3), "size": (22.0, 22.0, 22.0)},
    "7uyw": {"center": (15.7, 9.5, 5.5), "size": (20.0, 24.0, 20.0)},
    "4l00": {"center": (0.6, 36.0, 39.0), "size": (22.0, 18.0, 20.0)},
    "5khw": {"center": (44.5, -14.5, 3.9), "size": (22.0, 20.0, 20.0)},
}


def _allocated_cpus() -> int:
    """CPUs this process may actually run on.

    multiprocessing.cpu_count() reports the whole machine, which on a shared
    research / research_cpu node is up to 224 regardless of what SLURM
    allocated -- so an 8-CPU job would size its semaphore for 224. SLURM
    allocates via cpuset, which sched_getaffinity does see.
    """
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, multiprocessing.cpu_count())


def _default_max_concurrent(num_cpu_dock: int) -> int:
    """Semaphore size when MAX_CONCURRENT_DOCKING is not set.

    1.5x allocated cores, not 0.9x. QuickVina at --cpu 1 spends enough time
    off CPU (gen_3d handoff, file I/O, process teardown) that keeping more
    docks in flight than there are cores still pays: throughput measured flat
    from ~1.3x to ~2.5x node demand, and on a 96-CPU oracle service 1.5x beat
    1.0x by 23% at five clients with no loss at ten.

    Split out of _init_semaphore so the sizing rule can be tested without
    constructing a DockingOracle (which needs grids and a real target).
    """
    return max(1, int(_allocated_cpus() / num_cpu_dock * 1.5))


@cache
def quickvina_predictor(target, exhaustiveness=None):
    return DockingOracle(target, exhaustiveness=exhaustiveness)


class DockingOracle:
    _docking_semaphore = None
    _max_concurrent_docking = None
    _semaphore_lock = threading.Lock()

    def __init__(self, target, exhaustiveness=None):
        if target not in TARGET_BOX:
            raise ValueError(f"Unsupported target '{target}'")
        box = TARGET_BOX[target]
        self.target = target
        self.box_center = box["center"]
        self.box_size = box["size"]
        grids_dir = _get_grids_dir()
        self.vina_program = os.path.join(grids_dir, "qvina02")
        self.receptor_file = os.path.join(grids_dir, f"{target}.pdbqt")
        if exhaustiveness is not None:
            self.exhaustiveness = exhaustiveness
        else:
            self.exhaustiveness = default_exhaustiveness(target)
        # Deliberately still 2, unlike the Even-More-PMO oracle this concurrency
        # work was ported from, where the default moved to 1. That change was
        # justified there by "every launcher already exports 1" plus a
        # determinism probe showing qvina02 races at --cpu > 1. Neither holds
        # here: no launcher in this repo exports NUM_CPU_DOCK, there is no such
        # probe, and this repo's spec / antitarget targets dock at
        # exhaustiveness 8 where --cpu 2 is what every existing number was
        # produced under. Moving it is a change to what the oracle does, not a
        # concurrency tuning, so it is left for its own decision.
        self.num_cpu_dock = int(os.environ.get("NUM_CPU_DOCK", 2))
        self._init_semaphore()
        self.num_modes = 10
        self.timeout_gen3d = 30
        self.timeout_dock = 100
        self.temp_dir = self._make_temp_dir()

    def _init_semaphore(self):
        max_dock = os.environ.get("MAX_CONCURRENT_DOCKING")
        if max_dock is not None:
            max_dock = int(max_dock)
        else:
            max_dock = _default_max_concurrent(self.num_cpu_dock)
        with DockingOracle._semaphore_lock:
            if DockingOracle._docking_semaphore is None:
                DockingOracle._docking_semaphore = threading.Semaphore(max_dock)
                DockingOracle._max_concurrent_docking = max_dock
                if logging.getLogger().handlers:
                    logging.info(
                        "DockingOracle: max_concurrent_docking=%s (semaphore), %s CPUs per call",
                        max_dock,
                        self.num_cpu_dock,
                    )

    def _make_temp_dir(self):
        """Scratch for this oracle's ligand/dock files.

        `DOCKING_TMP_DIR` wins; otherwise scratch goes under `OUT_DIR`, beside the run's
        own results, which is what every launcher in this repo arranges.

        CORRECTED 2026-12-09. This used to read `os.environ.get("OUT_DIR", "/tmp")` and
        then build `<base>/tmp/<timestamp>/tmp<i>`. With OUT_DIR unset that is a FIXED
        path, `/tmp/tmp`, under a world-writable root -- so the first user on a node to
        create it owns it and every other user gets EACCES for as long as the node lives.
        That is what happened to job 432161 on gpu08: all eleven receptors failed to
        initialize with "[Errno 13] Permission denied: '/tmp/tmp/...'".

        Two things are fixed here. Without OUT_DIR we now use `tempfile.mkdtemp`, which
        creates a uniquely-named 0700 directory and cannot be squatted. With OUT_DIR set
        -- every launcher, so the common path is unchanged -- a failure to create the
        directory now raises an error that names the three variables that control it,
        instead of surfacing as a bare PermissionError on a path the caller never chose.
        """
        base = os.environ.get("DOCKING_TMP_DIR")
        if base:
            os.makedirs(base, exist_ok=True)
            return base

        out = os.environ.get("OUT_DIR")
        if not out:
            # NOT a fixed path under a shared root. See the note above.
            return tempfile.mkdtemp(prefix="pmo-dock-")

        t = time.time()
        i = 0
        while True:
            tmp = os.path.join(out, "tmp", f"{t:.4f}", f"tmp{i}")
            if not os.path.exists(tmp):
                try:
                    os.makedirs(tmp, exist_ok=True)
                except OSError as exc:
                    raise RuntimeError(
                        f"docking scratch could not be created at {tmp!r}: {exc}. "
                        f"It is built from OUT_DIR={out!r}; set OUT_DIR to a writable "
                        f"directory, or set DOCKING_TMP_DIR to override the location "
                        f"entirely. With neither set, a private temporary directory is "
                        f"used instead."
                    ) from exc
                return tmp
            i += 1

    def gen_3d(self, smi, ligand_mol_file, seed: int = 0):
        """Write a 3D .mol for `smi`. `seed` is honoured only by the rdkit backend;
        Open Babel has no seed to give it (see DEFAULT_GEN3D_BACKEND above)."""
        if gen3d_backend() == "rdkit":
            return self._gen_3d_rdkit(smi, ligand_mol_file, seed)
        obabel = _obabel_executable()
        argv = [obabel, f"-:{smi}", "--gen3D", "-O", ligand_mol_file]
        process = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            close_fds=True,
        )
        try:
            out, _ = process.communicate(timeout=self.timeout_gen3d)
            rc = process.returncode
            if rc != 0:
                raise RuntimeError(f"obabel failed (rc={rc}): {out.strip()[:400]}")
            if not os.path.exists(ligand_mol_file) or os.path.getsize(ligand_mol_file) == 0:
                raise RuntimeError(
                    f"obabel produced no mol file: {ligand_mol_file} (out={out.strip()[:400]})"
                )
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            if process.stdout:
                process.stdout.close()
            if process.stderr and process.stderr != process.stdout:
                process.stderr.close()

    def _gen_3d_rdkit(self, smi, ligand_mol_file, seed: int = 0):
        """ETKDGv3 at a fixed seed, then an MMFF94 minimisation.

        Reproducible across processes, which is the whole point. There is deliberately
        NO fallback to Open Babel when this fails: a silent fallback would make a run
        look reproducible while a handful of molecules quietly were not, which is worse
        than the failure. A molecule that cannot be embedded raises, and the caller
        scores it `_FAIL_AFFINITY` exactly as it does an obabel failure.

        One asymmetry with the obabel path: `self.timeout_gen3d` does not apply here.
        It is a subprocess timeout, and this runs in-process, where there is nothing
        safe to kill. ETKDG's own iteration limit is the only bound, so a pathologically
        large molecule can take longer than 30 s. Not seen on anything this benchmark
        generates; recorded because it is a real difference.
        """
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise RuntimeError(f"rdkit could not parse SMILES: {smi[:120]}")
        mol = Chem.AddHs(mol)

        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        if AllChem.EmbedMolecule(mol, params) != 0:
            # Retry from random starting coordinates -- still seeded, so still
            # reproducible. This rescues the strained cages ETKDG's distance-geometry
            # start cannot place.
            params = AllChem.ETKDGv3()
            params.randomSeed = seed
            params.useRandomCoords = True
            if AllChem.EmbedMolecule(mol, params) != 0:
                raise RuntimeError(f"rdkit could not embed 3D coords: {smi[:120]}")

        # Minimisation is a deterministic gradient descent either way. MMFF94 has no
        # parameters for some elements; UFF covers everything RDKit can read.
        try:
            if AllChem.MMFFHasAllMoleculeParams(mol):
                AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
            else:
                AllChem.UFFOptimizeMolecule(mol, maxIters=500)
        except Exception as e:  # a failed minimisation still leaves a usable embedding
            logging.debug("rdkit minimisation failed for %s: %s", smi[:60], str(e)[:120])

        Chem.MolToMolFile(mol, ligand_mol_file)
        if not os.path.exists(ligand_mol_file) or os.path.getsize(ligand_mol_file) == 0:
            raise RuntimeError(f"rdkit produced no mol file: {ligand_mol_file}")

    def docking(
        self,
        receptor_file,
        ligand_mol_file,
        ligand_pdbqt_file,
        docking_pdbqt_file,
        seed: int = 0,
        docking_semaphore=None,
    ):
        if docking_semaphore is not None:
            docking_semaphore.acquire()
        try:
            from openbabel import pybel

            ms = list(pybel.readfile("mol", ligand_mol_file))
            m = ms[0]
            m.write("pdbqt", ligand_pdbqt_file, overwrite=True)
            run_line = (
                f"{self.vina_program} --receptor {receptor_file} --ligand {ligand_pdbqt_file} --out {docking_pdbqt_file}"
                f" --center_x {self.box_center[0]} --center_y {self.box_center[1]} --center_z {self.box_center[2]}"
                f" --size_x {self.box_size[0]} --size_y {self.box_size[1]} --size_z {self.box_size[2]}"
                f" --cpu {self.num_cpu_dock} --num_modes {self.num_modes} --exhaustiveness {self.exhaustiveness}"
                f" --seed {seed}"
            )
            process = subprocess.Popen(
                run_line.split(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                close_fds=True,
            )
            try:
                result, _ = process.communicate(timeout=self.timeout_dock)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                if process.stdout:
                    process.stdout.close()
                if process.stderr and process.stderr != process.stdout:
                    process.stderr.close()
            result_lines = result.split("\n")
            check_result = False
            affinity_list = []
            for line in result_lines:
                if line.startswith("-----+"):
                    check_result = True
                    continue
                if not check_result:
                    continue
                if line.startswith("Writing output") or line.startswith("Refine time"):
                    break
                lis = line.strip().split()
                if not (lis and lis[0].isdigit()):
                    break
                affinity_list.append(float(lis[1]))
            return affinity_list
        finally:
            if docking_semaphore is not None:
                docking_semaphore.release()

    def _process_single_molecule(self, idx_smi_tuple, seed: int = 0):
        idx, smi = idx_smi_tuple
        sem = DockingOracle._docking_semaphore
        tid = threading.current_thread().ident
        ligand_mol = f"{self.temp_dir}/ligand_{tid}_{idx}.mol"
        ligand_pdbqt = f"{self.temp_dir}/ligand_{tid}_{idx}.pdbqt"
        dock_pdbqt = f"{self.temp_dir}/dock_{tid}_{idx}.pdbqt"
        try:
            self.gen_3d(smi, ligand_mol, seed=seed)
        except Exception as e:
            logging.warning("gen_3d error for molecule %s: %s", idx, str(e)[:200])
            self._cleanup([ligand_mol, ligand_pdbqt, dock_pdbqt])
            return (idx, _FAIL_AFFINITY)
        try:
            aff_list = self.docking(
                self.receptor_file,
                ligand_mol,
                ligand_pdbqt,
                dock_pdbqt,
                seed=seed,
                docking_semaphore=sem,
            )
            affinity = aff_list[0] if aff_list else _FAIL_AFFINITY
        except Exception as e:
            logging.warning("docking error for molecule %s: %s", idx, str(e)[:200])
            affinity = _FAIL_AFFINITY
        finally:
            self._cleanup([ligand_mol, ligand_pdbqt, dock_pdbqt])
        return (idx, affinity)

    def _predict_single_seed(self, smiles_list, seed: int = 0):
        if not smiles_list:
            return []
        sem = DockingOracle._docking_semaphore
        max_workers = min(len(smiles_list), 200) if sem else 1
        indexed = list(enumerate(smiles_list))
        results = {}
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self._process_single_molecule, x, seed): x[0] for x in indexed
            }
            for future in as_completed(futures):
                try:
                    idx, aff = future.result()
                    results[idx] = aff
                except Exception as e:
                    idx = futures[future]
                    logging.error("Unexpected error for molecule %s: %s", idx, e)
                    results[idx] = _FAIL_AFFINITY
        return [results[i] for i in range(len(smiles_list))]

    def predict(self, smiles_list, seed: int = 0):
        if not smiles_list:
            return []
        if is_antitarget_receptor(self.target):
            return self._predict_antitarget(smiles_list, seed)
        return self._predict_single_seed(smiles_list, seed)

    def _predict_antitarget(self, smiles_list, base_seed: int):
        """Run antitarget docking with distinct random seeds; callers issue one predict()."""
        n_rep, agg = antitarget_dock_settings()
        if n_rep == 1:
            return self._predict_single_seed(smiles_list, base_seed)
        seeds = [base_seed + k for k in range(n_rep)]
        logging.getLogger(__name__).debug(
            "Antitarget %s: %d dock(s) with seeds %s (exhaustiveness=%s, agg=%s)",
            self.target,
            n_rep,
            seeds,
            self.exhaustiveness,
            agg,
        )
        runs = [self._predict_single_seed(smiles_list, s) for s in seeds]
        return _aggregate_antitarget_affinities(runs, agg)

    def _cleanup(self, paths):
        for p in paths:
            try:
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass

    def __del__(self):
        if hasattr(self, "temp_dir") and os.path.exists(self.temp_dir):
            try:
                rmtree(self.temp_dir)
            except Exception:
                pass


# Legacy name used by Saturn / GenMol entrypoints.
DockingVina = DockingOracle

__all__ = [
    "ANTITARGET_RECEPTORS",
    "DEFAULT_ANTITARGET_DOCK_AGG",
    "DEFAULT_ANTITARGET_DOCK_REPEATS",
    "DEFAULT_GEN3D_BACKEND",
    "DEFAULT_HIT_EXHAUSTIVENESS",
    "DEFAULT_SPEC_EXHAUSTIVENESS",
    "TARGET_BOX",
    "DockingOracle",
    "DockingVina",
    "antitarget_dock_settings",
    "default_exhaustiveness",
    "gen3d_backend",
    "is_antitarget_receptor",
    "quickvina_predictor",
]
