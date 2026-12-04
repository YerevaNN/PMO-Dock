"""Which stage of the docking oracle fails to reproduce at a fixed seed?

Job 500325 docked 16 fixed ligands with `seed=0` twice at identical settings and the two
runs disagreed on 11/16 molecules on parp1 and 6/16 on 6nzp (mean ~0.15, max 1.5
kcal/mol). `--cpu` was ruled out there -- the treatment effect sat entirely inside the
control noise -- and filename collisions were ruled out by construction (ligand files are
`ligand_{thread_id}_{idx}.mol` under a per-instance temp dir).

That leaves two candidate stages, and this probe separates them:

  gen3d  -- `DockingOracle.gen_3d` (docking.py:217) shells out to
            `obabel -:<SMILES> --gen3D -O ligand.mol` with NO seed. Open Babel's gen3D
            runs a stochastic conformer search, so each call may hand qvina02 a different
            starting geometry.
  dock   -- qvina02 itself, which DOES take `--seed` (docking.py:262). Hold the .mol
            fixed, dock it repeatedly at one seed, and see whether the score still moves.

A third stage, `levels`, surveys what `--gen3d <speed>` settings this Open Babel build
actually accepts and how reproducible and how fast each one is. Open Babel 3.1 documents
speed levels but the installed binary is what counts.

Usage (see benchmark/slurm/probe_oracle_determinism.slurm):

    python benchmark/tests/probe_oracle_determinism.py gen3d  [repeats]
    python benchmark/tests/probe_oracle_determinism.py levels [repeats]
    python benchmark/tests/probe_oracle_determinism.py dock   [repeats]
    DOCKING_GEN3D_BACKEND=rdkit \\
      python benchmark/tests/probe_oracle_determinism.py e2e    [repeats]

Molecule set is the same 16 as benchmark/tests/probe_num_cpu_dock.py, so magnitudes are
directly comparable with job 500325.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import subprocess
import sys
import tempfile
import time

TARGETS = ("parp1", "6nzp")

SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "CC(=O)Nc1ccc(O)cc1",
    "COc1cc2c(cc1OC)C(=O)C(C)CC2",
    "Clc1ccccc1C1=NCC(=O)Nc2ccc(Cl)cc12",
    "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O",
    "CN(C)CCCN1c2ccccc2Sc2ccc(Cl)cc21",
    "OC(=O)c1ccccc1O",
    "CCN(CC)CCNC(=O)c1ccc(N)cc1",
    "Cc1ccc(cc1)S(=O)(=O)NC(=O)NCCCC",
    "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",
    "Nc1nc(=O)n(cc1)C1OC(CO)C(O)C1",
    "CCOC(=O)c1ccccc1NC(=O)c1ccccc1",
    "O=C(Nc1ccccc1)Nc1ccccc1",
    "CC(C)NCC(O)COc1cccc2ccccc12",
]

SEED = 0

# Speed settings documented for Open Babel 3.1's gen3D op. "" is what the oracle uses
# today (bare --gen3D, i.e. the build's default). Whether the rest are accepted by THIS
# binary is exactly what the `levels` stage measures.
GEN3D_LEVELS = ["", "fastest", "fast", "medium", "better", "best", "dist"]


def obabel_cmd() -> str:
    for key in ("OBABEL_CMD", "OBABEL"):
        p = os.environ.get(key)
        if p and os.access(p, os.X_OK):
            return p
    return shutil.which("obabel") or "obabel"


def run_gen3d(smi: str, out_path: str, level: str = "") -> tuple[bool, float, str]:
    """Return (ok, seconds, message). `level` "" means the bare --gen3D the oracle uses."""
    argv = [obabel_cmd(), f"-:{smi}", "--gen3D"]
    if level:
        argv.append(level)
    argv += ["-O", out_path]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return False, time.perf_counter() - t0, "timeout"
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        return False, dt, f"rc={proc.returncode} {proc.stdout.strip()[:120]} {proc.stderr.strip()[:120]}"
    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        return False, dt, "empty output"
    return True, dt, ""


def is_real_geometry(coords: list[tuple[float, float, float]]) -> bool:
    """Did obabel actually generate 3D coordinates, or quietly decline to?

    This gate exists because the first run of this probe was WRONG without it.
    `obabel --gen3D fast` is not rejected by the 3.1.0 build in the genmol env -- it
    drops the whole --gen3D, writes a hydrogen-less file with every atom at the origin,
    and exits 0. That file is bit-identical run to run, so `fast` and `fastest` scored a
    perfect 16/16 "reproducible" and were faster than the default. Both readings were
    artefacts of a molecule that was never built. An all-origin file is not a geometry.
    """
    if not coords:
        return False
    return any(x or y or z for x, y, z in coords)


def mol_coords(path: str) -> list[tuple[float, float, float]]:
    """Atom block of a V2000 .mol: line 4 is the counts line, atoms follow."""
    with open(path) as fh:
        lines = fh.read().splitlines()
    if len(lines) < 4:
        return []
    try:
        natoms = int(lines[3][0:3])
    except ValueError:
        return []
    coords = []
    for line in lines[4 : 4 + natoms]:
        try:
            coords.append((float(line[0:10]), float(line[10:20]), float(line[20:30])))
        except ValueError:
            return []
    return coords


def max_displacement(a, b) -> float:
    """Largest per-atom coordinate distance. Atom ORDER is fixed by the SMILES, so this
    is a meaningful comparison without any alignment: we are asking whether obabel wrote
    the same file, not whether the two conformers are the same shape."""
    if len(a) != len(b) or not a:
        return float("nan")
    best = 0.0
    for (x1, y1, z1), (x2, y2, z2) in zip(a, b):
        d = ((x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2) ** 0.5
        best = max(best, d)
    return best


def stage_gen3d(repeats: int, levels: list[str]) -> int:
    # n_failed counts BOTH a non-zero exit and a silently-ignored option (see
    # is_real_geometry). mean_atoms is the tell for the latter: the default builds 40
    # atoms for propranolol, an ignored option 19.
    print(
        "level,n_smiles,n_identical,n_failed,mean_max_disp,max_max_disp,"
        "mean_sec_per_call,mean_atoms"
    )
    tmp = tempfile.mkdtemp(prefix="probe_gen3d_")
    try:
        for level in levels:
            identical = failed = 0
            natoms: list[int] = []
            disps: list[float] = []
            times: list[float] = []
            for i, smi in enumerate(SMILES):
                runs = []
                ok_all = True
                for r in range(repeats):
                    path = os.path.join(tmp, f"m{i}_{level or 'default'}_{r}.mol")
                    ok, dt, msg = run_gen3d(smi, path, level)
                    times.append(dt)
                    if not ok:
                        ok_all = False
                        print(f"# level={level or '(default)'} smi[{i}] FAILED: {msg}", file=sys.stderr)
                        break
                    coords = mol_coords(path)
                    if not is_real_geometry(coords):
                        ok_all = False
                        print(
                            f"# level={level or '(default)'} smi[{i}] IGNORED: obabel "
                            f"wrote {len(coords)} atoms with no coordinates",
                            file=sys.stderr,
                        )
                        break
                    runs.append(coords)
                if not ok_all:
                    failed += 1
                    continue
                natoms.append(len(runs[0]))
                worst = max(max_displacement(runs[0], r) for r in runs[1:])
                disps.append(worst)
                if worst == 0.0:
                    identical += 1
            n = len(disps)
            mean_d = sum(disps) / n if n else float("nan")
            max_d = max(disps) if n else float("nan")
            mean_t = sum(times) / len(times) if times else float("nan")
            print(
                f"{level or '(default)'},{len(SMILES)},{identical},{failed},"
                f"{mean_d:.4f},{max_d:.4f},{mean_t:.3f},"
                f"{(sum(natoms) / len(natoms)) if natoms else float('nan'):.1f}"
            )
            sys.stdout.flush()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


def stage_dock(repeats: int) -> int:
    """Hold the .mol fixed; dock it `repeats` times at one seed. If these agree, the
    geometry step is the whole story."""
    sys.path.insert(0, os.environ.get("PROJECT_ROOT", os.getcwd()))
    from benchmark.docking_oracle.docking import DockingOracle

    tmp = tempfile.mkdtemp(prefix="probe_dock_")
    print("target,idx,run,affinity")
    try:
        mols = []
        for i, smi in enumerate(SMILES):
            path = os.path.join(tmp, f"fixed_{i}.mol")
            ok, _, msg = run_gen3d(smi, path)
            if not ok:
                print(f"# smi[{i}] gen3d failed: {msg}", file=sys.stderr)
                continue
            mols.append((i, path))
        for target in TARGETS:
            oracle = DockingOracle(target)
            print(
                f"# {target}: exhaustiveness={oracle.exhaustiveness} "
                f"num_cpu_dock={oracle.num_cpu_dock} fixed_mol=yes repeats={repeats}",
                file=sys.stderr,
            )

            def one(job, target=target, oracle=oracle):
                i, path, r = job
                aff = oracle.docking(
                    oracle.receptor_file,
                    path,
                    os.path.join(tmp, f"lig_{target}_{i}_{r}.pdbqt"),
                    os.path.join(tmp, f"dock_{target}_{i}_{r}.pdbqt"),
                    seed=SEED,
                )
                return (i, r, aff[0] if aff else 99.9)

            jobs = [(i, path, r) for r in range(repeats) for i, path in mols]
            # Run them through a pool, as the real oracle does. Each dock is its own
            # qvina02 process, so concurrency cannot make one run read another's state;
            # what it buys is a probe that finishes in minutes at exhaustiveness 8.
            with ThreadPoolExecutor(max_workers=8) as ex:
                for i, r, val in ex.map(one, jobs):
                    print(f"{target},{i},{r},{float(val):.4f}")
            sys.stdout.flush()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


def stage_e2e(repeats: int) -> int:
    """Whole-oracle `predict()`, `repeats` times at one seed, under whatever
    OBABEL_GEN3D_LEVEL is set to. Answers two things the gen3d stage cannot:

      * does the oracle reproduce END TO END at a deterministic gen3D level, with the
        real temp-file handling, thread pool and semaphore in play;
      * what the level costs in wall time per call, and how far it MOVES the score away
        from the default -- the price of the change, in the only unit that matters.
    """
    sys.path.insert(0, os.environ.get("PROJECT_ROOT", os.getcwd()))
    from benchmark.docking_oracle.docking import DockingOracle, gen3d_backend

    level = gen3d_backend()
    print("backend,target,run,idx,affinity")
    for target in TARGETS:
        oracle = DockingOracle(target)
        print(
            f"# {target}: backend={level} exhaustiveness={oracle.exhaustiveness} "
            f"num_cpu_dock={oracle.num_cpu_dock} repeats={repeats}",
            file=sys.stderr,
        )
        for r in range(repeats):
            t0 = time.perf_counter()
            affs = oracle.predict(SMILES, seed=SEED)
            dt = time.perf_counter() - t0
            print(
                f"# {target} run={r} wall={dt:.1f}s  {dt / len(SMILES):.3f}s/molecule",
                file=sys.stderr,
            )
            for idx, aff in enumerate(affs):
                print(f"{level},{target},{r},{idx},{float(aff):.4f}")
            sys.stdout.flush()
    return 0


def main() -> int:
    stage = sys.argv[1] if len(sys.argv) > 1 else "gen3d"
    repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    print(f"# stage={stage} repeats={repeats} obabel={obabel_cmd()}", file=sys.stderr)
    if stage == "gen3d":
        return stage_gen3d(repeats, [""])
    if stage == "levels":
        return stage_gen3d(repeats, GEN3D_LEVELS)
    if stage == "dock":
        return stage_dock(repeats)
    if stage == "e2e":
        return stage_e2e(repeats)
    print(f"unknown stage {stage!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
