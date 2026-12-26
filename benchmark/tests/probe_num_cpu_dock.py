"""Does `--cpu` change the docking score?

`docking.py:173` sets `num_cpu_dock` to 2 and the comment there says the move to 1 was
left undone because "there is no such probe" on this repo -- the Even-More-PMO oracle had
a determinism probe showing qvina02 races at `--cpu > 1`, and this repo did not.

This is that probe. It matters now for a reason the comment could not have known: on
array 500310 every qvina02 process launched with `--cpu 2` measurably used ~1 core
(`ps`, 8 docks at 85-97% of one core each), and SLURM accounting put the whole job at
54.6% of its reserved CPUs. For a hit target the reason is structural -- exhaustiveness
is 1, so there is one Monte-Carlo run and nothing to spread over a second thread. If the
score does not depend on `--cpu`, then `NUM_CPU_DOCK=1` on hit is free: the same
chemistry on half the reserved cores.

"Free" is the claim being tested. A docking score that moves with `--cpu` would make
every number already collected incomparable with every number collected after the
change, which is far more expensive than the cores.

**Run it three times, not two** -- `benchmark/slurm/probe_num_cpu_dock.slurm` does this:

    NUM_CPU_DOCK=1 python benchmark/tests/probe_num_cpu_dock.py > cpu1a.csv
    NUM_CPU_DOCK=1 python benchmark/tests/probe_num_cpu_dock.py > cpu1b.csv   # the control
    NUM_CPU_DOCK=2 python benchmark/tests/probe_num_cpu_dock.py > cpu2.csv
    diff cpu1a.csv cpu1b.csv    # same setting: any delta is the oracle's own noise
    diff cpu1a.csv cpu2.csv     # only interpretable against the line above

An earlier probe ran only the second diff, found the scores differed, and could not say why: a
difference between two settings means nothing until you know what a difference between
one setting and itself looks like.

Separate processes on purpose: `DockingOracle` caches its semaphore in a class attribute
and reads `NUM_CPU_DOCK` in `__init__`, so one process cannot honestly test both.
"""

from __future__ import annotations

import os
import sys

# parp1 docks at exhaustiveness 1 (the hit targets), 6nzp at 8 (spec). The second is
# where a thread race is actually plausible: 8 Monte-Carlo runs do get spread over
# `--cpu` threads, so `--cpu 2` is doing something there that it cannot do on parp1.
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


def main() -> int:
    sys.path.insert(0, os.environ.get("PROJECT_ROOT", os.getcwd()))
    from benchmark.docking_oracle.docking import DockingOracle

    num_cpu = os.environ.get("NUM_CPU_DOCK", "(unset)")
    print(f"# NUM_CPU_DOCK={num_cpu} seed={SEED} n={len(SMILES)}", file=sys.stderr)
    print("target,idx,affinity")
    for target in TARGETS:
        oracle = DockingOracle(target)
        print(
            f"# {target}: exhaustiveness={oracle.exhaustiveness} "
            f"num_cpu_dock={oracle.num_cpu_dock}",
            file=sys.stderr,
        )
        affinities = oracle.predict(SMILES, seed=SEED)
        for idx, aff in enumerate(affinities):
            # Fixed precision: the question is whether the score moves, not whether the
            # last float bit does.
            print(f"{target},{idx},{float(aff):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
