#!/bin/bash
# Which stage of the docking oracle fails to reproduce at a fixed seed?
#   sbatch benchmark/slurm/probe_oracle_determinism.slurm
#
# Job 500325 established THAT the oracle does not reproduce: 16 fixed ligands, seed=0,
# same settings twice, 11/16 molecules disagreed on parp1 and 6/16 on 6nzp (mean ~0.15,
# max 1.5 kcal/mol). It could not say WHICH stage. This job separates them.
#
#   gen3d   obabel --gen3D on the same SMILES, 3x, diff the coordinates. The oracle
#           calls it with no seed (docking.py:217) and gen3D runs a conformer search.
#   dock    hold the .mol fixed, dock it 3x at seed 0. qvina02 DOES take --seed
#           (docking.py:262), so if these agree the geometry step is the whole story.
#   levels  what `--gen3d <speed>` settings this Open Babel build actually accepts, how
#           reproducible each is, and what each costs per call. Open Babel 3.1.0
#           documents speed levels; the installed binary is what counts.
#
# CPU-only: no --gres. In-process DockingOracle, so no oracle service and no port.
#SBATCH --job-name=probe_oracle_determinism
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
# The dock stage runs 8 qvina02 at a time (its own pool); the gen3d/levels stages are
# serial obabel calls. 8 cores covers the widest stage without reserving idle cores.
#SBATCH --cpus-per-task=8
# qvina02 is ~25 MiB RSS each; obabel's gen3D is the memory-heavy step and the `best`
# level is the heaviest of those. Explicit because DefMemPerCPU here is 4000 MB.
#SBATCH --mem=12G
# levels: 7 levels x 16 smiles x 3 repeats of obabel, the slow levels dominating.
# dock: 16 x 3 x 2 targets; 6nzp at exhaustiveness 8 is ~50 s/dock (job 500291), 48 docks
# over 8 workers is ~5 min. 1 h is generous for all three stages.
#SBATCH --time=01:00:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/probe_oracle_determinism/%j.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/probe_oracle_determinism/%j.err

set -euo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-$HOME/projects/PMO-Dock}"
export SCRATCH_ROOT="${SCRATCH_ROOT:-${WEKA_ROOT:-/nfs/dgx/raid/chem/$USER}}"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

ORACLE_PY="${ORACLE_PY:-$HOME/miniforge3/envs/genmol/bin/python}"
export PATH="$(dirname "$ORACLE_PY"):$PATH"

OUT="$SCRATCH_ROOT/results/probes/oracle_determinism/${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
cd "$PROJECT_ROOT"

echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}  cpus: ${SLURM_CPUS_PER_TASK:-?}"
echo "out:  $OUT"
echo "obabel: $(command -v obabel)  $(obabel -V 2>&1 | head -1)"
echo

stage() {  # $1 = stage name, $2 = repeats
  echo "=== stage $1 (repeats=$2) ==="
  local start; start=$(date +%s)
  "$ORACLE_PY" benchmark/tests/probe_oracle_determinism.py "$1" "$2" \
    > "$OUT/$1.csv" 2> "$OUT/$1.log"
  echo "  wall=$(( $(date +%s) - start ))s  -> $OUT/$1.csv"
  cat "$OUT/$1.log"
  echo
  cat "$OUT/$1.csv"
  echo
}

stage gen3d 3
stage levels 3
stage dock 3

echo "=== dock stage: does the score move with the .mol held fixed? ==="
# One line per (target, molecule): how many DISTINCT affinities the repeats produced.
awk -F, 'NR>1 && $1!~/^#/ {k=$1","$2; seen[k","$4]=1; n[k]=1}
         END {for (kk in seen) {split(kk,a,","); c[a[1]","a[2]]++}
              for (k in c) {split(k,b,","); t[b[1]]++; if (c[k]>1) moved[b[1]]++}
              for (tt in t) printf "  %s: %d molecules, %d moved across repeats\n", tt, t[tt], moved[tt]+0}' \
  "$OUT/dock.csv"

echo
echo "=== how to read this ==="
echo "gen3d n_identical < 16            -> Open Babel's --gen3D is stochastic: the oracle"
echo "  hands qvina02 a different starting geometry each call. That is the cause."
echo "dock 0 molecules moved            -> qvina02 at a fixed seed and a fixed .mol IS"
echo "  deterministic, so gen_3d is the whole story."
echo "dock molecules moved as well      -> there is a second source; --seed does not fully"
echo "  pin qvina02 and fixing gen_3d alone will not make the oracle reproduce."
echo "levels: a level with n_identical=16 and an affordable mean_sec_per_call is the"
echo "  deterministic path, if one exists in this build."
