#!/bin/bash
# Does qvina02's `--cpu` change the docking score?
#   sbatch benchmark/slurm/probe_num_cpu_dock.slurm
#
# Runs benchmark/tests/probe_num_cpu_dock.py three times -- NUM_CPU_DOCK=1 twice and
# NUM_CPU_DOCK=2 once, same molecules and seed throughout. The repeat of the SAME setting
# is the control: without it a difference cannot be attributed to --cpu at all.
#
# Short version: on array 500310 every qvina02 launched with `--cpu 2` used ~1 core, and
# the job used 54.6% of its reserved CPUs. On a hit target that is structural
# (exhaustiveness 1 = one Monte-Carlo run = nothing to put on a second thread), so
# NUM_CPU_DOCK=1 would halve the reservation for the same work -- IF the score does not
# move. If it does, every number collected so far becomes incomparable with every number
# collected after, which costs far more than the cores.
#
# CPU-only: no --gres. The probe calls DockingOracle in-process, so there is no oracle
# service to start and no port to coordinate.
#SBATCH --job-name=probe_num_cpu_dock
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
# The two runs are serial and each docks 16 ligands at a time inside the oracle's own
# thread pool. 8 cores is enough to let the exhaustiveness-8 half finish in reasonable
# time without holding CPUs we are not using -- which is the very thing being measured.
#SBATCH --cpus-per-task=8
# Each qvina02 is ~25 MiB RSS and Open Babel's gen_3d is the memory-heavy step. Explicit
# because DefMemPerCPU here is 4000 MB.
#SBATCH --mem=12G
# 16 ligands x 2 targets x 2 settings. parp1 at exhaustiveness 1 is ~3.4 s/dock
# (job 500310); 6nzp at exhaustiveness 8 is ~14.7x that (job 500291). Serially that is
# 16 x (3.4 + 50) x 2 = ~1700 s; the oracle overlaps them, so 1 h is generous.
#SBATCH --time=01:00:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/probe_num_cpu_dock/%j.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/probe_num_cpu_dock/%j.err

set -euo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-$HOME/projects/PMO-Dock}"
export SCRATCH_ROOT="${SCRATCH_ROOT:-${WEKA_ROOT:-/nfs/dgx/raid/chem/$USER}}"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

ORACLE_PY="${ORACLE_PY:-$HOME/miniforge3/envs/genmol/bin/python}"
export PATH="$(dirname "$ORACLE_PY"):$PATH"

OUT="$SCRATCH_ROOT/results/probes/num_cpu_dock/${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
cd "$PROJECT_ROOT"

echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}  cpus: ${SLURM_CPUS_PER_TASK:-?}"
echo "out:  $OUT"
echo

# Three runs, not two. Job 500323 ran only `--cpu 1` against `--cpu 2`, found the scores
# differed, and could not say why: with no repeat of the SAME setting there is nothing to
# separate "--cpu changes the result" from "the oracle does not reproduce at a fixed seed
# at all". The control is the run that makes the comparison mean anything.
#   cpu1a vs cpu1b -> CONTROL:   same setting, same seed. Any delta here is the oracle's
#                               own run-to-run noise and has nothing to do with --cpu.
#   cpu1a vs cpu2  -> TREATMENT: only meaningful against the control above.
run_probe() {  # $1 = label, $2 = NUM_CPU_DOCK
  echo "=== $1  (NUM_CPU_DOCK=$2) ==="
  local start; start=$(date +%s)
  # The semaphore is sized off the allocation by the oracle's own default (1.5x cores);
  # MAX_CONCURRENT_DOCKING is left unset on purpose, since overriding it is one of the
  # things this work is questioning.
  NUM_CPU_DOCK=$2 "$ORACLE_PY" benchmark/tests/probe_num_cpu_dock.py \
    > "$OUT/$1.csv" 2> "$OUT/$1.log"
  echo "  wall=$(( $(date +%s) - start ))s  -> $OUT/$1.csv"
  cat "$OUT/$1.log"
}

run_probe cpu1a 1
run_probe cpu1b 1
run_probe cpu2  2

compare() {  # $1 = label, $2 = file a, $3 = file b
  echo
  echo "=== $1 ==="
  if diff -u "$2" "$3" > "$OUT/diff-$1.txt"; then
    echo "IDENTICAL."
  else
    echo "DIFFERENT. per-target magnitude:"
    awk -F, 'NR==FNR {if ($1!="target" && $1 !~ /^#/) a[$1","$2]=$3; next}
             $1!="target" && $1 !~ /^#/ {d=$3-a[$1","$2]; if (d<0) d=-d;
               n[$1]++; s[$1]+=d; if (d>m[$1]) m[$1]=d; if (d>0) c[$1]++}
             END {for (t in n) printf "  %s: n=%d changed=%d mean|delta|=%.4f max|delta|=%.4f\n", \
                  t, n[t], c[t], s[t]/n[t], m[t]}' "$2" "$3"
    echo "  full diff: $OUT/diff-$1.txt"
  fi
}

compare CONTROL-cpu1-vs-cpu1   "$OUT/cpu1a.csv" "$OUT/cpu1b.csv"
compare TREATMENT-cpu1-vs-cpu2 "$OUT/cpu1a.csv" "$OUT/cpu2.csv"

echo
echo "=== how to read this ==="
echo "CONTROL identical, TREATMENT different -> --cpu changes the score. Do NOT change"
echo "  NUM_CPU_DOCK: it would make every number already collected incomparable."
echo "CONTROL different, at a similar magnitude to TREATMENT -> the oracle does not"
echo "  reproduce at a fixed seed regardless of --cpu. That is a much larger problem than"
echo "  CPU sizing, it invalidates nothing about --cpu, and it needs its own investigation."
echo "Both identical -> NUM_CPU_DOCK=1 is free on hit."
