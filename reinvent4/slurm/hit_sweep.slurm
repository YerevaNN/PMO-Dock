#!/bin/bash
# Phase 1 hyperparameter sweep for REINVENT4 on hit.
#   sbatch reinvent4/slurm/hit_sweep.slurm [extra runner args...]
#
# NOT hit.slurm. hit.slurm is the Phase 2 headline run: 5 targets x 10 seeds at the single
# best configuration, and it takes an oracle URL because it was written for a cluster where
# the docking service ran in its own long-lived job. This script is Phase 1 -- ONE target,
# 3 seeds, the whole grid -- and it is self-contained like smoke.slurm: it starts the
# QuickVina service on 127.0.0.1 inside this allocation and points REINVENT4 at it. No
# hostname coordination, and no orphaned oracle job if this one dies.
#
# What it sweeps: reinvent4/hit/hparams.yaml, 3 x 2 x 2 = 12 combinations
#   learning_strategy.sigma        [128, 256, 512]
#   parameters.batch_size          [32, 64]
#   diversity_filter.bucket_size   [25, 3000]
# x 3 seeds = 36 runs x 3000 oracle calls = 108,000 calls.
#
# parp1 only. All five hit targets dock at exhaustiveness 1 (docking.py
# default_exhaustiveness), so parp1 is representative of hit cost, and a sweep that ranked
# configurations per target would be selecting on noise with 3 seeds.
#SBATCH --job-name=reinvent4_hit_sweep
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
# The oracle runs in this allocation, so CPUs are docking slots, not runner threads.
# 32 is this machine's fair share per GPU (slurm-resources.md); NUM_CPU_DOCK=2 gives 16
# concurrent docks, the configuration every measured number on arubani came from.
#SBATCH --cpus-per-task=32
# 4 runner workers x 1.75 GiB (jobs 500290-500292, budget-independent) x 1.3 = 9.1 GiB,
# plus the oracle process and its Open Babel children. Job 500290 peaked at 1.68 GiB with
# one worker and a 64G request; 48G is that request scaled to four workers with headroom.
# Explicit because DefMemPerCPU here is 4000 MB -- an implicit --mem would silently track
# --cpus-per-task.
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
# Sized from job 500290 (arubani): 105 s for budget 300 on parp1 => 0.350 s/call, with
# 16-way docking concurrency already inside that number and ONE runner worker.
#   108,000 calls x 0.350 s = 10.5 h if the 4 workers buy nothing at all
#   ~2.6 h if they parallelise perfectly
# Oracle contention across workers is still UNMEASURED (every pilot ran --max_workers 1),
# so the pessimistic bound is what is requested: 10.5 h x 1.3 = 13.7 h -> 16 h. A TIMEOUT
# loses all 36 runs; an overestimate only costs backfill position.
#SBATCH --time=16:00:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_hit_sweep/%j.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_hit_sweep/%j.err

set -euo pipefail

# PROJECT_ROOT defaults to the directory sbatch was run from, which is the repo root --
# machine-neutral, unlike the old $HOME/projects/PMO-Dock default. Everything else
# (scratch, interpreters, conda) comes from the machine profile; see _machine.sh.
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
export OUT_DIR="${OUT_DIR:-$SCRATCH_ROOT/results}"
export REINVENT_PRIOR_BASE="${REINVENT_PRIOR_BASE:-$SCRATCH_ROOT/large-assets/reinvent4/src/priors}"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"

# Two envs on purpose: the reinvent4 env deliberately has no Open Babel, so the oracle is
# invoked by its own env's absolute python rather than by activating conda twice.

export NUM_CPU_DOCK="${NUM_CPU_DOCK:-2}"
export MAX_CONCURRENT_DOCKING="${MAX_CONCURRENT_DOCKING:-$(( ${SLURM_CPUS_PER_TASK:-32} / NUM_CPU_DOCK ))}"

echo "host:    $(hostname)  job: ${SLURM_JOB_ID:-none}"
echo "oracle:  $ORACLE_PY"
echo "agent:   $REINVENT_PY"
echo "out:     $OUT_DIR"
echo "docking: num_cpu=$NUM_CPU_DOCK max_concurrent=$MAX_CONCURRENT_DOCKING"

# --- start the docking service on a free local port -------------------------------------
PORT=5050
while ss -tln 2>/dev/null | grep -q ":${PORT} "; do
  PORT=$((PORT + 1))
done
ORACLE_URL="http://127.0.0.1:${PORT}"
ORACLE_LOG_DIR="$SCRATCH_ROOT/results/slurm_logs/reinvent4_hit_sweep"
mkdir -p "$ORACLE_LOG_DIR"
ORACLE_LOG="$ORACLE_LOG_DIR/${SLURM_JOB_ID:-local}.oracle.log"

cd "$PROJECT_ROOT"
"$ORACLE_PY" benchmark/docking_oracle/oracle_app.py --host 127.0.0.1 --port "$PORT" \
  > "$ORACLE_LOG" 2>&1 &
ORACLE_PID=$!
trap 'kill "$ORACLE_PID" 2>/dev/null || true' EXIT

echo "oracle pid $ORACLE_PID on $ORACLE_URL, log $ORACLE_LOG"
for _ in $(seq 1 120); do
  if curl -fsS "$ORACLE_URL/health" > /dev/null 2>&1; then break; fi
  if ! kill -0 "$ORACLE_PID" 2>/dev/null; then
    echo "FAIL: oracle died during startup; see $ORACLE_LOG"; tail -40 "$ORACLE_LOG"; exit 1
  fi
  sleep 2
done
curl -fsS "$ORACLE_URL/health" > /dev/null || {
  echo "FAIL: oracle not healthy"; tail -40 "$ORACLE_LOG"; exit 1
}
echo "oracle healthy"
echo

# --- run the sweep ------------------------------------------------------------------------
export DOCKING_VINA_URL="$ORACLE_URL"

# Oracle contention across the 4 workers is the one number Phase 0 could not produce, and
# it is what decides whether Phase 2 asks for 20 h or 6 h. Sample the GPU alongside it so
# the sweep also answers whether several runs can be packed onto one card later.
GPUMEM_LOG="$ORACLE_LOG_DIR/${SLURM_JOB_ID:-local}.gpumem.csv"
( nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
      --format=csv,noheader -l 60 > "$GPUMEM_LOG" 2>&1 ) &
GPUMEM_PID=$!
trap 'kill "$ORACLE_PID" "$GPUMEM_PID" 2>/dev/null || true' EXIT

START=$(date +%s)
set +e
# SUPERSEDED 2026-12-06: `--seeds 0 1 2` below, where arXiv:2610.19011 section 2.1 fixes
# ten for hit tasks. This parp1-only pilot is kept as the record of jobs 500294/500310;
# the sweep of record is reinvent4/slurm/sweep_array.slurm, which now defaults to 0-9.
#
# This note sits ABOVE the command, not inside it. A `#` line in the middle of a
# `\`-continuation chain ends the command there: bash spliced it onto `--oracle_name
# parp1` and commented out everything after, so the runner was invoked with no --seeds,
# no --max_oracle_calls and no --oracle_url, and `--seeds 0 1 2 ...` was then run as a
# command of its own ("--seeds: command not found"). `bash -n` reports no error.
"$REINVENT_PY" reinvent4/reinvent_hit_runner.py \
  --config_file reinvent4/configs/hit.json \
  --hparam_config hit/hparams.yaml \
  --oracle_name parp1 \
  --seeds 0 1 2 \
  --max_oracle_calls 3000 \
  --reward_type geam \
  --oracle_url "$ORACLE_URL" \
  --max_workers 4 \
  "$@"
RC=$?
set -e
ELAPSED=$(( $(date +%s) - START ))

echo
echo "=== sweep finished ==="
echo "runner exit=$RC  wall=${ELAPSED}s for 36 runs x 3000 calls"
echo "per oracle call (4 workers, aggregate): $(awk -v e="$ELAPSED" 'BEGIN{printf "%.4f", e/108000}') s"
echo "  compare 0.350 s/call measured single-worker on job 500290: the ratio IS the"
echo "  contention number, and it sizes hit.slurm and spec.slurm for Phase 2."
kill "$GPUMEM_PID" 2>/dev/null || true
if [[ -s "$GPUMEM_LOG" ]]; then
  awk -F', ' '{gsub(/ MiB/,"",$2); if ($2+0 > m) m = $2+0} END {print "peak GPU memory: " m " MiB"}' "$GPUMEM_LOG"
  echo "  full trace: $GPUMEM_LOG"
fi
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  echo "record peak RSS with: sacct -j $SLURM_JOB_ID --format=JobID,State,Elapsed,MaxRSS"
fi

exit "$RC"
