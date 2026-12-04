#!/bin/bash
# Phase 1 sweep as a SLURM job array: one array task per grid combination.
#   sbatch --array=0-11 reinvent4/slurm/sweep_array.slurm hit
#   sbatch --array=0-11 reinvent4/slurm/sweep_array.slurm spec
#
# hit_sweep.slurm runs all 12 combinations inside ONE allocation with 4 runner workers
# against one oracle. Job 500294 measured what that buys: 0.185 s/call aggregate against
# 0.350 s/call single-worker, i.e. **1.89x from 4 workers, not 4x**. The oracle is the
# bottleneck and it is CPU-bound -- 16 docking slots is 16 docking slots however many
# workers queue behind them. Adding workers to one allocation cannot fix that; adding
# allocations can, because each array task brings its own oracle and its own CPUs.
#
# An array also schedules better than one big reservation: 12 small tasks backfill into
# whatever the node has free, run as wide as it allows, and queue the rest. Nothing here
# overrides that -- no --partition override, no priority_a100.
#
# Each task runs ONE grid combination x 3 seeds, via --search_range <i> <i+1>.
#
# IMPORTANT -- why each task gets its own OUT_DIR: benchmark/experiment_utils.py's
# _next_exp_dir() picks exp-N by testing which directories do not exist yet and only
# creates it later, in the runner. Two tasks starting together would both choose exp-0 and
# then write different configurations into the same seed directories. Per-task OUT_DIR
# removes the shared counter entirely. Every run writes its own fully expanded config.json
# beside its history.csv (reinvent_hit_runner.py:148), so a run is self-describing and
# nothing depends on the exp-N number meaning anything.
#SBATCH --job-name=reinvent4_sweep
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
# 3 runner workers x 1.75 GiB (jobs 500290-500292) x 1.3 = 6.8 GiB plus the oracle and its
# Open Babel children. Explicit because DefMemPerCPU here is 4000 MB.
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
# Per task: 3 seeds x 3000 calls = 9000 oracle calls.
#   hit:  job 500294 measured 0.185 s/call at 16 docking slots and 4 workers. This task has
#         8 slots and 3 workers, so ~0.37 s/call pessimistically => 3330 s. 3 h with margin.
#   spec: 14.7x hit per call (job 500291) => ~5.4 s/call => 48,600 s = 13.5 h.
# The array is sized for the worse of the two; override for a hit-only array with
#   sbatch --array=0-11 --time=3:00:00 ...
#SBATCH --time=16:00:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_sweep/%A_%a.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_sweep/%A_%a.err

set -euo pipefail

TASK="${1:-hit}"
case "$TASK" in
  hit)  CONFIG="reinvent4/configs/hit.json";  GRID="hit/hparams.yaml";  ORACLE_NAME="parp1" ;;
  spec) CONFIG="reinvent4/configs/spec.json"; GRID="spec/hparams.yaml"; ORACLE_NAME="6nzp_7uyt" ;;
  *) echo "Usage: sbatch --array=0-11 $0 {hit|spec}"; exit 2 ;;
esac
shift || true

SHARD="${SLURM_ARRAY_TASK_ID:?this script must be submitted with --array}"

export PROJECT_ROOT="${PROJECT_ROOT:-$HOME/projects/PMO-Dock}"
export SCRATCH_ROOT="${SCRATCH_ROOT:-${WEKA_ROOT:-/nfs/dgx/raid/chem/$USER}}"
# One subtree per array task: see the _next_exp_dir note above.
SWEEP_ROOT="$SCRATCH_ROOT/results/sweeps/${TASK}-${SLURM_ARRAY_JOB_ID:-local}"
export OUT_DIR="$SWEEP_ROOT/shard-$SHARD"
export REINVENT_PRIOR_BASE="${REINVENT_PRIOR_BASE:-$SCRATCH_ROOT/large-assets/reinvent4/src/priors}"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"

ORACLE_PY="${ORACLE_PY:-$HOME/miniforge3/envs/genmol/bin/python}"
REINVENT_PY="$SCRATCH_ROOT/envs/reinvent4/bin/python"

export NUM_CPU_DOCK="${NUM_CPU_DOCK:-2}"
export MAX_CONCURRENT_DOCKING="${MAX_CONCURRENT_DOCKING:-$(( ${SLURM_CPUS_PER_TASK:-16} / NUM_CPU_DOCK ))}"
export PATH="$(dirname "$ORACLE_PY"):$PATH"

echo "host:    $(hostname)  job: ${SLURM_ARRAY_JOB_ID:-none}_${SHARD}"
echo "task:    $TASK   grid combination $SHARD   oracle $ORACLE_NAME"
echo "out:     $OUT_DIR"
echo "docking: num_cpu=$NUM_CPU_DOCK max_concurrent=$MAX_CONCURRENT_DOCKING"

# --- this task's own oracle, on a port nobody else on the node is using -----------------
# Several array tasks share the node, so the port scan matters more here than it does in
# the single-allocation scripts.
PORT=$(( 5100 + SHARD ))
while ss -tln 2>/dev/null | grep -q ":${PORT} "; do
  PORT=$((PORT + 100))
done
ORACLE_URL="http://127.0.0.1:${PORT}"
ORACLE_LOG_DIR="$SCRATCH_ROOT/results/slurm_logs/reinvent4_sweep"
mkdir -p "$ORACLE_LOG_DIR"
ORACLE_LOG="$ORACLE_LOG_DIR/${SLURM_ARRAY_JOB_ID:-local}_${SHARD}.oracle.log"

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

export DOCKING_VINA_URL="$ORACLE_URL"

START=$(date +%s)
set +e
"$REINVENT_PY" reinvent4/reinvent_hit_runner.py \
  --config_file "$CONFIG" \
  --hparam_config "$GRID" \
  --search_range "$SHARD" "$(( SHARD + 1 ))" \
  --oracle_name "$ORACLE_NAME" \
  --seeds 0 1 2 \
  --max_oracle_calls 3000 \
  --reward_type geam \
  --oracle_url "$ORACLE_URL" \
  --max_workers 3 \
  "$@"
RC=$?
set -e
ELAPSED=$(( $(date +%s) - START ))

echo
echo "shard $SHARD exit=$RC  wall=${ELAPSED}s for 3 runs x 3000 calls"
echo "per oracle call (3 workers, $MAX_CONCURRENT_DOCKING slots): $(awk -v e="$ELAPSED" 'BEGIN{printf "%.4f", e/9000}') s"
exit "$RC"
