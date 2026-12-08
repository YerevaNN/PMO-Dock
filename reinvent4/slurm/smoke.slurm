#!/bin/bash
# Phase 0 smoke run: 300 oracle calls, parp1, seed 0.
#   sbatch reinvent4/slurm/smoke.slurm [extra runner args...]
#
# Self-contained on purpose: it starts the benchmark's QuickVina HTTP service on this same
# node (127.0.0.1) and points REINVENT4 at it, so there is no hostname coordination and no
# long-lived oracle job to clean up. The oracle and REINVENT4 live in different conda envs
# -- the reinvent4 env deliberately has no OpenBabel -- so each is invoked by its env's
# absolute python path rather than by activating twice.
#
# On arubani the oracle env is $HOME/miniforge3/envs/genmol (flask 3.1.2, rdkit 2023.09.5,
# Open Babel 3.1.0, qvina02 from benchmark/docking_oracle/docking_grids). It is the env
# every previous docking result on this machine was produced with; override with ORACLE_PY.
#
# What this run is meant to prove, beyond "it does not crash":
#   history.csv must hold EXACTLY --max_oracle_calls data rows. That is the budget
#   invariant the unit tests pin against a fake sampler; here it meets the real one.
#SBATCH --job-name=reinvent4_smoke
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_smoke/%j.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_smoke/%j.err

set -euo pipefail

# PROJECT_ROOT defaults to the directory sbatch was run from, which is the repo root --
# machine-neutral, unlike the old $HOME/projects/PMO-Dock default. Everything else
# (scratch, interpreters, conda) comes from the machine profile; see _machine.sh.
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
# Kept apart from $SCRATCH_ROOT/results so a smoke run never lands among benchmark numbers.
export OUT_DIR="${OUT_DIR:-$SCRATCH_ROOT/results-smoke}"
export REINVENT_PRIOR_BASE="${REINVENT_PRIOR_BASE:-$SCRATCH_ROOT/large-assets/reinvent4/src/priors}"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"

BUDGET="${BUDGET:-300}"
TARGET="${TARGET:-parp1}"
# Constraints to score the history against. Defaults to hit.<TARGET>; set it for a
# spec pilot (spec.6nzp_7uyt) or a lead one (lead.sim_06).
TASK_NAME="${TASK_NAME:-hit.$TARGET}"
# The scoring config. Parameterised alongside RUNNER/TARGET/TASK_NAME so a spec or lead
# pilot does not need a second copy of this script; `hit.json` only suits the hit runner.
CONFIG="${CONFIG:-reinvent4/configs/hit.json}"

export NUM_CPU_DOCK="${NUM_CPU_DOCK:-2}"
export MAX_CONCURRENT_DOCKING="${MAX_CONCURRENT_DOCKING:-$(( ${SLURM_CPUS_PER_TASK:-32} / NUM_CPU_DOCK ))}"
# obabel is resolved off PATH by benchmark/docking_oracle/docking.py.

echo "host:    $(hostname)  job: ${SLURM_JOB_ID:-none}"
echo "oracle:  $ORACLE_PY"
echo "agent:   $REINVENT_PY"
echo "out:     $OUT_DIR"
echo "budget:  $BUDGET   target: $TARGET   task: $TASK_NAME"
echo "config:  $CONFIG   runner: ${RUNNER:-reinvent4/reinvent_hit_runner.py}"
echo "docking: num_cpu=$NUM_CPU_DOCK max_concurrent=$MAX_CONCURRENT_DOCKING"

# --- start the docking service on a free local port -------------------------------------
PORT=5050
while ss -tln 2>/dev/null | grep -q ":${PORT} "; do
  PORT=$((PORT + 1))
done
ORACLE_URL="http://127.0.0.1:${PORT}"
ORACLE_LOG_DIR="$SCRATCH_ROOT/results/slurm_logs/reinvent4_smoke"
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
curl -fsS "$ORACLE_URL/health" || { echo "FAIL: oracle not healthy"; tail -40 "$ORACLE_LOG"; exit 1; }
echo

# --- run REINVENT4 ----------------------------------------------------------------------
export DOCKING_VINA_URL="$ORACLE_URL"

# Peak GPU memory is a Phase 0 deliverable and cannot be recovered after the fact --
# sacct does not record it and the process is gone. Sample it while the run is alive.
GPUMEM_LOG="$ORACLE_LOG_DIR/${SLURM_JOB_ID:-local}.gpumem.csv"
( nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
      --format=csv,noheader -l 15 > "$GPUMEM_LOG" 2>&1 ) &
GPUMEM_PID=$!
trap 'kill "$ORACLE_PID" "$GPUMEM_PID" 2>/dev/null || true' EXIT

START=$(date +%s)
# Deliberately not under `set -e`: a non-zero exit is itself a smoke-test result, and the
# history.csv diagnostics below are most interesting exactly when the run did not finish.
set +e
"$REINVENT_PY" "${RUNNER:-reinvent4/reinvent_hit_runner.py}" \
  --config_file "$CONFIG" \
  --oracle_name "$TARGET" \
  --seeds 0 \
  --max_oracle_calls "$BUDGET" \
  --reward_type geam \
  --oracle_url "$ORACLE_URL" \
  --max_workers 1 \
  "$@"
RC=$?
set -e
ELAPSED=$(( $(date +%s) - START ))
echo "runner exit=$RC  wall=${ELAPSED}s"

# --- verify every Phase 0 gate criterion -------------------------------------------------
# Not just the row count: 04-experiment-plan.md also requires that the column set works
# with benchmark/metrics/task_metrics.py unmodified and that the checkpoint and summary
# CSV were written. verify_phase0.py runs all of them and explains each verdict.
HIST=$(find "$OUT_DIR/reinvent4" -name history.csv -printf '%T@ %p\n' 2>/dev/null \
         | sort -n | tail -1 | cut -d' ' -f2-)
if [[ -z "$HIST" ]]; then
  echo "FAIL: no history.csv written under $OUT_DIR/reinvent4"; exit 1
fi
RUN_DIR="$(dirname "$HIST")"
echo "history: $HIST"
echo "header:  $(head -1 "$HIST")"
ls -la "$RUN_DIR"
echo

set +e
"$REINVENT_PY" reinvent4/tools/verify_phase0.py \
  --run-dir "$RUN_DIR" --budget "$BUDGET" --target "$TARGET" \
  --task-name "$TASK_NAME" --runner-rc "$RC"
VERIFY_RC=$?
set -e

echo
echo "=== sizing numbers (the only reason Phase 0 exists for Phase 1) ==="
echo "walltime: ${ELAPSED}s for budget $BUDGET on $TARGET"
kill "$GPUMEM_PID" 2>/dev/null || true
if [[ -s "$GPUMEM_LOG" ]]; then
  echo "peak GPU memory (MiB, max over samples of the busiest card):"
  awk -F', ' '{gsub(/ MiB/,"",$2); if ($2+0 > m) m = $2+0} END {print "  " m " MiB"}' "$GPUMEM_LOG"
  echo "  full trace: $GPUMEM_LOG"
else
  echo "peak GPU memory: NOT RECORDED (nvidia-smi produced nothing; $GPUMEM_LOG)"
fi
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  echo "record peak RSS with: sacct -j $SLURM_JOB_ID --format=JobID,State,Elapsed,MaxRSS,MaxVMSize"
fi

exit "$VERIFY_RC"
