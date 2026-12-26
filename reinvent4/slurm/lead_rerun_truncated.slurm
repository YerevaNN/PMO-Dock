#!/bin/bash
# Redo the lead-validation cells that `max_steps` truncated -- the cheap tier only.
#
#   sbatch --array=0-3 reinvent4/slurm/lead_rerun_truncated.slurm
#
# WHY THIS EXISTS AND NOT lead_sweep_array.slurm. That launcher runs a dense cross
# product: a range of grid combinations x every target x every start molecule x every
# seed. The cells needing a redo are SPARSE -- 33 runs scattered over 14 of the 48 arms
# (reinvent4/lead/rerun_truncated_cells.tsv). Re-running whole arms would be 14 x 18 =
# 252 runs to repair 33, almost all of them runs that already spent their budget.
# So this launcher drives the runner once per cell instead, from the manifest.
#
# WHAT WENT WRONG IN THE FIRST PLACE. 189 of the 891 validation runs (21.2 %) stopped
# short of the 1000-call budget because they hit the step ceiling, not the walltime and
# not a crash: max_steps = ceil(budget / batch_size) * SEEDED_MAX_STEPS_SLACK, which is
# 3200 at batch 64 and 6400 at batch 32. The evidence is in the manifest's done_steps
# column -- every batch-64 cell stopped between 3150 and 3199, every batch-32 cell
# between 5065 and 6398. The sweep's own budget guard caught each one and exited 1,
# which is why those array tasks read FAILED in sacct. The guard worked; the ceiling was
# the defect.
#
# WHY ONLY 33 OF THE 189. The other 156 all sit in the sigma=128 / batch_size=32 corner,
# where Mol2Mol exhausts the seed's reachable neighbourhood: discovery there goes as
# step^0.283 and the redo costs 342 GPU-hours under the most optimistic extrapolation and
# 10,523 under the realistic one, with no shard fitting any submittable walltime. That
# corner is reported as measured-infeasible rather than repaired. See
# reports/2026-12-08-yerevann-port/34-cost-of-redoing-truncated-cells.md.
#
#SBATCH --job-name=rv4_lead_rerun
#SBATCH --partition=research
#SBATCH --nodes=1
#SBATCH --ntasks=1
# 9 concurrent runs x 2 docking CPUs, plus headroom for the oracle and the samplers.
# Same shape as the sweep these cells came from, so their measured steps/hour carries.
#SBATCH --cpus-per-task=32
# MEASURED: job 500416 peaked at 10.67 GiB (sacct MaxRSS 11189112K) running 6 concurrent
# lead runs, i.e. ~1.78 GiB per run. Worst case here is 9 x 1.78 x 1.3 = 21 GiB.
# DefMemPerCPU is 4000 MB on this machine, so this must be set explicitly or it silently
# tracks --cpus-per-task.
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
# WALLTIME. Sized from each cell's own discovery curve, not from a global average.
# Job 475080 put the slowest cheap-tier cell at 11.9 h under the power-law model and
# 29.5 h under the log model; the two fit the observed tails almost identically
# (median R^2 0.9807 vs 0.9830) and only diverge when extrapolated, so the larger figure
# is not dismissible. 36 h covers both. The partition's MaxTime is 5-01:00:00, so this
# is well inside what `research` will accept.
#SBATCH --time=36:00:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_lead_rerun/%A_%a.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_lead_rerun/%A_%a.err

set -euo pipefail

CONFIG="${CONFIG:-reinvent4/configs/lead_m2m.json}"
GRID="${GRID:-lead/hparams.yaml}"
BUDGET="${BUDGET:-1000}"
GENERATOR="${GENERATOR:-mol2mol}"
MANIFEST="${MANIFEST:-reinvent4/lead/rerun_truncated_cells.tsv}"
N_SHARDS="${N_SHARDS:-4}"
# Concurrency per shard, capped by VRAM: Mol2Mol's transformer peaked at 1809 MiB
# (job 500292) and this is the 40 GB A100, so 9 x 1809 x 1.15 = 18.7 GB is safe and 18
# would not be. Identical to lead_sweep_array.slurm's cap for the same reason.
MAX_CONCURRENT="${MAX_CONCURRENT:-9}"
# THE POINT OF THIS JOB. 200 is what truncated these cells. ceil(1000/32) * 3000 =
# 96,000 steps at batch 32 and 48,000 at batch 64 -- past the worst extrapolated
# requirement in the manifest (23,786) by 2x even on the batch-64 side, so the 36 h
# walltime is the binding guard rather than the step ceiling. That is the arrangement
# SEEDED_MAX_STEPS_SLACK's own docstring describes as intended.
#
# This does NOT make these runs incomparable with the 702 that already finished. A run
# that reaches 1000 oracle calls is budget-limited, and the ceiling it never touched
# cannot have changed its result. The ceiling only ever mattered to runs it stopped.
MAX_STEPS_SLACK="${MAX_STEPS_SLACK:-3000}"

SHARD="${SLURM_ARRAY_TASK_ID:?this script must be submitted with --array}"

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
cd "$PROJECT_ROOT"

[[ -f "$MANIFEST" ]] || { echo "FAIL: no manifest at $MANIFEST" >&2; exit 2; }

# Strided assignment over a manifest sorted by need_steps descending, so the handful of
# very long cells land in different shards instead of queueing behind each other.
mapfile -t ROWS < <(grep -v '^#' "$MANIFEST" | tail -n +2 |
                    awk -v s="$SHARD" -v n="$N_SHARDS" 'NF && (NR-1)%n==s')
(( ${#ROWS[@]} )) || { echo "FAIL: shard $SHARD got no rows from $MANIFEST" >&2; exit 2; }

# Overridable so a smoke run at a reduced BUDGET can be parked outside results/sweeps/,
# where the coverage audit and the scorers glob for lead-* and would count its
# deliberately-short runs as more truncated cells.
SWEEP_ROOT="${SWEEP_ROOT:-$SCRATCH_ROOT/results/sweeps/lead-${GENERATOR}-rerun-${SLURM_ARRAY_JOB_ID:-local}}"
export REINVENT_PRIOR_BASE="${REINVENT_PRIOR_BASE:-$SCRATCH_ROOT/large-assets/reinvent4/src/priors}"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"
export NUM_CPU_DOCK="${NUM_CPU_DOCK:-2}"

echo "host:     $(hostname)  job: ${SLURM_ARRAY_JOB_ID:-none}_${SHARD}"
echo "manifest: $MANIFEST  -- shard $SHARD of $N_SHARDS takes ${#ROWS[@]} cells"
echo "out:      $SWEEP_ROOT"
echo "config:   $CONFIG   grid $GRID   generator $GENERATOR   budget $BUDGET"
echo "ceiling:  max_steps_slack=$MAX_STEPS_SLACK (sweep default was 200)"
echo "workers:  $MAX_CONCURRENT concurrent runs, one runner invocation each"
echo

# --- split guard ------------------------------------------------------------------------
# The shared pair-wise guard takes a cross product, so it is handed the UNION of this
# shard's targets and the UNION of its start molecules. That superset contains every pair
# the shard will actually run, so a superset that passes proves the shard passes. Using
# the one shared copy matters more than the tightness of the check -- see
# _lead_split_guard.sh for why this logic must never be forked.
TARGETS=$(printf '%s\n' "${ROWS[@]}" | cut -f2 | sort -u | tr '\n' ' ')
START_MOLS=$(printf '%s\n' "${ROWS[@]}" | cut -f3 | sort -u | tr '\n' ' ')
export TARGETS START_MOLS
source "$PROJECT_ROOT/reinvent4/slurm/_lead_split_guard.sh"
echo

# --- this shard's own oracle --------------------------------------------------------------
PORT=$(( 5400 + SHARD ))
while ss -tln 2>/dev/null | grep -q ":${PORT} "; do
  PORT=$((PORT + 100))
done
ORACLE_URL="http://127.0.0.1:${PORT}"
ORACLE_LOG_DIR="$SCRATCH_ROOT/results/slurm_logs/rv4_lead_rerun"
mkdir -p "$ORACLE_LOG_DIR"
ORACLE_LOG="$ORACLE_LOG_DIR/${SLURM_ARRAY_JOB_ID:-local}_${SHARD}.oracle.log"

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

# --- one runner invocation per cell -------------------------------------------------------
# Each invocation gets its OWN OUT_DIR. get_log_dir() allocates exp-N by scanning for the
# first free name (benchmark/experiment_utils.py:16) -- a check-then-create with no lock,
# so nine concurrent invocations sharing one OUT_DIR would race for the same directory.
# Separate roots also keep each cell's provenance self-contained; the arm is read back
# from config.json, exactly as the coverage audit does, so nothing depends on the path.
run_cell() {
  local idx="$1" target="$2" mol="$3" seed="$4" arm="$5"
  local tag="idx${idx}-${target}-m${mol}-s${seed}"
  local log="$SWEEP_ROOT/logs/${tag}.log"
  mkdir -p "$SWEEP_ROOT/logs"
  OUT_DIR="$SWEEP_ROOT/$tag" \
  "$REINVENT_PY" reinvent4/reinvent_lead_runner.py \
    --config_file "$CONFIG" \
    --generator "$GENERATOR" \
    --hparam_config "$GRID" \
    --search_range "$idx" "$(( idx + 1 ))" \
    --oracle_name "$target" \
    --start_mol_idx "$mol" \
    --seeds "$seed" \
    --sim_thresholds 0.6 \
    --max_oracle_calls "$BUDGET" \
    --max_steps_slack "$MAX_STEPS_SLACK" \
    --reward_type geam \
    --oracle_url "$ORACLE_URL" \
    --max_workers 1 \
    > "$log" 2>&1
  local rc=$?
  echo "cell $tag ($arm) exit=$rc  log=$log"
  return $rc
}
export -f run_cell
export CONFIG GENERATOR GRID BUDGET MAX_STEPS_SLACK ORACLE_URL REINVENT_PY SWEEP_ROOT

START=$(date +%s)
set +e
printf '%s\n' "${ROWS[@]}" |
  awk -F'\t' '{print $1, $2, $3, $4, $5}' |
  xargs -P "$MAX_CONCURRENT" -L 1 bash -c 'run_cell "$@"' _
RC=$?
set -e
ELAPSED=$(( $(date +%s) - START ))

echo
echo "shard $SHARD: ${#ROWS[@]} cells, wall=${ELAPSED}s ($(awk -v e="$ELAPSED" 'BEGIN{printf "%.1f", e/3600}') h), xargs exit=$RC"
echo "A non-zero exit means at least one cell STILL did not spend its budget -- the runner's"
echo "own guard reports which, in that cell's log under $SWEEP_ROOT/logs/."
exit $RC
