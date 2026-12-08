#!/bin/bash
# Phase 1 sweep as a SLURM job array: COMBOS_PER_TASK grid combinations per array task.
#   sbatch --array=0-3 --time=3:00:00 reinvent4/slurm/sweep_array.slurm hit
#   sbatch --array=0-3 reinvent4/slurm/sweep_array.slurm spec
# 12 combinations / 3 per task = 4 tasks. One task per combination is still available:
#   COMBOS_PER_TASK=1 sbatch --array=0-11 ... reinvent4/slurm/sweep_array.slurm hit
#
# WHY 3 COMBINATIONS AND 32 CPUs PER TASK, not 1 and 16 (the shape array 500310 ran).
#
# Two caps bind this array at once, and the first version only respected one of them:
#   * QOS `normal` caps cpu=128 per user  -> 128 / cpus-per-task concurrent tasks
#   * the node has 8 A100s                -> 8 concurrent tasks, since each holds --gres=gpu:1
# At 16 CPUs those are 8 and 8, which looks balanced and is why it went unnoticed. It also
# means *shrinking* cpus-per-task buys nothing: at 8 CPUs the limits are 16 and 8, so the
# GPU count still pins concurrency at 8 and the array would run on half the cores. The
# only way past 8 concurrent combinations is to stop giving each combination its own card.
#
# That is affordable because the card is doing almost nothing. Job 500294's GPU trace:
# 109 of 118 samples at 0% utilisation, peak 11%, 4.5 GB of 40 GB. Three combinations
# (9 runs) share one A100 at ~1.3 GB each.
#
# And the cores were half idle. sacct on array 500310: TotalCPU / (Elapsed x AllocCPUS) =
# 54.5%, within half a point across all eight tasks. `ps` inside a running task showed
# why: eight qvina02 processes launched `--cpu 2`, each using ~1 core, because a hit
# target docks at exhaustiveness 1 -- one Monte-Carlo run, nothing for a second thread.
# On top of that this script exported MAX_CONCURRENT_DOCKING = CPUS / NUM_CPU_DOCK, which
# is 1.0x cores and silently replaced the oracle's own 1.5x default
# (docking.py:_default_max_concurrent, whose docstring records 1.5x beating 1.0x by 23%).
# That export is gone; the oracle sizes its own semaphore now.
#
# Net: 4 tasks x 32 CPUs = the same 128 cores, but ~24 docking slots each instead of 8,
# all 12 combinations in ONE wave instead of two, and 4 cards held instead of 8.
#
# Changing NUM_CPU_DOCK was considered and rejected as pointless rather than unsafe: job
# 500325 found `--cpu 1` and `--cpu 2` differ by no more than two runs of the SAME setting
# differ (control mean |delta| 0.175 vs treatment 0.200 kcal/mol on parp1). The oracle
# does not reproduce at a fixed seed at all -- see
# reports/2026-12-04-arubani-port/04-resource-utilisation.md. That is its own problem and
# is NOT fixed here.
#
# An array still schedules better than one big reservation: 4 medium tasks backfill into
# what the node has free and queue the rest. Nothing here overrides that -- no
# --partition override, and never this machine's priority partition (`premium` on
# yerevann-cluster, `priority_a100` on arubani), which needs the user's say-so first.
#
# IMPORTANT -- why each task gets its own OUT_DIR: benchmark/experiment_utils.py's
# _next_exp_dir() picks exp-N by testing which directories do not exist yet and only
# creates it later, in the runner. Two tasks starting together would both choose exp-0 and
# then write different configurations into the same seed directories. Per-task OUT_DIR
# removes the shared counter entirely. Every run writes its own fully expanded config.json
# beside its history.csv (reinvent_hit_runner.py:148), so a run is self-describing and
# nothing depends on the exp-N number meaning anything.
#SBATCH --job-name=reinvent4_sweep
#SBATCH --partition=research
#SBATCH --nodes=1
#SBATCH --ntasks=1
# 128 (QOS cpu cap) / 4 tasks. The oracle's default semaphore is 1.5x cores / NUM_CPU_DOCK
# = 24 docking slots, and on hit a dock uses ~1 core (see header), so demand is ~24 cores
# of 32 plus the runner. Check it held: sacct TotalCPU / (Elapsed x AllocCPUS) should now
# be well above array 500310's 54.5%.
#SBATCH --cpus-per-task=32
# 9 runner workers x 1.75 GiB (jobs 500290-500292, budget-independent) x 1.3 = 20.5 GiB,
# plus the oracle and its Open Babel children. Explicit because DefMemPerCPU here is
# 4000 MB -- an implicit --mem would silently track --cpus-per-task.
#SBATCH --mem=40G
# One card for all 9 runs in this task: 9 x ~1.3 GB = ~12 GB of 40, and job 500294's trace
# puts utilisation at 0-11%. This is the line that lets 12 combinations run in one wave.
#SBATCH --gres=gpu:1
# Per task: 3 combinations x 3 seeds x 3000 calls = 27,000 oracle calls.
#   hit:  array 500310 measured 0.43 s/call at 8 docking slots. At ~24 slots, if throughput
#         tracks slots, ~0.15 s/call => 4000 s. Sized at 3x that against the chance it does
#         not: sbatch --array=0-3 --time=3:00:00 ...
#   spec: 14.7x hit per call (job 500291). UNMEASURED at this shape -- spec docks at
#         exhaustiveness 8, where `--cpu 2` plausibly does use 2 cores, so 24 slots may
#         want 48. Measure one spec task before trusting this number.
#         ~2.2 s/call => 59,400 s = 16.5 h, hence the default below.
#SBATCH --time=17:00:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/reinvent4_sweep/%A_%a.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/reinvent4_sweep/%A_%a.err

set -euo pipefail

TASK="${1:-hit}"
case "$TASK" in
  hit)  CONFIG="reinvent4/configs/hit.json";  GRID="hit/hparams.yaml";  ORACLE_NAME="parp1";     DEFAULT_SEEDS="0 1 2 3 4 5 6 7 8 9" ;;
  spec) CONFIG="reinvent4/configs/spec.json"; GRID="spec/hparams.yaml"; ORACLE_NAME="6nzp_7uyt"; DEFAULT_SEEDS="0 1 2" ;;
  *) echo "Usage: sbatch --array=0-11 $0 {hit|spec}"; exit 2 ;;
esac
shift || true

# The sweep target is overridable because PMO-Dock selects a configuration by its MEAN
# over the validation tasks in a category, not from one task (arXiv:2610.19011 section
# 3.2; the split is in benchmark/splits.py). Hard-coding parp1 is how the first hit
# sweep came to cover one of the three hit validation targets.
#
# Only VALIDATION tasks may be swept. Tuning on a held-out task would invalidate the
# leaderboard row, so the override is checked against the split rather than trusted.
ORACLE_NAME="${ORACLE_NAME_OVERRIDE:-$ORACLE_NAME}"

SHARD="${SLURM_ARRAY_TASK_ID:?this script must be submitted with --array}"
COMBOS_PER_TASK="${COMBOS_PER_TASK:-3}"
# PER TASK, not a flat 3. CORRECTED 2026-12-06: this line read `${SEEDS:-0 1 2}` for every
# task, so the hit sweep ran three seeds where arXiv:2610.19011 section 2.1 fixes ten ("We
# run each algorithm with ten random seeds and report the average metric"). That sentence
# closes the task definition, beside B=3000; it is not an evaluation-only rule, and the
# paper never licenses a smaller count for tuning. Sections 2.2/2.3 fix three for lead and
# specificity, which is why spec keeps three. Pinned by
# benchmark/tests/test_paper_conformance.py::test_sweep_scripts_default_to_the_paper_seed_count.
#
# The already-run hit grid (jobs 500294/500310/500367/500382) covers seeds 0-2 on all three
# validation targets, so completing it is a seeds-3-9 pass:
#   COMBOS_PER_TASK=1 SEEDS="3 4 5 6 7 8 9" ORACLE_NAME_OVERRIDE=fa7 \
#     sbatch --array=0-11%4 --time=3:00:00 reinvent4/slurm/sweep_array.slurm hit
SEEDS="${SEEDS:-$DEFAULT_SEEDS}"
N_SEEDS=$(wc -w <<< "$SEEDS")
RANGE_START=$(( SHARD * COMBOS_PER_TASK ))
RANGE_END=$(( RANGE_START + COMBOS_PER_TASK ))
# One worker per run in this task, so the whole task runs concurrently against its own
# oracle rather than in COMBOS_PER_TASK sequential passes.
MAX_WORKERS="${MAX_WORKERS:-$(( COMBOS_PER_TASK * N_SEEDS ))}"

# PROJECT_ROOT defaults to the directory sbatch was run from, which is the repo root --
# machine-neutral, unlike the old $HOME/projects/PMO-Dock default. Everything else
# (scratch, interpreters, conda) comes from the machine profile; see _machine.sh.
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
# One subtree per array task: see the _next_exp_dir note above.
SWEEP_ROOT="$SCRATCH_ROOT/results/sweeps/${TASK}-${SLURM_ARRAY_JOB_ID:-local}"
export OUT_DIR="$SWEEP_ROOT/shard-${RANGE_START}-$(( RANGE_END - 1 ))"
export REINVENT_PRIOR_BASE="${REINVENT_PRIOR_BASE:-$SCRATCH_ROOT/large-assets/reinvent4/src/priors}"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"


export NUM_CPU_DOCK="${NUM_CPU_DOCK:-2}"
# MAX_CONCURRENT_DOCKING is deliberately NOT exported. This script used to set it to
# CPUS / NUM_CPU_DOCK, which is 1.0x cores and overrode the oracle's own 1.5x default
# (docking.py:_default_max_concurrent) -- a measured value replaced by a guess. Left
# unset, the oracle sizes the semaphore from sched_getaffinity, so it tracks whatever
# --cpus-per-task this array was submitted with. Override only to test a different ratio.

echo "host:    $(hostname)  job: ${SLURM_ARRAY_JOB_ID:-none}_${SHARD}"
echo "task:    $TASK   grid combinations [$RANGE_START,$RANGE_END)   oracle $ORACLE_NAME"
echo "out:     $OUT_DIR"
echo "runner:  seeds [$SEEDS]  max_workers=$MAX_WORKERS"
echo "docking: num_cpu=$NUM_CPU_DOCK max_concurrent=<oracle default, 1.5x cores>"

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

# Only VALIDATION tasks may be swept: tuning on a held-out task would invalidate the
# leaderboard row, so an overridden target is checked against benchmark/splits.py rather
# than trusted. Runs before the oracle starts, so a bad target costs seconds, not hours.
if [[ -n "${ORACLE_NAME_OVERRIDE:-}" && "$TASK" == "hit" ]]; then
  "$REINVENT_PY" - "$ORACLE_NAME" <<'PYCHECK' || exit 2
import sys
from benchmark.splits import HIT_TEST_TARGETS, HIT_VALIDATION_TARGETS
t = sys.argv[1]
if t in HIT_TEST_TARGETS:
    sys.exit(f"REFUSING: {t!r} is a HELD-OUT TEST target. Sweeping it would invalidate "
             f"the leaderboard row. Validation targets: {list(HIT_VALIDATION_TARGETS)}")
if t not in HIT_VALIDATION_TARGETS:
    sys.exit(f"REFUSING: {t!r} is not a hit validation target "
             f"({list(HIT_VALIDATION_TARGETS)}).")
print(f"split check: {t} is a hit validation target -- OK")
PYCHECK
fi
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
  --search_range "$RANGE_START" "$RANGE_END" \
  --oracle_name "$ORACLE_NAME" \
  --seeds $SEEDS \
  --max_oracle_calls 3000 \
  --reward_type geam \
  --oracle_url "$ORACLE_URL" \
  --max_workers "$MAX_WORKERS" \
  "$@"
RC=$?
set -e
ELAPSED=$(( $(date +%s) - START ))

N_RUNS=$(( COMBOS_PER_TASK * N_SEEDS ))
N_CALLS=$(( N_RUNS * 3000 ))
echo
echo "shard $SHARD (combinations [$RANGE_START,$RANGE_END)) exit=$RC"
echo "  wall=${ELAPSED}s for $N_RUNS runs x 3000 calls"
echo "  per oracle call ($MAX_WORKERS workers, ${SLURM_CPUS_PER_TASK:-?} CPUs): $(awk -v e="$ELAPSED" -v n="$N_CALLS" 'BEGIN{printf "%.4f", e/n}') s"
echo "  compare 0.43 s/call measured on array 500310 at 16 CPUs / 8 slots / 3 workers."
if [[ -n "${SLURM_ARRAY_JOB_ID:-}" ]]; then
  echo "  CPU utilisation -- the number array 500310 was missing. Expect >> 54.5%:"
  echo "    sacct -j ${SLURM_ARRAY_JOB_ID}_${SHARD} --format=JobID,State,Elapsed,AllocCPUS,TotalCPU,MaxRSS"
  echo "    utilisation = TotalCPU / (Elapsed x AllocCPUS)"
fi
exit "$RC"
