#!/bin/bash
# Lead (Mol2Mol) validation sweep as a SLURM job array, and the feasibility screen that
# must precede it.
#
#   # screen: one configuration, all 6 lead validation tasks, 1 seed
#   COMBOS_PER_TASK=1 SEEDS=0 sbatch --array=0 reinvent4/slurm/lead_sweep_array.slurm
#
#   # the sweep itself, once the screen says the metric is not degenerate
#   COMBOS_PER_TASK=3 sbatch --array=0-7 reinvent4/slurm/lead_sweep_array.slurm
#
# WHY A SEPARATE SCRIPT FROM sweep_array.slurm. That one calls reinvent_hit_runner.py
# with --max_oracle_calls 3000 and a single --oracle_name. Lead needs a different runner,
# a budget of 1000, a start-molecule axis, and a split guard over (target, start molecule)
# pairs rather than over targets -- the lead split is BY PAIR, which is the thing about
# this benchmark that is easiest to get wrong.
#
# THE SIX VALIDATION TASKS are seed molecules 0 and 1 of parp1, fa7 and 5ht1b
# (benchmark/splits.py). That happens to be the cross product {parp1,fa7,5ht1b} x {0,1},
# which is why one runner invocation can cover them -- but it is a coincidence of this
# split, not a rule, so the guard below checks every pair the invocation will produce
# instead of trusting the shape.
#
# delta = 0.6 ONLY. 0.4 is a transfer study (paper appendix F.3) and goes in no
# leaderboard column; running it would double the cost for nothing. --sim_thresholds
# defaults to [0.6] in the runner and is not overridden here.
# SCREEN USE (the mechanism screen, lead/screen_hparams.yaml) -- added 2026-12-07.
# This script is the generator sweep's, but it is fully parameterised, so the mechanism
# screen reuses it rather than duplicating the split guard, which is safety-critical and
# must not be allowed to diverge in a copy. Submit it with:
#
#   GRID=lead/screen_hparams.yaml COMBOS_PER_TASK=1 \
#     sbatch --array=0-7%4 --time=20:00:00 --job-name=rv4_lead_screen \
#     reinvent4/slurm/lead_sweep_array.slurm
#
# WHY THOSE NUMBERS.
#   --array=0-7    8 grid points, one per array task. COMBOS_PER_TASK=1 keeps each task
#                  to 1 combo x 6 validation tasks x 3 seeds = 18 runs = 18,000 calls.
#   %4             FORCED, not cosmetic: 8 x 32 CPUs is 256 against the QOS cap of 128.
#                  Four abreast is exactly the cap, in two waves.
#   --time=20:00:00  Job 500416 measured 0.344 calls/s aggregate for 6 concurrent runs on
#                  32 CPUs. This shape runs 9 (the VRAM cap below). Taking the measured
#                  aggregate WITHOUT assuming it scales with workers -- the pessimistic
#                  read -- 18,000 / 0.344 = 14.5 h; if it scales linearly it is 9.7 h.
#                  20 h is 1.4x the pessimistic figure. The default 7 h does NOT hold:
#                  that number sizes a 6-run screen, and 500416 FAILED on walltime at it.
#   Logs still land under slurm_logs/rv4_lead_sweep/ regardless of --job-name.
#
# This walltime is sized from a SATURATED baseline. Both screened mechanisms exist to cut
# duplication, so the gated and warmed arms should come in faster -- the estimate is an
# upper bound for them and a fair one only for exp-0.
#SBATCH --job-name=rv4_lead_sweep
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Same arithmetic as the hit sweep: QOS normal caps the user at cpu=128, so 32 CPUs per
# array task is four concurrent tasks. Submit with %3 to leave a shard's worth free for
# short jobs -- the hit sweep took the whole cap and left an 11-second test job queued
# behind it for two hours.
#SBATCH --cpus-per-task=32
# MEASURED, not estimated. Job 500416 ran 6 concurrent runs and peaked at 10.67 GiB
# (sacct MaxRSS 11189112K) against the 56G it reserved -- 19% of the reservation. That is
# ~1.78 GiB per concurrent run, which matches the 1.75 GiB estimated from jobs
# 500290-500292. MAX_WORKERS is capped at 9 by VRAM (see --gres), so the true worst case
# is 9 x 1.78 x 1.3 = 21 GiB, not the 18-run figure the old note assumed.
#
# Reserving 56G on a node whose GPUs are the scarce resource does not slow anyone else
# down, but it does make this job less backfillable and it misreports what the sweep
# needs. Set explicitly either way: DefMemPerCPU is 4000 MB here, so an implicit value
# silently tracks --cpus-per-task.
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
# VRAM is the binding constraint for Mol2Mol, not CPU. The transformer peaked at 1809 MiB
# (job 500292) against the hit RNN's 1361, and this A100 is the 40 GB card:
#   18 runs at once: 18 x 1809 MiB x 1.15 = 37.5 GB of 40 -- over the gate.
#    9 runs at once:  9 x 1809 MiB x 1.15 = 18.7 GB of 40 -- safe.
# So MAX_WORKERS is capped at 9 below, even when COMBOS_PER_TASK x N_SEEDS exceeds it.
# This is the one place where the hit sweep's "one worker per run" rule does not hold.
#
# WALLTIME. Measured, but the measurement does not mean what a single number suggests --
# read the second paragraph before sizing anything from it.
#
# Job 500401 ran 6 lead runs at 6 workers on 32 CPUs: 0.3347 s/call. Job 500367 ran hit at
# 0.1826 s/call at 9 workers on the same 32 CPUs. Those are NOT comparable: different
# worker counts, so the ratio mixes per-call docking cost with how much parallelism each
# had. (An earlier version of this note claimed "lead costs 1.38x per call" from jobs
# 500291/500292 and sized the walltime from it. That figure was wrong, and the ratio it
# was replaced with -- 1.83x -- is wrong in the same way.)
#
# The deeper problem is that s/call is not a constant for Mol2Mol at all. Job 500416 re-ran
# the SAME six runs at a 10x higher max_steps and measured 2.0762 s/call -- 6x worse -- not
# because docking slowed down but because most steps produced molecules already scored.
# Sampled-but-duplicate molecules cost GPU time and no budget, so the apparent per-call cost
# rises as the generator saturates its analogue space. Wall time per run is therefore driven
# by the duplication rate, which varies with temperature, distance_threshold and bucket_size
# -- three of this grid's five axes. Size shards from a screen at the SAME corner of the
# grid, never from a single global s/call.
#
# 7 h holds the 6-run screen (500416 used 3.5 h). It has NOT been shown to hold a 54-run
# sweep shard; that number is pending the exp-1/exp-11 screen (job 500428).
#SBATCH --time=7:00:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/rv4_lead_sweep/%A_%a.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/rv4_lead_sweep/%A_%a.err

set -euo pipefail

CONFIG="${CONFIG:-reinvent4/configs/lead_m2m.json}"
GRID="${GRID:-lead/hparams.yaml}"
BUDGET="${BUDGET:-1000}"

SHARD="${SLURM_ARRAY_TASK_ID:?this script must be submitted with --array}"
COMBOS_PER_TASK="${COMBOS_PER_TASK:-3}"
SEEDS="${SEEDS:-0 1 2}"
N_SEEDS=$(wc -w <<< "$SEEDS")
RANGE_START=$(( SHARD * COMBOS_PER_TASK ))
RANGE_END=$(( RANGE_START + COMBOS_PER_TASK ))

# Capped at 9 by VRAM -- see the --gres note above.
N_TASKS_PER_COMBO=6
WANT_WORKERS=$(( COMBOS_PER_TASK * N_SEEDS * N_TASKS_PER_COMBO ))
MAX_WORKERS="${MAX_WORKERS:-$(( WANT_WORKERS > 9 ? 9 : WANT_WORKERS ))}"

# PROJECT_ROOT defaults to the directory sbatch was run from, which is the repo root --
# machine-neutral, unlike the old $HOME/projects/PMO-Dock default. Everything else
# (scratch, interpreters, conda) comes from the machine profile; see _machine.sh.
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
SWEEP_ROOT="$SCRATCH_ROOT/results/sweeps/lead-${SLURM_ARRAY_JOB_ID:-local}"
export OUT_DIR="$SWEEP_ROOT/shard-${RANGE_START}-$(( RANGE_END - 1 ))"
export REINVENT_PRIOR_BASE="${REINVENT_PRIOR_BASE:-$SCRATCH_ROOT/large-assets/reinvent4/src/priors}"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"


export NUM_CPU_DOCK="${NUM_CPU_DOCK:-2}"

TARGETS="${TARGETS:-parp1 fa7 5ht1b}"
START_MOLS="${START_MOLS:-0 1}"

echo "host:    $(hostname)  job: ${SLURM_ARRAY_JOB_ID:-none}_${SHARD}"
echo "task:    lead   grid combinations [$RANGE_START,$RANGE_END)"
echo "tasks:   targets [$TARGETS] x start mols [$START_MOLS]   delta 0.6   budget $BUDGET"
echo "out:     $OUT_DIR"
echo "runner:  seeds [$SEEDS]  max_workers=$MAX_WORKERS (wanted $WANT_WORKERS, VRAM cap 9)"

cd "$PROJECT_ROOT"

# --- split guard -----------------------------------------------------------------------
# The lead split is by (target, start molecule), NOT by target: seed molecules 0 and 1 of
# parp1/fa7/5ht1b are validation, while seed molecule 2 of those same targets is HELD OUT,
# as is every molecule of braf and jak2. So a guard that checked only the target would
# wave through parp1 mol 2. Every pair this invocation will generate is checked.
"$REINVENT_PY" - $TARGETS -- $START_MOLS <<'PYCHECK' || exit 2
import sys
from benchmark.splits import LEAD_VALIDATION_TASKS, is_test_task

argv = sys.argv[1:]
split = argv.index("--")
targets, mols = argv[:split], [int(x) for x in argv[split + 1:]]

bad = []
for t in targets:
    for m in mols:
        if is_test_task("lead", target=t, seed_mol=m):
            bad.append(f"{t} mol {m} is HELD-OUT TEST")
        elif (t, m) not in LEAD_VALIDATION_TASKS:
            bad.append(f"{t} mol {m} is not a lead validation task")
if bad:
    sys.exit("REFUSING -- tuning on a held-out task invalidates the leaderboard row:\n  "
             + "\n  ".join(bad))
print(f"split check: {len(targets) * len(mols)} (target, start mol) pairs, all lead "
      f"validation tasks -- OK")
PYCHECK

# --- this task's own oracle --------------------------------------------------------------
PORT=$(( 5200 + SHARD ))
while ss -tln 2>/dev/null | grep -q ":${PORT} "; do
  PORT=$((PORT + 100))
done
ORACLE_URL="http://127.0.0.1:${PORT}"
ORACLE_LOG_DIR="$SCRATCH_ROOT/results/slurm_logs/rv4_lead_sweep"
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

START=$(date +%s)
set +e
"$REINVENT_PY" reinvent4/reinvent_lead_runner.py \
  --config_file "$CONFIG" \
  --generator mol2mol \
  --hparam_config "$GRID" \
  --search_range "$RANGE_START" "$RANGE_END" \
  --oracle_name $TARGETS \
  --start_mol_idx $START_MOLS \
  --seeds $SEEDS \
  --sim_thresholds 0.6 \
  --max_oracle_calls "$BUDGET" \
  --reward_type geam \
  --oracle_url "$ORACLE_URL" \
  --max_workers "$MAX_WORKERS" \
  "$@"
RC=$?
set -e
ELAPSED=$(( $(date +%s) - START ))

N_RUNS=$(( COMBOS_PER_TASK * N_SEEDS * N_TASKS_PER_COMBO ))
N_CALLS=$(( N_RUNS * BUDGET ))
echo
echo "shard $SHARD (combinations [$RANGE_START,$RANGE_END)) exit=$RC"
echo "  wall=${ELAPSED}s for $N_RUNS runs x $BUDGET calls"
echo "  per oracle call ($MAX_WORKERS workers, ${SLURM_CPUS_PER_TASK:-?} CPUs): $(awk -v e="$ELAPSED" -v n="$N_CALLS" 'BEGIN{printf "%.4f", e/n}') s"
echo "  compare 0.1826 s/call measured on hit array 500367 at this same 32-CPU/9-worker shape."
exit $RC
