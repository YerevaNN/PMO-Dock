#!/bin/bash
# PHASE 2 (test / leaderboard) -- lead, Mol2Mol: the NINE HELD-OUT (target, start
# molecule) pairs x seeds 0-2 x 1000 calls = 27 runs, at delta = 0.6.
#   sbatch --array=0-4 reinvent4/slurm/phase2_lead_m2m.slurm
# One array task per target. The shards are deliberately uneven, because the split is:
#   parp1, fa7, 5ht1b -> start molecule 2 only      (3 runs each)
#   braf, jak2        -> start molecules 0, 1, 2    (9 runs each)
#
# CORRECTED 2026-12-05. This script used to run 5 targets x 3 molecules x 2 thresholds =
# 90 runs. That was wrong twice over. Seed molecules 0 and 1 of parp1/fa7/5ht1b are
# VALIDATION tasks -- the ones the configuration is tuned on -- so reporting them as test
# numbers is a leak, and the lead split is by (target, start molecule), not by target.
# And delta = 0.4 is a transfer study (paper appendix F.3, which reports that
# configurations tuned at 0.4 do not reliably transfer to 0.6); it appears in no
# leaderboard column, so running it doubled the cost for nothing. The split now comes
# from benchmark/splits.py and is enforced below rather than written out by hand.
#
# BLOCKED UNTIL THE LEAD CONFIGURATION IS FROZEN. BEST_HPARAMS.md's REINVENT4 lead row is
# *pending* -- the lead validation sweep has not run (07-validation-to-leaderboard.md).
# This script refuses to start without PHASE2_LEAD_CONFIG_FROZEN=1, so it cannot quietly
# mint a leaderboard number at an unchosen configuration. Clear the flag only after the
# sweep has picked one and BEST_HPARAMS.md records it.
#SBATCH --job-name=reinvent4_p2_lead_m2m
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
# 120 / 5 tasks; same cap arithmetic as phase2_hit.slurm -- concurrency is
# min(128 / cpus-per-task, 8 cards), so below 16 CPUs per task the GPU count pins the
# width and the freed cores buy nothing.
#SBATCH --cpus-per-task=24
# 9 concurrent runs x ~1.5G per run (the slope measured across jobs 500290/500310/500294)
# x 1.3 = 17.6G plus the oracle's 18 docking slots. Mol2Mol had the LOWEST host RSS of the
# three pilots (1.59 GiB, job 500292) -- its extra footprint is on the GPU, not here.
#SBATCH --mem=32G
# THIS is the line the worker count is set by, and the only place in Phase 2 where VRAM is
# the binding constraint rather than a formality. Mol2Mol's transformer peaked at 1809 MiB
# (job 500292) against the RNN's 1361. The A100 here is 40 GB, not 80:
#   18 runs at once: 18 x 1809 MiB x 1.15 = 37.5 GB of 40 -- over the packing gate.
#    9 runs at once:  9 x 1809 MiB x 1.15 = 18.7 GB of 40 -- safe, so MAX_WORKERS is 9.
# Nine runs x batch 64 is 576 molecules in flight, still past the ~256-molecule knee in
# 05-oracle-saturation.md section 1, so halving the workers does not cost throughput.
#SBATCH --gres=gpu:1
# EXTRAPOLATED from job 500292, which is the only Mol2Mol timing that exists: TotalCPU
# 815.9 s / 300 calls = 2.72 CPU-s per call. 18,000 calls per task is then 48,960 CPU-s;
# at 24 cores and 55% utilisation, 3,700 s = 1.0 h. Sized instead against hit's heavier
# 4.32 CPU-s/call in case Mol2Mol analogues dock slower than de-novo molecules: 5,900 s =
# 1.6 h, x 1.5 = 2.5 h, rounded to 3 h. Two waves of 9 workers are already in that number.
# Job 500362 is the first Mol2Mol run at the real 1000-call budget; read its wall-clock
# and replace this paragraph with a measurement.
#SBATCH --time=3:00:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_p2_lead_m2m/%A_%a.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_p2_lead_m2m/%A_%a.err

set -euo pipefail

if [[ "${PHASE2_LEAD_CONFIG_FROZEN:-0}" != "1" ]]; then
  echo "REFUSING TO RUN: BEST_HPARAMS.md's REINVENT4 lead row is 'pending' -- the lead" >&2
  echo "validation sweep has not chosen a configuration, so this would produce a" >&2
  echo "leaderboard number for settings nobody picked." >&2
  echo "Once the sweep has run and BEST_HPARAMS.md records the pick, update the" >&2
  echo "p2_assert_frozen_config line below and submit with:" >&2
  echo "  PHASE2_LEAD_CONFIG_FROZEN=1 sbatch --array=0-4 $0" >&2
  exit 2
fi

TARGETS=(parp1 fa7 5ht1b braf jak2)
SHARD="${SLURM_ARRAY_TASK_ID:?submit with --array=0-4}"
TARGET="${TARGETS[$SHARD]:?array index $SHARD is outside 0-4}"

# The held-out start molecules for THIS target, read from benchmark/splits.py rather than
# written out here, so the script cannot drift from the split the tests pin.
# PROJECT_ROOT defaults to the directory sbatch was run from, which is the repo root --
# machine-neutral, unlike the old $HOME/projects/PMO-Dock default. Everything else
# (scratch, interpreters, conda) comes from the machine profile; see _machine.sh.
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
START_MOLS="${START_MOLS:-$(cd "$PROJECT_ROOT" && PYTHONPATH="$PROJECT_ROOT" \
  "$REINVENT_PY" -c \
  "from benchmark.splits import LEAD_TEST_TASKS
print(' '.join(str(m) for t, m in sorted(LEAD_TEST_TASKS) if t == '$TARGET'))")}"
[[ -n "$START_MOLS" ]] || { echo "no held-out start molecules for $TARGET" >&2; exit 2; }

# delta = 0.6 only; see the header. Overridable for an ablation, never for a leaderboard row.
SIM_THRESHOLDS="${SIM_THRESHOLDS:-0.6}"
SEEDS="${SEEDS:-0 1 2}"
BUDGET="${BUDGET:-1000}"
CONFIG="${CONFIG:-reinvent4/configs/lead_m2m.json}"
N_RUNS=$(( $(wc -w <<< "$START_MOLS") * $(wc -w <<< "$SIM_THRESHOLDS") * $(wc -w <<< "$SEEDS") ))
# 9, not N_RUNS: the VRAM gate above, not the oracle, sets this one.
MAX_WORKERS="${MAX_WORKERS:-9}"

TASK_LABEL=lead_m2m
SHARD_NAME="$TARGET"
source "$PROJECT_ROOT/reinvent4/slurm/_phase2_common.sh"

p2_setup_env

# Phase 2 is the mirror image of the sweep guard: there, only validation tasks were
# allowed; here, only HELD-OUT tasks are.
p2_assert_test_task lead --target "$TARGET" --seed-mols "$START_MOLS"
# Replace "- - -" with the frozen lead row from BEST_HPARAMS.md when the sweep has picked
# one; "-" means "this field is not pinned" and is here only because the row is pending.
p2_assert_frozen_config "$CONFIG" "${LEAD_SIGMA:--}" "${LEAD_BATCH:--}" "${LEAD_BUCKET:--}"
p2_start_oracle 5400
echo "runner:  $TARGET  mols [$START_MOLS]  sim [$SIM_THRESHOLDS]  seeds [$SEEDS]"
echo "         budget $BUDGET  runs $N_RUNS  max_workers $MAX_WORKERS (VRAM-gated)"
echo

START=$(date +%s)
set +e
"$REINVENT_PY" reinvent4/reinvent_lead_runner.py \
  --config_file "$CONFIG" \
  --generator mol2mol \
  --oracle_name "$TARGET" \
  --start_mol_idx $START_MOLS \
  --sim_thresholds $SIM_THRESHOLDS \
  --seeds $SEEDS \
  --max_oracle_calls "$BUDGET" \
  --reward_type geam \
  --oracle_url "$DOCKING_VINA_URL" \
  --max_workers "$MAX_WORKERS" \
  "$@"
RC=$?
set -e

p2_verify "$N_RUNS" "$BUDGET" "$(( $(date +%s) - START ))" "$RC"
