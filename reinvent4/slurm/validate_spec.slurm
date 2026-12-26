#!/bin/bash
# SPEC VALIDATION at the frozen configuration -- the two held-in antitarget pairs.
#   sbatch --array=0-1 reinvent4/slurm/validate_spec.slurm
# One array task per pair, 3 seeds inside it:
#   index 0 = 6nzp_7uyt, index 1 = 6nzp_5ut5   (benchmark/splits.py)
#
# WHY THIS FILE EXISTS, AND WHAT IT IS NOT.
#
# It is NOT a hyperparameter sweep. Spec's own grid was deliberately never run: at 14.7x
# hit's per-call cost a 12-combination spec sweep costs more than the entire test
# programme, and the 2026-12-05 cost decision took that trade with the evidence then
# available. The 2026-12-09 re-analysis of the completed hit grid (360 runs, job 428498)
# strengthens it -- no axis of that grid moves the hit rate at all, so a spec sweep over
# the same three axes would be expected to return nothing for 27-60 machine-hours.
#
# What it IS: spec has **no validation numbers of any kind**. Its row in BEST_HPARAMS.md
# was inherited from hit, and the paper's protocol reports what a configuration does on
# the validation tasks of its own category. Six runs at the frozen configuration give
# that, at 1/8 the cost of a sweep, and they are also the only way to find out whether
# REINVENT4 scores anything at all on spec before 9 test runs are spent discovering it.
#
# The split guard here is the mirror of the Phase 2 one: this script refuses a TEST
# antitarget, and `p2_assert_validation_task` checks positive membership in the validation
# tuple rather than negating is_test_task -- a typo must not pass as a validation task.
#SBATCH --job-name=reinvent4_val_spec
#SBATCH --partition=research
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Same shape as phase2_spec.slurm, for the same reasons and so the two are comparable:
# a validation number produced on a different CPU count than the test numbers would be
# one more thing to argue about. Spec docks 4x per molecule (1 target + 3 stochastic
# antitarget repeats, docking.py:359) at exhaustiveness 8, so it is CPU-bound in a way
# hit is not and takes the wider task.
#SBATCH --cpus-per-task=64
# Peak RSS is 1.75 GiB per run (jobs 500290-500292, budget-independent). 3 workers x 1.75
# x 1.3 = 6.8 GiB; 24G covers the oracle's docking slots and the two receptor grids.
# Explicit because DefMemPerCPU is 4000 MB here, so an implicit --mem tracks the CPU count.
#SBATCH --mem=24G
# One card for all 3 runs in this task: job 500294 traced 109 of 118 samples at 0% GPU.
#SBATCH --gres=gpu:1
# 3 runs x 3000 calls = 9000 calls. At the 2.3075 s/call that phase2_spec.slurm records
# for 64 cores, that is 20,768 s = 5.8 h. 9 h is that x1.55, the same margin phase2_spec
# reserves, and for the same reason: a TIMEOUT costs 9000 oracle calls and there is no
# resume. 7uyt is the only spec pair ever run on any machine (job 500291, budget 300), so
# 5ut5's cost is an assumption, not a measurement -- check the sizing feedback below and
# re-size from it.
#SBATCH --time=9:00:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/reinvent4_val_spec/%A_%a.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/reinvent4_val_spec/%A_%a.err

set -euo pipefail

PAIRS=(6nzp_7uyt 6nzp_5ut5)
SHARD="${SLURM_ARRAY_TASK_ID:?submit with --array=0-1}"
PAIR="${PAIRS[$SHARD]:?array index $SHARD is outside 0-1}"

SEEDS="${SEEDS:-0 1 2}"
BUDGET="${BUDGET:-3000}"
CONFIG="${CONFIG:-reinvent4/configs/spec.json}"
N_RUNS=$(wc -w <<< "$SEEDS")
MAX_WORKERS="${MAX_WORKERS:-$N_RUNS}"

# Deliberately not "spec": the output tree must not be mistaken for leaderboard runs by
# anything that globs results/phase2/spec-*.
TASK_LABEL=spec-validation
SHARD_NAME="$PAIR"
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
source "$PROJECT_ROOT/reinvent4/slurm/_phase2_common.sh"

p2_setup_env
p2_assert_validation_task spec --antitarget "${PAIR#6nzp_}"
# The same frozen row the test runs will use -- that is the point of running these.
p2_assert_frozen_config "$CONFIG" 128 32 3000
p2_start_oracle 5600
echo "runner:  $PAIR  seeds [$SEEDS]  budget $BUDGET  max_workers $MAX_WORKERS"
echo

START=$(date +%s)
set +e
"$REINVENT_PY" reinvent4/reinvent_hit_runner.py \
  --config_file "$CONFIG" \
  --oracle_name "$PAIR" \
  --seeds $SEEDS \
  --max_oracle_calls "$BUDGET" \
  --reward_type geam \
  --oracle_url "$DOCKING_VINA_URL" \
  --max_workers "$MAX_WORKERS" \
  "$@"
RC=$?
set -e

p2_verify "$N_RUNS" "$BUDGET" "$(( $(date +%s) - START ))" "$RC"
