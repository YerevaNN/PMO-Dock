#!/bin/bash
# PHASE 2 (test / leaderboard) -- spec: the THREE HELD-OUT antitarget pairs x seeds 0-2
# x 3000 calls = 9 runs, 27,000 calls. The most expensive thing in the benchmark.
#   sbatch --array=2-4 reinvent4/slurm/phase2_spec.slurm
# One array task per antitarget pair. A pair can be re-run alone:
#   sbatch --array=3 reinvent4/slurm/phase2_spec.slurm            # 6nzp_4l00
#   sbatch --array=3 reinvent4/slurm/phase2_spec.slurm --seeds 1  # just seed 1 of it
#
# CORRECTED 2026-12-05: the range is 2-4, NOT 0-4. Indices 0 and 1 are 7uyt and 5ut5, the
# spec VALIDATION antitargets (benchmark/splits.py). They are also the two that no sweep
# ever ran, since spec's configuration was inherited from hit -- so including them would
# have added 18,000 of the benchmark's most expensive oracle calls for columns that do not
# exist. The guard below refuses them.
#
# THE SPLIT, decided here. 02-sizing-pilots.md recommended one job per antitarget pair
# instead of spec.slurm's single `--time=3-12:00:00` reservation, and left the call to the
# user. TAKEN, for three reasons that the later measurements sharpen rather than weaken:
#
#   1. It costs nothing. 05-oracle-saturation.md measured 8 separate 16-CPU jobs at 16.18
#      calls/s against 16.0-16.2 for 1, 2, 4 and 8 oracle processes inside ONE allocation.
#      Splitting a fixed amount of oracle work across jobs is free on this machine.
#   2. It cuts blast radius by 5x. These are leaderboard numbers with no resume path: a
#      TIMEOUT or a node event in the single-job shape loses all 45,000 calls -- about
#      1500 core-hours. Per pair it loses 9,000.
#   3. It backfills. gauss currently holds 100 of the node's 256 CPUs with a second
#      100-CPU 12-day job queued behind it; a 3.5-day 120-CPU reservation queues behind
#      that, five ~1-day 24-CPU tasks fit in the gap beside it.
#
# WHAT THE SPLIT DOES NOT BUY: wall-clock. Spec is ~80% of Phase 2's total CPU work and
# the QOS cap is 128 CPUs, so all of spec takes ~17-23 h however it is carved. The split
# changes when it starts and what a failure costs, not how long it runs.
#SBATCH --job-name=reinvent4_p2_spec
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
# 120 / 5 tasks, same 120-not-128 headroom argument as phase2_hit.slurm. Unlike hit, spec
# docks at exhaustiveness 8, where `--cpu 2` plausibly DOES use two cores -- 04-resource-
# utilisation.md section 1 says so explicitly and says it was not measured. Job 500291's
# own accounting is the evidence that these cores get used: TotalCPU 10:07:48 over
# Elapsed 25:51 x 32 CPUs = 73.5% utilisation, against hit's 54.5%.
#SBATCH --cpus-per-task=24
# 3 concurrent runs x ~1.5G (the per-run slope measured across jobs 500290/500310/500294)
# x 1.3 = 6G, plus the oracle holding 18 docking slots and both receptors' grids. Job
# 500291's whole batch step peaked at 1.83G at one worker. 24G is generous and still only
# 120G of the 500G QOS memory cap across the five tasks. Explicit: DefMemPerCPU is 4000MB.
#SBATCH --mem=24G
# 3 RNN runs on one card: 3 x 1359 MiB (job 500291) x 1.15 = 4.7 GB of 40, and the GPU
# trace for this workload is 0-11% utilisation (job 500294). Packing is free.
#SBATCH --gres=gpu:1
# MEASURED, by two independent routes that agree to 3%.
#   (a) Job 500291 (budget 300, one worker, 32 CPUs): 5.157 s per spec call. Scaled to
#       this task's 24 cores: 5.157 x 32/24 = 6.88 s/call.
#   (b) Job 500365, the dedicated probe, at exactly 24 CPUs on real generated molecules:
#       6nzp alone (exhaustiveness 8) 1.773 s/call. A spec call is that dock plus three
#       seeded antitarget repeats (docking.py:359), so ~4x that leg => ~7.1 s/call.
# Take 7.0 s/call: 9,000 calls = 63,000 s = 17.5 h. x1.5 = 26 h.
#   Sanity bound from CPU-seconds: job 500291's TotalCPU is 121.6 CPU-s per spec call;
#   9,000 x 121.6 / 24 cores is 12.7 h at 100% utilisation and 23.0 h at hit's poor 54.5%,
#   so 26 h also clears the pessimistic end of that calculation.
# This is still the one place in Phase 2 where queue position is traded for walltime
# safety -- spec is ~80% of the programme's compute and there is no resume -- but it is
# now a 1.5x margin on a measurement rather than a guess at a multi-day reservation.
# OUTSTANDING: job 500365's 7uyt leg (the 3-repeat antitarget cost) had not printed when
# this was written. If it makes the antitarget leg much more than 3x the 6nzp leg, raise
# this line before submitting.
#SBATCH --time=1-02:00:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_p2_spec/%A_%a.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_p2_spec/%A_%a.err

set -euo pipefail

PAIRS=(6nzp_7uyt 6nzp_5ut5 6nzp_7uyw 6nzp_4l00 6nzp_5khw)
SHARD="${SLURM_ARRAY_TASK_ID:?submit with --array=2-4}"
PAIR="${PAIRS[$SHARD]:?array index $SHARD is outside 0-4}"

SEEDS="${SEEDS:-0 1 2}"
BUDGET="${BUDGET:-3000}"
CONFIG="${CONFIG:-reinvent4/configs/spec.json}"
N_RUNS=$(wc -w <<< "$SEEDS")
MAX_WORKERS="${MAX_WORKERS:-$N_RUNS}"

TASK_LABEL=spec
SHARD_NAME="$PAIR"
export PROJECT_ROOT="${PROJECT_ROOT:-$HOME/projects/PMO-Dock}"
source "$PROJECT_ROOT/reinvent4/slurm/_phase2_common.sh"

p2_setup_env
# PAIR is "6nzp_<antitarget>"; the split is keyed on the antitarget alone.
p2_assert_test_task spec --antitarget "${PAIR#6nzp_}"
# BEST_HPARAMS.md: REINVENT4 / Spec -> sigma=128, batch_size=32, bucket_size=25, reward
# geam -- INHERITED from hit, not validated (07-validation-to-leaderboard.md, Decision 1).
# The assertion pins what the leaderboard row claims; it does not endorse the inheritance.
p2_assert_frozen_config "$CONFIG" 128 32 25
p2_start_oracle 5300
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
