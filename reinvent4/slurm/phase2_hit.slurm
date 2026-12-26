#!/bin/bash
# PHASE 2 (test / leaderboard) -- hit: 5 targets x seeds 0-9 x 3000 calls = 50 runs.
#   sbatch --array=3-4 reinvent4/slurm/phase2_hit.slurm
# One array task per target, 10 seeds inside it. A single target can be re-run alone:
#   sbatch --array=4 reinvent4/slurm/phase2_hit.slurm            # jak2
#   sbatch --array=4 reinvent4/slurm/phase2_hit.slurm --seeds 7  # just seed 7 of it
#
# CORRECTED 2026-12-05: the range is 3-4, NOT 0-4. Indices 0-2 are parp1, fa7 and 5ht1b --
# the hit VALIDATION targets the configuration was tuned on. Only braf and jak2 are held
# out (benchmark/splits.py). Submitting 0-4 would have reported tuning tasks as test
# numbers; the guard below now refuses those indices outright.
# (trailing args go to the runner and argparse takes the last --seeds, so a repair run
#  needs no edit to this file.)
#
# WHY FIVE TASKS OF 24 CPUs, and not one job or fifty.
#
# The shape barely matters and that is itself the measured result
# (reports/2026-12-04-arubani-port/05-oracle-saturation.md): ~16 oracle calls/s on ~128
# cores is the ceiling for real generated molecules, and 1, 2, 4 or 8 oracle processes and
# 8 separate 16-CPU jobs all landed within 2% of it. So the shape is chosen for the two
# things it DOES control -- queue position and blast radius -- under the two caps that
# bind here:
#   * QOS `normal` caps this ACCOUNT at cpu=128 across every running job;
#   * concurrency is min(cap / cpus-per-task, 8 A100s), so at fewer than 16 CPUs per task
#     the GPU count pins the width and the spare cores do nothing.
# 5 x 24 = 120 CPUs, deliberately not 128: job 500357 sat at QOSMaxCpuPerUserLimit behind
# an 8-CPU probe from another session, and the 8 spare cores let a smoke or probe job
# coexist with the leaderboard run instead of blocking it.
#SBATCH --job-name=reinvent4_p2_hit
#SBATCH --partition=research
#SBATCH --nodes=1
#SBATCH --ntasks=1
# 120 / 5 tasks. Demand check: the oracle sizes its own semaphore at 1.5 x 24 / 2 = 18
# docking slots, and on hit a qvina02 at exhaustiveness 1 uses ~1 core (measured by `ps`
# inside array 500310, 04-resource-utilisation.md section 1), so ~18 cores of docking plus
# 10 runner threads against 24 held. Array 500310 ran at 54.5% with the semaphore forced
# to 1.0x cores; that override is gone, so this should land far higher. Check it did.
#SBATCH --cpus-per-task=24
# Measured, not modelled: sacct MaxRSS for the whole batch step including the oracle and
# its Open Babel children was 1.68G at 1 worker (500290), 4.4G at 3 (500310), 6.1G at 4
# (500294) -- about 1.5G per concurrent run. 10 workers ~ 16G, x1.3 = 21G; 32G covers the
# 18 docking slots and the five different receptor grids. Explicit because DefMemPerCPU
# here is 4000 MB, so an implicit --mem would silently track --cpus-per-task.
#SBATCH --mem=32G
# One card for all 10 runs in this task. Job 500294's trace: 109 of 118 samples at 0% GPU
# utilisation, peak 11%, 4.5 GB of 40. 10 x 1361 MiB (peak RNN, job 500290) x 1.15 =
# 15.7 GB of 40 -- the packing gate in the experiment-design skill, with room to spare.
#SBATCH --gres=gpu:1
# MEASURED, three ways, all landing in 2.3-2.8 h for this task's 30,000 calls:
#   * job 500365, the probe, at exactly 24 CPUs on real generated molecules: parp1 at
#     3.018 calls/s => 9,940 s = 2.76 h. The closest thing to a direct measurement.
#   * array 500310: 8 shards x 9,000 calls in a 4,449 s window on 128 cores = 16.18
#     calls/s aggregate = 0.152 calls/s per core => 3.6 calls/s here => 2.3 h.
#   * job 500290's CPU cost, 4.32 CPU-s per call, at 55% utilisation => 2.8 h.
# 1.5 x 2.8 h = 4.2 h. 5 h, not 4.5, for one named reason: every hit timing in the repo is
# parp1's, and fa7 / 5ht1b / braf / jak2 have never been run. All four dock at
# exhaustiveness 1 so a large surprise is unlikely, but a TIMEOUT costs 30,000 oracle
# calls and there is no resume. That is the whole of the backfill-vs-safety trade here.
#SBATCH --time=5:00:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/reinvent4_p2_hit/%A_%a.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/reinvent4_p2_hit/%A_%a.err

set -euo pipefail

TARGETS=(parp1 fa7 5ht1b braf jak2)
SHARD="${SLURM_ARRAY_TASK_ID:?submit with --array=3-4}"
TARGET="${TARGETS[$SHARD]:?array index $SHARD is outside 0-4}"

SEEDS="${SEEDS:-0 1 2 3 4 5 6 7 8 9}"
BUDGET="${BUDGET:-3000}"
CONFIG="${CONFIG:-reinvent4/configs/hit.json}"
N_RUNS=$(wc -w <<< "$SEEDS")
# One worker per run: all 10 seeds of this target run concurrently against this task's own
# oracle, rather than in 10 sequential passes that would each leave the oracle idle.
MAX_WORKERS="${MAX_WORKERS:-$N_RUNS}"

TASK_LABEL=hit
SHARD_NAME="$TARGET"
# PROJECT_ROOT defaults to the directory sbatch was run from, which is the repo root --
# machine-neutral, unlike the old $HOME/projects/PMO-Dock default. Everything else
# (scratch, interpreters, conda) comes from the machine profile; see _machine.sh.
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
source "$PROJECT_ROOT/reinvent4/slurm/_phase2_common.sh"

p2_setup_env
p2_assert_test_task hit --target "$TARGET"
# BEST_HPARAMS.md: REINVENT4 / Hit -> sigma=128, batch_size=32, bucket_size=3000, reward geam.
# CORRECTED 2026-12-09: this line said bucket_size=25 and would have aborted every Phase 2
# hit job at the assertion, because hit.json has held 3000 since the 2026-12-05 selection
# (exp-1, not exp-0). The guard was right to be loud; the value inside it was the stale
# one. bucket_size=3000 equals the budget, so the Murcko bucket can never fill and the
# diversity filter is inert by construction -- which is why freezing it costs nothing.
p2_assert_frozen_config "$CONFIG" 128 32 3000
p2_start_oracle 5200
echo "runner:  $TARGET  seeds [$SEEDS]  budget $BUDGET  max_workers $MAX_WORKERS"
echo

START=$(date +%s)
# Not under `set -e`: a non-zero runner exit is a result to verify and report, not a crash
# that should skip the verification block.
set +e
"$REINVENT_PY" reinvent4/reinvent_hit_runner.py \
  --config_file "$CONFIG" \
  --oracle_name "$TARGET" \
  --seeds $SEEDS \
  --max_oracle_calls "$BUDGET" \
  --reward_type geam \
  --oracle_url "$DOCKING_VINA_URL" \
  --max_workers "$MAX_WORKERS" \
  "$@"
RC=$?
set -e

p2_verify "$N_RUNS" "$BUDGET" "$(( $(date +%s) - START ))" "$RC"
