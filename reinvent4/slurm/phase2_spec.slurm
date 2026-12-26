#!/bin/bash
# PHASE 2 (test / leaderboard) -- spec: the THREE HELD-OUT antitarget pairs x seeds 0-2
# x 3000 calls = 9 runs, 27,000 calls. The most expensive thing in the benchmark.
#   sbatch --array=2-4 reinvent4/slurm/phase2_spec.slurm          # on yerevann-cluster
#   sbatch --array=2-4%2 reinvent4/slurm/phase2_spec.slurm         # on arubani
# THE THROTTLE IS MACHINE-SPECIFIC. On `arubani` the %2 is required: each task takes 64
# CPUs and three at once would be 192 against that machine's QOS cap of cpu=128. On
# `yerevann-cluster` there is no CPU cap on the `researcher` QOS at all -- the binding
# limit is gres/gpu=14 -- and the `research` partition holds 8 nodes of 224 cores with
# roughly 1100 idle, so all three tasks fit in one wave and the throttle only lengthens
# the run. Checked 2026-12-09 with `sacctmgr show qos` and `sinfo -p research -o '%n %C'`;
# re-check it rather than trusting this line on a machine you have not looked at.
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
# the QOS cap is 128 CPUs, so all of spec takes ~11.5 h however it is carved (measured,
# job 500431; the ~17-23 h written here before 2026-12-06 came from a 7.0 s/call estimate
# that measurement has since cut to 2.3 s at 64 cores). The split changes when it starts
# and what a failure costs, not how long it runs.
#SBATCH --job-name=reinvent4_p2_spec
#SBATCH --partition=research
#SBATCH --nodes=1
#SBATCH --ntasks=1
# 64, RAISED from 24 on 2026-12-06, and the reason is GPU-hours rather than wall-clock.
#
# Spec is CPU-bound on docking but holds a GPU the whole time for occasional sampling (GPU
# utilisation 0-11%, job 500294). On this node the eight A100s are the scarce resource --
# job 500428 waited days for one while 108 CPUs sat idle -- so every hour a spec task runs
# is an hour a GPU is unavailable to anyone, whether or not it is being used.
#
# So buy the wall time with cores, which are free here, instead of GPU-hours, which are
# not. Job 500431 measured whether that works, re-running probe 500365 at 64 cores with
# the load scaled to match (CLIENTS=6, 192 in flight against ~48 docking slots):
#
#   call type                  24 cores   64 cores   speedup   efficiency vs 2.67x cores
#   hit (parp1, exh 1)           0.3314     0.1129     2.94x        110%
#   spec on-target (6nzp)        1.7734     0.6547     2.71x        102%
#   antitarget (7uyt, x3)        4.0417     1.5663     2.58x         97%
#   antitarget (4l00, x3)        3.8715     1.6528     2.34x         88%
#   ONE spec call                5.6449     2.3075     2.45x         92%
#
# 92% of linear on a spec call. Phase 2 spec accordingly:
#
#              per array task   concurrent (128-CPU cap)   wall     GPU-hours
#   24 cores      14.11 h            5                    14.1 h      42.3
#   64 cores       5.77 h            2                    11.5 h      17.3
#
# 2.4x fewer GPU-hours AND less wall-clock. On arubani the cost is that only two tasks fit
# the QOS cap at once; on yerevann-cluster all three do -- see the usage lines at the top.
#
# Caveat, stated because it weakens the number: core count and load shape were raised
# together (clients 2->6), so this measures a SHAPE, not core count in isolation. The hit
# leg came out super-linear at 110%, which means the 24-core point was somewhat under-fed
# and the true core-only scaling is below these figures. The shape comparison is the one
# that matters for choosing a job size, but do not quote 92% as a scaling law.
#SBATCH --cpus-per-task=64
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
# RESOLVED 2026-12-06 -- the OUTSTANDING item below is answered, and downward.
#
# That item asked whether the antitarget's 3-repeat leg costs much more than 3x the 6nzp
# leg, which would have required raising this line. Job 500365 printed it: 7uyt 4.0417 s
# against 6nzp 1.7734 s is **2.28x**, BELOW the 3x the estimate assumed. A whole spec call
# measured end to end is 5.645 s at 24 cores, not the 7.0 s taken on faith, so the old
# 26 h carried a 1.84x margin rather than the 1.5x it claimed.
#
# At this task's 64 cores (see --cpus-per-task) one spec call is 2.3075 s, measured on job
# 500431. 3 seeds x 3000 calls = 9,000 calls x 2.3075 = 20,768 s = **5.77 h**. Take 9 h:
# a 1.56x margin on a direct measurement at this exact core count and load shape.
#   Sanity bound from CPU-seconds: job 500291's TotalCPU is 121.6 CPU-s per spec call;
#   9,000 x 121.6 / 64 cores is 4.75 h at 100% utilisation and 8.7 h at hit's poor 54.5%,
#   so 9 h still clears the pessimistic end of that calculation.
# Spec remains the one place in Phase 2 with no resume path, so the margin is deliberate;
# it is now 1.56x on a measurement instead of 1.5x on an estimate that was 24% high.
#SBATCH --time=9:00:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/reinvent4_p2_spec/%A_%a.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/reinvent4_p2_spec/%A_%a.err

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
# PROJECT_ROOT defaults to the directory sbatch was run from, which is the repo root --
# machine-neutral, unlike the old $HOME/projects/PMO-Dock default. Everything else
# (scratch, interpreters, conda) comes from the machine profile; see _machine.sh.
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
source "$PROJECT_ROOT/reinvent4/slurm/_phase2_common.sh"

p2_setup_env
# PAIR is "6nzp_<antitarget>"; the split is keyed on the antitarget alone.
p2_assert_test_task spec --antitarget "${PAIR#6nzp_}"
# BEST_HPARAMS.md: REINVENT4 / Spec -> sigma=128, batch_size=32, bucket_size=3000, reward
# geam -- INHERITED from hit, not validated (07-validation-to-leaderboard.md, Decision 1).
# The assertion pins what the leaderboard row claims; it does not endorse the inheritance.
# CORRECTED 2026-12-09, same stale value as phase2_hit.slurm: spec.json has held 3000
# since 2026-12-05. Since 2026-12-09 the inheritance is weaker still -- the 360-run hit
# sweep found no axis significant, so spec inherits hit's DEFAULT, not a selection. See
# reports/2026-12-08-yerevann-port/07-hit-sweep-at-ten-seeds.md.
p2_assert_frozen_config "$CONFIG" 128 32 3000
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
