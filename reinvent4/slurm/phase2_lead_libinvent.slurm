#!/bin/bash
# PHASE 2 (test / leaderboard) -- lead, LibInvent: 14 of the 15 (target, start molecule)
# pairs x 2 similarity thresholds (0.4, 0.6) x seeds 0-2 x 1000 calls = 84 runs.
#   sbatch --array=0-4 reinvent4/slurm/phase2_lead_libinvent.slurm
#
# WHY 14 AND NOT 15, and how this file expresses it. 5ht1b start molecule 2 has no
# R-groups: its Bemis-Murcko scaffold covers the whole molecule, so there is nothing for
# LibInvent to decorate and reinvent_lead_runner.py:scaffold_with_attachment_points
# raises. Verified here rather than assumed -- the scaffold builder was run over all 15
# (target, index) pairs on 2026-12-05 and exactly one failed, 5ht1b index 2, with the
# other 14 producing scaffolds with 1-4 attachment points.
#
# The runner CLI takes --oracle_name and --start_mol_idx as lists and crosses them, so it
# cannot express "15 minus one cell" in a single invocation. Sharding by TARGET makes the
# exclusion fall out for free: the 5ht1b task simply gets --start_mol_idx 0 1. No CLI
# change, no --skip flag, and the asymmetry is visible in one line below instead of hidden
# in an argument list. The cost is an uneven array -- four tasks of 18 runs and one of 12.
#
# Report lead LibInvent on 14 of 15 and say so (04-experiment-plan.md). Do not average it
# against Mol2Mol's 15 without the note.
#
# BLOCKED UNTIL THE LEAD CONFIGURATION IS FROZEN -- same gate as phase2_lead_m2m.slurm.
#SBATCH --job-name=reinvent4_p2_lead_libinvent
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
# 120 / 5 tasks; concurrency is min(128 / cpus-per-task, 8 cards), so the cap and the card
# count coincide at ~16 CPUs and nothing is gained by asking for less.
#SBATCH --cpus-per-task=24
# 9 concurrent runs x ~1.5G per run x 1.3 = 17.6G plus the oracle's 18 docking slots.
# EXTRAPOLATED: LibInvent's host RSS has never been measured. The three generators that
# have been (jobs 500290-500292) sat within 1.59-1.75 GiB of each other regardless of
# architecture and were budget-independent, so 32G carries a wide margin over that band.
#SBATCH --mem=32G
# UNMEASURED VRAM. LibInvent's prior is RNN-based, so ~1361 MiB (job 500290) is the
# expectation and Mol2Mol's 1809 MiB the conservative bound: 9 x 1809 x 1.15 = 18.7 GB of
# the A100's 40. MAX_WORKERS is held at 9 for that reason even though the oracle could
# feed more -- raise it only after the smoke run below reports actual GPU memory.
#SBATCH --gres=gpu:1
# EXTRAPOLATED, and the weakest number in Phase 2: there is no LibInvent pilot at all.
# Sized from the heavier of the two measured de-novo-ish generators, hit's 4.32 CPU-s per
# call (job 500290): 18,000 calls x 4.32 = 77,760 CPU-s, at 24 cores and 55% utilisation
# = 5,900 s = 1.6 h, x1.5 = 2.5 h. 4 h, not 3, because the margin is on an extrapolation
# rather than a measurement, and because LibInvent decorates a scaffold -- its molecules
# may be larger than the hit RNN's, and gen_3d cost scales with molecular complexity
# (05-oracle-saturation.md section 2, where real molecules ran 2.2-2.6x slower than the
# built-in pool for exactly that reason).
#
# RUN A SMOKE FIRST. Every other Phase 2 row rests on a pilot; this one does not. One
# 300-call LibInvent run costs ~2 minutes and turns this paragraph into a measurement:
#   RUNNER=reinvent4/reinvent_lead_runner.py \
#   CONFIG=reinvent4/configs/lead_libinvent.json TASK_NAME=lead.sim_06 TARGET=parp1 \
#     sbatch reinvent4/slurm/smoke.slurm --generator libinvent \
#       --start_mol_idx 0 --sim_thresholds 0.6
#SBATCH --time=4:00:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_p2_lead_libinvent/%A_%a.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_p2_lead_libinvent/%A_%a.err

set -euo pipefail

if [[ "${PHASE2_LEAD_CONFIG_FROZEN:-0}" != "1" ]]; then
  echo "REFUSING TO RUN: BEST_HPARAMS.md's REINVENT4 lead row is 'pending' -- the lead" >&2
  echo "validation sweep has not chosen a configuration, so this would produce a" >&2
  echo "leaderboard number for settings nobody picked." >&2
  echo "  PHASE2_LEAD_CONFIG_FROZEN=1 sbatch --array=0-4 $0" >&2
  exit 2
fi

TARGETS=(parp1 fa7 5ht1b braf jak2)
SHARD="${SLURM_ARRAY_TASK_ID:?submit with --array=0-4}"
TARGET="${TARGETS[$SHARD]:?array index $SHARD is outside 0-4}"

# The whole 14-of-15 exclusion, in one line.
if [[ "$TARGET" == "5ht1b" ]]; then
  START_MOLS="${START_MOLS:-0 1}"   # index 2 has no R-groups; Mol2Mol covers it, LibInvent cannot
else
  START_MOLS="${START_MOLS:-0 1 2}"
fi

SIM_THRESHOLDS="${SIM_THRESHOLDS:-0.4 0.6}"
SEEDS="${SEEDS:-0 1 2}"
BUDGET="${BUDGET:-1000}"
CONFIG="${CONFIG:-reinvent4/configs/lead_libinvent.json}"
N_RUNS=$(( $(wc -w <<< "$START_MOLS") * $(wc -w <<< "$SIM_THRESHOLDS") * $(wc -w <<< "$SEEDS") ))
MAX_WORKERS="${MAX_WORKERS:-9}"

TASK_LABEL=lead_libinvent
SHARD_NAME="$TARGET"
# PROJECT_ROOT defaults to the directory sbatch was run from, which is the repo root --
# machine-neutral, unlike the old $HOME/projects/PMO-Dock default. Everything else
# (scratch, interpreters, conda) comes from the machine profile; see _machine.sh.
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
source "$PROJECT_ROOT/reinvent4/slurm/_phase2_common.sh"

p2_setup_env
p2_assert_frozen_config "$CONFIG" "${LEAD_SIGMA:--}" "${LEAD_BATCH:--}" "${LEAD_BUCKET:--}"
p2_start_oracle 5500
echo "runner:  $TARGET  mols [$START_MOLS]  sim [$SIM_THRESHOLDS]  seeds [$SEEDS]"
echo "         budget $BUDGET  runs $N_RUNS  max_workers $MAX_WORKERS"
echo

START=$(date +%s)
set +e
"$REINVENT_PY" reinvent4/reinvent_lead_runner.py \
  --config_file "$CONFIG" \
  --generator libinvent \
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
