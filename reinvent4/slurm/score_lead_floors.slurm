#!/bin/bash
# Score the lead VALIDATION grid under the benchmark's hit floor AND under the seed's own
# docking score, side by side.
#
#   sbatch reinvent4/slurm/score_lead_floors.slurm 435534 436257
#
# The seed floor is a DIAGNOSTIC, not a second leaderboard. It exists because job 437378
# measured that no lead seed clears its own target's hit floor, so the benchmark rule asks
# a lead run to beat a bar its own starting molecule fails. Both columns come from one
# code path (analyze_lead_screen.score_run with a `floor` argument) so they cannot drift.
#
# CPU-only: it reads history.csv files and computes no docking.
#SBATCH --job-name=rv4_lead_floors
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_lead_floors/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_lead_floors/%j.err

set -euo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"
cd "$PROJECT_ROOT"

BUDGET="${BUDGET:-1000}"

if [[ -n "${ROOTS:-}" ]]; then
  read -r -a roots <<< "$ROOTS"
  echo "scoring ${#roots[@]} explicit root(s): $ROOTS"
else
  (( $# )) || { echo "usage: sbatch $0 <grid job id> [more ids...]   (or set ROOTS=)" >&2; exit 2; }
  roots=()
  for job in "$@"; do
    hit=0
    for cand in "$SCRATCH_ROOT/results/sweeps/lead-$job" \
                "$SCRATCH_ROOT"/results/sweeps/lead-*-"$job"; do
      [[ -d "$cand" ]] || continue
      roots+=("$cand/shard-*")
      hit=1
    done
    (( hit )) || { echo "FAIL: no sweep tree for job $job under $SCRATCH_ROOT/results/sweeps" >&2; exit 2; }
  done
  echo "pooling ${#roots[@]} submission(s): $*"
fi

"$REINVENT_PY" reinvent4/tools/score_lead_floors.py \
  --roots "${roots[@]}" \
  --budget "$BUDGET"
