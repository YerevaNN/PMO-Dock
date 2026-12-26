#!/bin/bash
# Score a finished Phase 2 tree. Read-only and CPU-only.
#
#   sbatch reinvent4/slurm/score_phase2.slurm hit  test       428510
#   sbatch reinvent4/slurm/score_phase2.slurm spec validation 428511
#   sbatch reinvent4/slurm/score_phase2.slurm spec test       428512
#
# The third argument is the array job id; the root is derived from it, because the label
# in the path is not the category: validate_spec.slurm writes under `spec-validation-<id>`
# precisely so nothing that globs `phase2/spec-*` can mistake validation runs for
# leaderboard runs. Pass ROOT= to override.
#SBATCH --job-name=rv4_score_p2
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_score_p2/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_score_p2/%j.err

set -uo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
set +e +o pipefail

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"

CATEGORY="${1:?usage: sbatch $0 <hit|spec> <test|validation> <array job id>}"
SPLIT="${2:?}"
JOB="${3:?}"
BUDGET="${BUDGET:-3000}"

if [[ -z "${ROOT:-}" ]]; then
  if [[ "$CATEGORY" == "spec" && "$SPLIT" == "validation" ]]; then
    ROOT="$SCRATCH_ROOT/results/phase2/spec-validation-$JOB"
  else
    ROOT="$SCRATCH_ROOT/results/phase2/$CATEGORY-$JOB"
  fi
fi

echo "category $CATEGORY   split $SPLIT   budget $BUDGET"
echo "root     $ROOT"
echo

"$REINVENT_PY" reinvent4/tools/score_phase2.py \
  --category "$CATEGORY" --split "$SPLIT" --root "$ROOT" --budget "$BUDGET"
rc=$?

echo
echo "exit $rc"
exit $rc
