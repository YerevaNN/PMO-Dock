#!/bin/bash
# Score a lead Phase 2 (test / leaderboard) array.
#
#   sbatch reinvent4/slurm/score_lead_phase2.slurm 436089
#   GENERATOR=m2m sbatch reinvent4/slurm/score_lead_phase2.slurm 463967
#   ROOT=/mnt/weka/$USER/results/phase2/lead_reinvent-436089 sbatch ... score_lead_phase2.slurm
#
# Separate from score_phase2.slurm, which handles hit and spec: lead's score is top-1
# docking among H-passers with a seed-score fallback, and that rule lives in
# analyze_lead_screen.score_run. See reinvent4/tools/score_lead_phase2.py.
#
# TWO RULES ARE PRINTED. Their order was SWAPPED on 2026-12-21, when the user dropped
# the per-target hit docking floor from the lead filter.
#   1. score_lead_qedsa.py  -- H is QED, SA and similarity. THIS IS THE LEAD METRIC.
#      It is also the rule the Mol2Mol configuration was chosen under (job 463949), so
#      selection and reporting now agree.
#   2. score_lead_phase2.py -- H additionally includes the per-target hit DOCKING floor.
#      The SUPERSEDED rule. Kept because the published rows in
#      benchmark/paper_figure_rows.json were produced with the floor in, so any
#      comparison against the paper has to use this number, not the one above.
# Both run under the same test-split guard, so neither can score a validation task.
#
# CPU-only: it reads history.csv files and computes no docking.
#SBATCH --job-name=rv4_score_lead_p2
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_score_lead_p2/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_score_lead_p2/%j.err

set -euo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"
cd "$PROJECT_ROOT"

BUDGET="${BUDGET:-1000}"
GENERATOR="${GENERATOR:-reinvent}"

if [[ -z "${ROOT:-}" ]]; then
  JOB="${1:?usage: sbatch $0 <phase2 array job id>   (or set ROOT=)}"
  ROOT="$SCRATCH_ROOT/results/phase2/lead_${GENERATOR}-${JOB}"
fi
[[ -d "$ROOT" ]] || { echo "FAIL: no such Phase 2 root: $ROOT" >&2; exit 2; }
echo "scoring $ROOT"

echo
echo "=============================================================================="
echo "1. THE LEAD METRIC (as of 2026-12-21) -- QED + SA + similarity."
echo "   The per-target docking floor is deliberately absent: 13 of the 15 lead"
echo "   seeds failed it, so it asked runs to beat a bar their own seed missed."
echo "=============================================================================="
rc1=0
"$REINVENT_PY" reinvent4/tools/score_lead_qedsa.py \
    --roots "$ROOT" --budget "$BUDGET" --by-task --require-test-split \
    --allow-partial-axes || rc1=$?

echo
echo "=============================================================================="
echo "2. THE SUPERSEDED RULE -- H also includes the per-target docking floor."
echo "   Printed only because the published rows in paper_figure_rows.json were"
echo "   produced this way; a comparison against the paper must use THIS number."
echo "=============================================================================="
rc2=0
"$REINVENT_PY" reinvent4/tools/score_lead_phase2.py --root "$ROOT" --budget "$BUDGET" || rc2=$?

# Both rules always run: a failure in one must not hide the other's number, and the
# exit code must still be nonzero if either refused.
echo
echo "exit: lead metric $rc1, superseded rule $rc2"
[[ $rc1 -eq 0 && $rc2 -eq 0 ]] || exit 1
