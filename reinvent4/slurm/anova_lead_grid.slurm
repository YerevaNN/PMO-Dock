#!/bin/bash
# Blocked factorial ANOVA over the Mol2Mol lead validation grid, keyed on every axis
# the grid varies.
#
#   sbatch reinvent4/slurm/anova_lead_grid.slurm 453185
#   FLOOR=seed sbatch reinvent4/slurm/anova_lead_grid.slurm 453185
#
# SEPARATE FROM anova_lead_sweep.slurm, which calls anova_sweep.py: that tool's
# AXIS_NAMES is a literal 3-tuple and would pool this grid's 24 configurations into 4.
# It is correct for the hit and spec grids, which vary exactly those three axes, and is
# left alone because every number already reported came from it.
#
# CPU-only: reads history.csv and computes no docking.
#SBATCH --job-name=rv4_anova_lead_grid
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_anova_lead_grid/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_anova_lead_grid/%j.err

set -uo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
set +e +o pipefail

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"

BUDGET="${BUDGET:-1000}"
FLOOR="${FLOOR:-hit}"
GENERATOR="${GENERATOR:-mol2mol}"

if [[ "$#" -lt 1 ]]; then
  echo "FAIL: give at least one grid job id" >&2
  exit 2
fi

roots=()
for jid in "$@"; do
  roots+=("$SCRATCH_ROOT/results/sweeps/lead-${GENERATOR}-${jid}/shard-*")
done

echo "ANOVA over ${#roots[@]} root(s), budget $BUDGET, floor $FLOOR"
"$REINVENT_PY" reinvent4/tools/anova_lead_grid.py \
  --roots "${roots[@]}" --budget "$BUDGET" --floor "$FLOOR"
echo "exit=$?"
