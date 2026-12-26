#!/bin/bash
# Score the Mol2Mol lead validation grid, keyed by all five hyperparameter axes.
#
#   sbatch reinvent4/slurm/analyze_lead_grid.slurm <grid-job-id> [more ids...]
#   sbatch reinvent4/slurm/analyze_lead_grid.slurm 453185
#
# SEPARATE FROM analyze_lead_screen.slurm because the metric is the same but the KEY is
# not: that one groups by the mechanism screen's (warmup, dock_gate, bucket_size), this
# one by (sigma, batch_size, distance_threshold, temperature, bucket_size), read from
# each run's own config.json. Scoring a 5-axis grid with a 3-axis key averages over the
# axes the key omits without saying so.
#
# Read-only and CPU-only. Thresholds come from benchmark/tasks.py through
# verify_phase0.constraints_for, and the metric from analyze_lead_screen.score_run.
#SBATCH --job-name=rv4_analyze_lead_grid
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_analyze_lead_grid/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_analyze_lead_grid/%j.err

set -uo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
set +e +o pipefail

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"

BUDGET="${BUDGET:-1000}"
GENERATOR="${GENERATOR:-mol2mol}"

if [[ "$#" -lt 1 ]]; then
  echo "FAIL: give at least one grid job id" >&2
  exit 2
fi

roots=()
for jid in "$@"; do
  roots+=("$SCRATCH_ROOT/results/sweeps/lead-${GENERATOR}-${jid}/shard-*")
done

echo "scoring ${#roots[@]} root(s), budget $BUDGET"
printf '  %s\n' "${roots[@]}"
echo

"$REINVENT_PY" reinvent4/tools/analyze_lead_grid.py --roots "${roots[@]}" --budget "$BUDGET"
rc=$?
echo
echo "analyze_lead_grid.py exit=$rc"
exit $rc
