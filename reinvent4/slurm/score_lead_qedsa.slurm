#!/bin/bash
# Score the Mol2Mol lead grid on the QED+SA top-1 rule, keyed on all five axes.
#
#   sbatch reinvent4/slurm/score_lead_qedsa.slurm 453185 461750 461916
#   EXCLUDE_LEAD=1 sbatch reinvent4/slurm/score_lead_qedsa.slurm 453185 461750 461916
#   WITH_SIMILARITY=0 sbatch ...   # QED+SA only, reproduces job 463926
#
# SEPARATE FROM analyze_lead_grid.slurm, which scores the BENCHMARK rule: there the
# filter is QED and SA and similarity >= 0.6 and the per-target hit docking floor. This
# one drops the DOCKING FLOOR only, so the number is the best docking score the run
# found among molecules that are chemically valid and still similar enough to the seed.
# Updated 2026-12-21: this IS the lead metric now -- the user dropped the per-target
# docking floor from the lead filter that day. The tool says so in its own header.
#
# Read-only and CPU-only.
#SBATCH --job-name=rv4_score_lead_qedsa
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_score_lead_qedsa/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_score_lead_qedsa/%j.err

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

extra=()
if [[ "${EXCLUDE_LEAD:-0}" == "1" ]]; then
  extra+=(--exclude-lead)
fi
if [[ "${WITH_SIMILARITY:-1}" == "0" ]]; then
  extra+=(--no-similarity)
fi

echo "scoring ${#roots[@]} root(s), budget $BUDGET, exclude_lead=${EXCLUDE_LEAD:-0}, "\
     "with_similarity=${WITH_SIMILARITY:-1}"
printf '  %s\n' "${roots[@]}"
echo

"$REINVENT_PY" reinvent4/tools/score_lead_qedsa.py --roots "${roots[@]}" \
    --budget "$BUDGET" "${extra[@]}"
rc=$?
echo
echo "score_lead_qedsa.py exit=$rc"
exit $rc
