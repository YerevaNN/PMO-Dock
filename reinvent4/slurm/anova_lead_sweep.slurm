#!/bin/bash
# Blocked factorial ANOVA over the lead RNN validation grid.
#
#   sbatch reinvent4/slurm/anova_lead_sweep.slurm 435534 436257
#
# WHY THIS EXISTS. The lead leaderboard score cannot be analysed: every run falls back to
# its seed molecule's docking score, so the response is a per-block constant with zero
# within-block variance and the F statistics are 0/0. That degeneracy IS the result
# (job 436591: 432 of 432 fallback). This analyses the constraint that actually binds --
# mean Tanimoto to the lead -- so that the statement "batch_size is the only axis that
# moves anything" is a measured one rather than a monotone table read by eye.
#
# An axis significant here moved the agent TOWARD THE LEAD. It did not improve the
# leaderboard number, because nothing did.
#
# CPU-only: it reads history.csv files and computes no docking. It canonicalises every
# SMILES to exclude the lead itself, which is the slow part -- hence 8 CPUs and 1 h.
#SBATCH --job-name=rv4_anova_lead
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_anova_lead/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_anova_lead/%j.err

set -euo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"
cd "$PROJECT_ROOT"

BUDGET="${BUDGET:-1000}"

if [[ -n "${ROOTS:-}" ]]; then
  read -r -a roots <<< "$ROOTS"
else
  (( $# )) || { echo "usage: sbatch $0 <grid job id> [more ids...]   (or set ROOTS=)" >&2; exit 2; }
  roots=()
  for job in "$@"; do
    hit=0
    for cand in "$SCRATCH_ROOT"/results/sweeps/lead-*-"$job" \
                "$SCRATCH_ROOT/results/sweeps/lead-$job"; do
      [[ -d "$cand" ]] || continue
      roots+=("$cand/shard-*")
      hit=1
    done
    (( hit )) || { echo "FAIL: no sweep tree for job $job" >&2; exit 2; }
  done
fi
echo "pooling ${#roots[@]} root pattern(s)"

"$REINVENT_PY" reinvent4/tools/anova_sweep.py \
  --category lead --budget "$BUDGET" --roots "${roots[@]}"
