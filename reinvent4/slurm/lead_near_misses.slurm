#!/bin/bash
# Why the lead validation grid produced no H-passer: per-constraint failure attribution.
#
#   sbatch reinvent4/slurm/lead_near_misses.slurm 435534 436257
#   FLOOR=seed sbatch reinvent4/slurm/lead_near_misses.slurm 435534 436257
#
# Separate from select_lead_config.slurm because it answers a different question. That
# one aggregates the metric; this one explains why the metric is a tie. Both read the
# same histories, so they are cheap and CPU-only -- no docking is computed here.
#SBATCH --job-name=rv4_lead_near
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_lead_near/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_lead_near/%j.err

set -euo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"
cd "$PROJECT_ROOT"

# ROOTS= names trees directly, for a phase-2 tree that is not under results/sweeps.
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
  (( hit )) || { echo "FAIL: no sweep tree for job $job" >&2; exit 2; }
done
echo "pooling ${#roots[@]} submission(s): $*"
fi

extra=()
[[ -n "${SPLIT:-}" ]] && extra+=(--split "$SPLIT")
[[ "${FLOOR:-hit}" == "seed" ]] && extra+=(--floor seed)

"$REINVENT_PY" reinvent4/tools/lead_near_misses.py \
  --roots "${roots[@]}" \
  ${extra[@]+"${extra[@]}"}
