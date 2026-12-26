#!/bin/bash
# Aggregate the lead VALIDATION grid and pick a configuration -- or refuse to.
#
#   sbatch reinvent4/slurm/select_lead_config.slurm 435534
#   ROOTS="$SCRATCH/results/sweeps/lead-reinvent-435534/shard-*" sbatch ... select_lead_config.slurm
#
# Separate from analyze_lead_screen.slurm because the two group runs differently: that
# one groups by the warm-up MECHANISM axes, this one by the grid's own (sigma,
# batch_size). Pointing the mechanism tool at the validation grid collapses all twelve
# combinations into a single row, which is exactly what it did on job 435270 and is not
# a bug in either tool.
#
# CPU-only: it reads history.csv files and computes no docking.
#SBATCH --job-name=rv4_select_lead
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_select_lead/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_select_lead/%j.err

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

# The scoring rule. Defaults reproduce the benchmark metric and every number recorded
# before 2026-12-10; FLOOR=seed scores "did the agent improve on the molecule it was
# given", which IS the lead metric as of 2026-12-21. See 15-lead-seed-floor.md and
# reports/2026-12-08-yerevann-port/32-dropping-the-docking-floor.md.
extra=()
[[ "${FLOOR:-hit}" == "seed" ]] && extra+=(--floor seed)
[[ "${EXCLUDE_LEAD:-0}" == "1" ]] && extra+=(--exclude-lead)
[[ "${STRICT:-0}" == "1" ]] && extra+=(--strict)

"$REINVENT_PY" reinvent4/tools/select_lead_config.py \
  --roots "${roots[@]}" \
  --budget "$BUDGET" \
  ${extra[@]+"${extra[@]}"}
