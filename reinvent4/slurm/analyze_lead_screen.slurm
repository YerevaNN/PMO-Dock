#!/bin/bash
# Score the lead mechanism screen.
#
#   sbatch reinvent4/slurm/analyze_lead_screen.slurm <screen-job-id> [more ids...]
#   sbatch reinvent4/slurm/analyze_lead_screen.slurm 426165 426570
#
# SEVERAL IDS BECAUSE A RESUBMITTED ARM LANDS SOMEWHERE ELSE. Each array task writes to
# sweeps/lead-$SLURM_ARRAY_JOB_ID/, so re-running four failed shards puts them under a new
# job id while the arms that already succeeded stay under the old one. Scoring the screen
# then means reading both. The arm is identified from each run's own config.json, not from
# the directory, so pooling two submissions is safe as long as nothing else changed
# between them -- state in the write-up which ids were pooled and why.
#
# Read-only and CPU-only. The metric is the paper's lead score (top-1 docking among
# molecules satisfying H, with the seed-score fallback); the thresholds come from
# benchmark/tasks.py through verify_phase0.constraints_for, not from this script.
#SBATCH --job-name=rv4_analyze_lead
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_analyze_lead/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_analyze_lead/%j.err

set -uo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
set +e +o pipefail

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"

BUDGET="${BUDGET:-1000}"

# ROOTS overrides the sweep-directory convention, for result trees that are not sweeps --
# the Reinvent-RNN lead pilot writes under results/pilots/, not results/sweeps/. Scoring
# it with the same tool rather than a one-off keeps the lead score in one place.
#   ROOTS="$SCRATCH/results/pilots/lead-rnn-427588" sbatch .../analyze_lead_screen.slurm
if [[ -n "${ROOTS:-}" ]]; then
  read -r -a roots <<< "$ROOTS"
  echo "scoring ${#roots[@]} explicit root(s): $ROOTS"
else
  (( $# )) || { echo "usage: sbatch $0 <screen job id> [more ids...]   (or set ROOTS=)" >&2; exit 2; }
  roots=()
  for job in "$@"; do
    # Two tree shapes. Submissions before 2026-12-10 wrote `lead-<jobid>`; since the
    # launcher gained a GENERATOR axis they are `lead-<generator>-<jobid>`, so that an
    # RNN sweep and a Mol2Mol sweep cannot be pooled into one table by accident. Match
    # both, and resolve here rather than inside the tool so that a job id that names no
    # tree at all is caught before any scoring starts.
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

"$REINVENT_PY" reinvent4/tools/analyze_lead_screen.py \
  --roots "${roots[@]}" \
  --budget "$BUDGET"
