#!/bin/bash
# Per-task, per-combination similarity distributions, and the page that draws them.
#
#   sbatch reinvent4/slurm/lead_similarity_by_task.slurm 435534 436257
#   WITH_TEST=1 sbatch reinvent4/slurm/lead_similarity_by_task.slurm 435534 436257
#
# Two steps in one job because the second is worthless without the first and they share
# a filesystem round-trip. CPU-only: it reads history.csv files and docks nothing.
#
# WITH_TEST=1 adds the held-out phase-2 tree. The tool keeps the two splits in separate
# branches of its output and never pools them; the page labels the test section as a
# different experiment. Nothing here selects a configuration, so reading the held-out
# runs is reporting, not leakage -- but it is opt-in so that it cannot happen by accident.
#SBATCH --job-name=rv4_lead_sim
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_lead_sim/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_lead_sim/%j.err

set -euo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"
cd "$PROJECT_ROOT"

(( $# )) || { echo "usage: sbatch $0 <grid job id> [more ids...]" >&2; exit 2; }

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

if [[ "${WITH_TEST:-0}" == "1" ]]; then
  found=0
  for cand in "$SCRATCH_ROOT"/results/phase2/lead_reinvent-*; do
    [[ -d "$cand" ]] || continue
    roots+=("$cand")
    found=1
  done
  (( found )) || { echo "FAIL: WITH_TEST=1 but no phase2 lead tree found" >&2; exit 2; }
  echo "including the held-out phase-2 tree"
fi

# The page names the jobs it read. With the phase-2 tree in, its job id belongs in that
# list too, or the provenance line understates what the page is drawn from.
JOBS="$*"
if [[ "${WITH_TEST:-0}" == "1" ]]; then
  for cand in "$SCRATCH_ROOT"/results/phase2/lead_reinvent-*; do
    [[ -d "$cand" ]] && JOBS="$JOBS ${cand##*-}"
  done
fi

OUT_JSON="${OUT_JSON:-$SCRATCH_ROOT/results/lead-sim/figures.json}"
OUT_HTML="${OUT_HTML:-$PROJECT_ROOT/reports/2026-12-08-yerevann-port/17-lead-similarity-by-task.html}"
echo "pooling ${#roots[@]} root pattern(s): $*"

"$REINVENT_PY" reinvent4/tools/lead_similarity_by_task.py \
  --roots "${roots[@]}" \
  --budget "${BUDGET:-1000}" \
  --out "$OUT_JSON"

"$REINVENT_PY" reinvent4/tools/render_lead_similarity.py \
  --figures "$OUT_JSON" \
  --jobs "$JOBS" \
  --render-job "${SLURM_JOB_ID:-local}" \
  --out "$OUT_HTML"

echo "page: $OUT_HTML"
