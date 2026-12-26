#!/bin/bash
# Compute the per-molecule distributions of the lead VALIDATION grid and render the page.
#
#   sbatch reinvent4/slurm/lead_distributions.slurm 435534 436257
#   ROOTS="$SCRATCH/results/sweeps/lead-reinvent-435534/shard-*" sbatch ... lead_distributions.slurm
#
# Two steps in one job because they are useless apart: the figure data is written to
# $SCRATCH (it is a result, not a source file) and the page is rendered from that file
# alone, so the page can never show a number the JSON does not contain. The renderer also
# copies the provenance block beside the page, which is how a stale figure becomes
# visible rather than invisible -- the failure that made report.html show a
# four-combination analysis of a twelve-combination sweep.
#
# CPU-only: it reads history.csv files and computes no docking. The only chemistry is
# canonicalising the handful of rows at similarity >= 0.999 and computing QED/SA for the
# six seed molecules.
#SBATCH --job-name=rv4_lead_dist
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_lead_dist/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_lead_dist/%j.err

set -euo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"
cd "$PROJECT_ROOT"

BUDGET="${BUDGET:-1000}"
OUT_JSON="${OUT_JSON:-$SCRATCH_ROOT/results/lead-dist/figures.json}"
OUT_HTML="${OUT_HTML:-$PROJECT_ROOT/reports/2026-12-08-yerevann-port/14-lead-distributions.html}"

if [[ -n "${ROOTS:-}" ]]; then
  read -r -a roots <<< "$ROOTS"
  echo "reading ${#roots[@]} explicit root(s): $ROOTS"
  jobs_label="${ROOTS}"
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
  jobs_label="$*"
fi

"$REINVENT_PY" reinvent4/tools/lead_distributions.py \
  --roots "${roots[@]}" \
  --budget "$BUDGET" \
  --out "$OUT_JSON"

"$REINVENT_PY" reinvent4/tools/render_lead_distributions.py \
  --figures "$OUT_JSON" \
  --jobs "$jobs_label" \
  --render-job "${SLURM_JOB_ID:-unsubmitted}" \
  --out "$OUT_HTML"

echo "page: $OUT_HTML"
