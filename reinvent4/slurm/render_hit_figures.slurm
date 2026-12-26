#!/bin/bash
# Regenerate the hit-grid report's figure data from the finished sweep.
#
#   sbatch reinvent4/slurm/render_hit_figures.slurm 426193 426194 426195
#
# Read-only and CPU-only. Writes figures.js / figures.json / provenance.json under
# $SCRATCH_ROOT/results/report-figs/<this job id>/, which report.html's JS block is then
# built from. Nothing is written into the repo by this job.
#
# Unlike analyze_hit_sweep.slurm this does NOT filter shards by row count: the report is
# regenerated only from a finished sweep, and a partial tree must fail loudly here rather
# than quietly produce a figure covering a third of the data -- which is the exact way
# the previous report.html went stale (job 426368 ran while the sweep was still going).
# render_hit_figures.py refuses outright if any (combination, seed) cell is missing.
#SBATCH --job-name=rv4_render_figs
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_render_figs/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_render_figs/%j.err

set -uo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
set +e +o pipefail

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"

BUDGET="${BUDGET:-3000}"
STAMP="${STAMP:-2026-12-08-hparam}"
PARP1_JOB="${1:?usage: sbatch $0 <parp1 job> <fa7 job> <5ht1b job>}"
FA7_JOB="${2:?}"
HT1B_JOB="${3:?}"

OUT_DIR="$SCRATCH_ROOT/results/report-figs/$SLURM_JOB_ID"
mkdir -p "$OUT_DIR"

root_for() { echo "$SCRATCH_ROOT/results/sweeps/hit-$1/shard-*/reinvent4/hit/$STAMP"; }

echo "budget $BUDGET   stamp $STAMP"
echo "out    $OUT_DIR"
echo

"$REINVENT_PY" reinvent4/tools/render_hit_figures.py \
  --target parp1 "$(root_for "$PARP1_JOB")" \
  --target fa7   "$(root_for "$FA7_JOB")" \
  --target 5ht1b "$(root_for "$HT1B_JOB")" \
  --budget "$BUDGET" \
  --out-dir "$OUT_DIR"
rc=$?

echo
echo "exit $rc"
exit $rc
