#!/bin/bash
# Compare two lead Phase 2 trees on similarity to the seed, task by task.
#
#   sbatch reinvent4/slurm/lead_similarity_ab.slurm \
#     /mnt/weka/$USER/results/phase2/lead_reinvent-436089 \
#     /mnt/weka/$USER/results/phase2/lead_reinvent_s128b32-442598
#
# Read-only and CPU-only; it re-reads histories that already exist. The lead leaderboard
# metric cannot separate two configurations -- every run falls back to its seed's docking
# score and they tie exactly -- so the lead row was chosen on mean similarity drift
# instead (job 436625). This asks whether that choice holds on the HELD-OUT tasks.
#
# LABEL_A / LABEL_B name the arms in the table; they default to the tree basenames.
#SBATCH --job-name=rv4_lead_ab
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_lead_ab/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_lead_ab/%j.err

set -uo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
set +e +o pipefail

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"

TREE_A="${1:?usage: sbatch $0 <phase2 tree A> <phase2 tree B>}"
TREE_B="${2:?}"
[[ -d "$TREE_A" ]] || { echo "FAIL: no such tree: $TREE_A" >&2; exit 2; }
[[ -d "$TREE_B" ]] || { echo "FAIL: no such tree: $TREE_B" >&2; exit 2; }

LABEL_A="${LABEL_A:-$(basename "$TREE_A")}"
LABEL_B="${LABEL_B:-$(basename "$TREE_B")}"
OUT_DIR="$SCRATCH_ROOT/results/lead-ab/$SLURM_JOB_ID"
mkdir -p "$OUT_DIR"

echo "A: $LABEL_A  <- $TREE_A"
echo "B: $LABEL_B  <- $TREE_B"
echo

for pair in "a:$TREE_A" "b:$TREE_B"; do
  tag="${pair%%:*}"; tree="${pair#*:}"
  "$REINVENT_PY" reinvent4/tools/lead_similarity_by_task.py \
    --roots "$tree" --budget "${BUDGET:-1000}" --out "$OUT_DIR/$tag.json" || exit 2
done
echo

"$REINVENT_PY" reinvent4/tools/compare_lead_similarity.py --split test \
  --arm "$LABEL_A" "$OUT_DIR/a.json" \
  --arm "$LABEL_B" "$OUT_DIR/b.json"
rc=$?

echo
echo "exit $rc"
exit $rc
