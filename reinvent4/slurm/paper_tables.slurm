#!/bin/bash
# The paper's Figures 2, 3 and 4 with a REINVENT4 row, rendered as a page.
#
#   sbatch reinvent4/slurm/paper_tables.slurm
#
# Every input defaults to the job that produced it in this report directory, so the
# bare form above reproduces the page. Override any of them to re-point it:
#
#   HIT_SWEEP="426193 426194 426195"   the hit validation grid (parp1 fa7 5ht1b)
#   SPEC_SWEEP="429068 429069"         the spec validation grid (7uyt 5ut5)
#   LEAD_SWEEP="435534 436257"         the two halves of the lead validation grid
#   HIT_TEST=428510  SPEC_TEST=428512  LEAD_TEST=436089    the Phase 2 trees
#
# TWO ROWS SINCE 2026-12-26. REINVENT4 enters the leaderboard as `REINVENT4-RNN` and
# `REINVENT4-Mol2Mol`; they are different models and are not combined. The defaults here
# are the RNN row. For the Mol2Mol row, which is lead-only until Mol2Mol has a hit and
# spec path at all:
#
#   ROW=lead METHOD=REINVENT4-Mol2Mol LEAD_TEST=463967 LEAD_TEST_DIR=lead_m2m-463967 \
#     LEAD_SWEEP="453185 461750 461819 461820 461916 479206" \
#     LEAD_SWEEP_PREFIX=lead-mol2mol- sbatch reinvent4/slurm/paper_tables.slurm
#
# That invocation will be REFUSED until the Mol2Mol arm re-rank has run, because Figure 3
# demands the test tree sit at the configuration the validation grid selects and the
# selection over the repaired grid has not been recomputed. The refusal is the point.
#
# Read-only and CPU-only: it re-scores histories that already exist and spends no oracle
# calls. Writes rows.json, figures.html and figures.md under
# $SCRATCH_ROOT/results/paper-tables/<this job id>/; nothing is written into the repo.
#
# A refusal here is a finding, not a misconfiguration. The one worth knowing: Figure 3
# requires that the Phase 2 runs were made at the configuration the validation grid
# selects, and `paper_tables.py` checks each tree's own config.json against the grid's
# argmax. A tree run at anything else is not a Figure 3 number and is refused by name.
#SBATCH --job-name=rv4_paper_tables
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_paper_tables/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_paper_tables/%j.err

set -uo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
set +e +o pipefail

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"

HIT_SWEEP="${HIT_SWEEP:-426193 426194 426195}"
SPEC_SWEEP="${SPEC_SWEEP:-429068 429069}"
LEAD_SWEEP="${LEAD_SWEEP:-435534 436257}"
HIT_TEST="${HIT_TEST:-428510}"
SPEC_TEST="${SPEC_TEST:-428512}"
LEAD_TEST="${LEAD_TEST:-436089}"
LEAD_TEST_DIR="${LEAD_TEST_DIR:-lead_reinvent-$LEAD_TEST}"
LEAD_SWEEP_PREFIX="${LEAD_SWEEP_PREFIX:-lead-reinvent-}"
METHOD="${METHOD:-REINVENT4-RNN}"
ROW="${ROW:-full}"          # full = hit + spec + lead; lead = a lead-only row
case "$ROW" in full|lead) ;; *) echo "ROW must be full or lead" >&2; exit 2 ;; esac

# The hit shards nest their runs under reinvent4/hit/<stamp>; the spec and lead shards
# are globbed whole and the recursive history.csv search finds them. Overridable because
# the stamp is the day the grid was launched, not a constant.
HIT_STAMP="${HIT_STAMP:-2026-12-08-hparam}"

OUT_DIR="$SCRATCH_ROOT/results/paper-tables/$SLURM_JOB_ID"
mkdir -p "$OUT_DIR"

read -r -a hit_ids <<< "$HIT_SWEEP"
read -r -a spec_ids <<< "$SPEC_SWEEP"
read -r -a lead_ids <<< "$LEAD_SWEEP"
[ "${#lead_ids[@]}" -ge 1 ] || { echo "LEAD_SWEEP needs at least 1 job id" >&2; exit 2; }
if [ "$ROW" = full ]; then
  [ "${#hit_ids[@]}"  -eq 3 ] || { echo "HIT_SWEEP needs 3 job ids: parp1 fa7 5ht1b" >&2; exit 2; }
  [ "${#spec_ids[@]}" -eq 2 ] || { echo "SPEC_SWEEP needs 2 job ids: 7uyt 5ut5" >&2; exit 2; }
fi

args=(--method "$METHOD")
args+=(--json "$OUT_DIR/rows.json")
if [ "$ROW" = full ]; then
  args+=(--jobs "$HIT_SWEEP $SPEC_SWEEP $LEAD_SWEEP $HIT_TEST $SPEC_TEST $LEAD_TEST")
  args+=(--hit-validation parp1 "$SCRATCH_ROOT/results/sweeps/hit-${hit_ids[0]}/shard-*/reinvent4/hit/$HIT_STAMP")
  args+=(--hit-validation fa7   "$SCRATCH_ROOT/results/sweeps/hit-${hit_ids[1]}/shard-*/reinvent4/hit/$HIT_STAMP")
  args+=(--hit-validation 5ht1b "$SCRATCH_ROOT/results/sweeps/hit-${hit_ids[2]}/shard-*/reinvent4/hit/$HIT_STAMP")
  args+=(--spec-validation 6nzp_7uyt "$SCRATCH_ROOT/results/sweeps/spec-${spec_ids[0]}/shard-*")
  args+=(--spec-validation 6nzp_5ut5 "$SCRATCH_ROOT/results/sweeps/spec-${spec_ids[1]}/shard-*")
  args+=(--hit-test  "$SCRATCH_ROOT/results/phase2/hit-$HIT_TEST")
  args+=(--spec-test "$SCRATCH_ROOT/results/phase2/spec-$SPEC_TEST")
else
  args+=(--jobs "$LEAD_SWEEP $LEAD_TEST")
fi
for j in "${lead_ids[@]}"; do
  args+=(--lead-validation "$SCRATCH_ROOT/results/sweeps/$LEAD_SWEEP_PREFIX$j/shard-*")
done
args+=(--lead-test "$SCRATCH_ROOT/results/phase2/$LEAD_TEST_DIR")

echo "out $OUT_DIR"
echo

"$REINVENT_PY" reinvent4/tools/paper_tables.py "${args[@]}"
rc=$?
if [ "$rc" -ne 0 ]; then
  echo
  echo "paper_tables.py exit $rc -- nothing rendered"
  exit $rc
fi

if [ "$ROW" != full ]; then
  echo
  echo "ROW=$ROW: a one-family row is not rendered against the paper's figures, whose"
  echo "columns cover all three. rows.json is written and is the deliverable."
  exit 0
fi

echo
"$REINVENT_PY" reinvent4/tools/render_paper_tables.py \
  --paper benchmark/paper_figure_rows.json \
  --ours "$OUT_DIR/rows.json" \
  --out-html "$OUT_DIR/figures.html" \
  --out-md "$OUT_DIR/figures.md"
rc=$?

echo
echo "exit $rc"
exit $rc
