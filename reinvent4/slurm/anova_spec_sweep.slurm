#!/bin/bash
# Analyse the spec hyperparameter grid. Read-only and CPU-only.
#
#   sbatch reinvent4/slurm/anova_spec_sweep.slurm 429068 429069
#
# The two array job ids are the per-antitarget sweeps: the first swept 6nzp_7uyt, the
# second 6nzp_5ut5. Both are VALIDATION antitargets and anova_sweep.py refuses anything
# else, so a transposed or mistyped id fails here rather than producing a table that
# looks exactly like a correct one.
#
# This also runs the differential test that pins anova_sweep.py against the frozen
# anova_hit_sweep.py on the 360-run hit tree (PMO_RUN_SLOW_TESTS=1). Two ANOVA
# implementations are only safe while something fails when they disagree, and the moment
# that matters is the moment a sweep is being analysed.
#SBATCH --job-name=rv4_anova_spec
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_anova_spec/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_anova_spec/%j.err

set -uo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
set +e +o pipefail

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"

JOB_7UYT="${1:?usage: sbatch $0 <7uyt array job id> <5ut5 array job id>}"
JOB_5UT5="${2:?}"
BUDGET="${BUDGET:-3000}"

ROOT_7UYT="${ROOT_7UYT:-$SCRATCH_ROOT/results/sweeps/spec-$JOB_7UYT/shard-*}"
ROOT_5UT5="${ROOT_5UT5:-$SCRATCH_ROOT/results/sweeps/spec-$JOB_5UT5/shard-*}"

echo "=== cross-check: the two ANOVA implementations on the hit sweep ==="
PMO_RUN_SLOW_TESTS=1 "$REINVENT_PY" -m pytest \
  reinvent4/tests/test_anova_sweep_matches_the_hit_tool.py -q
xcheck=$?
echo "cross-check exit: $xcheck"
echo

echo "=== spec grid ==="
echo "budget   $BUDGET"
echo "7uyt     $ROOT_7UYT"
echo "5ut5     $ROOT_5UT5"
echo

"$REINVENT_PY" reinvent4/tools/anova_sweep.py \
  --category spec --budget "$BUDGET" \
  --task 6nzp_7uyt "$ROOT_7UYT" \
  --task 6nzp_5ut5 "$ROOT_5UT5"
rc=$?

echo
if [[ $xcheck -ne 0 ]]; then
  echo "WARNING: the ANOVA cross-check FAILED. The table above is not trustworthy until"
  echo "anova_sweep.py and anova_hit_sweep.py agree on the hit tree."
fi
echo "exit $rc"
exit $rc
