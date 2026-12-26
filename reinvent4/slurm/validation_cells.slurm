#!/bin/bash
# A validation grid as a task x configuration table, one cell per pair.
#
#   sbatch reinvent4/slurm/validation_cells.slurm hit  426193 426194 426195
#   sbatch reinvent4/slurm/validation_cells.slurm spec 429068 429069
#
# Read-only and CPU-only: it re-scores histories that already exist and spends no oracle
# calls. Writes cells.json under $SCRATCH_ROOT/results/validation-cells/<this job id>/;
# nothing is written into the repo.
#
# Why this exists next to the anova launchers, which read the same trees: those answer
# "does any axis move the score" and print F statistics, and their per-cell means reach
# a figures file at best, never a table. `08-` carries a per-task table for spec
# validation, spec test and hit test, and carried none for either grid.
#
# The tool refuses a held-out task, a partial validation set, cells that do not share one
# seed set, and any run short of its budget. A refusal here is a finding about the tree.
#SBATCH --job-name=rv4_val_cells
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_val_cells/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_val_cells/%j.err

set -uo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
set +e +o pipefail

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"

CATEGORY="${1:?usage: sbatch $0 <hit|spec> <job ids...>}"
shift

# hit shards nest the runs under reinvent4/hit/<stamp>; spec shards are globbed whole and
# the recursive history.csv search finds them. Both stamps are overridable.
HIT_STAMP="${HIT_STAMP:-2026-12-08-hparam}"

OUT_DIR="$SCRATCH_ROOT/results/validation-cells/$SLURM_JOB_ID"
mkdir -p "$OUT_DIR"

echo "category $CATEGORY   jobs $*"
echo "out      $OUT_DIR"
echo

args=(--category "$CATEGORY" --jobs "$*" --json "$OUT_DIR/cells.json")
case "$CATEGORY" in
  hit)
    [ "$#" -eq 3 ] || { echo "hit needs 3 job ids: parp1 fa7 5ht1b" >&2; exit 2; }
    args+=(--task parp1 "$SCRATCH_ROOT/results/sweeps/hit-$1/shard-*/reinvent4/hit/$HIT_STAMP")
    args+=(--task fa7   "$SCRATCH_ROOT/results/sweeps/hit-$2/shard-*/reinvent4/hit/$HIT_STAMP")
    args+=(--task 5ht1b "$SCRATCH_ROOT/results/sweeps/hit-$3/shard-*/reinvent4/hit/$HIT_STAMP")
    ;;
  spec)
    [ "$#" -eq 2 ] || { echo "spec needs 2 job ids: 6nzp_7uyt 6nzp_5ut5" >&2; exit 2; }
    args+=(--task 6nzp_7uyt "$SCRATCH_ROOT/results/sweeps/spec-$1/shard-*")
    args+=(--task 6nzp_5ut5 "$SCRATCH_ROOT/results/sweeps/spec-$2/shard-*")
    ;;
  *)
    echo "unknown category: $CATEGORY (expected hit or spec)" >&2
    exit 2
    ;;
esac

"$REINVENT_PY" reinvent4/tools/validation_cells.py "${args[@]}"
rc=$?

echo
echo "exit $rc"
exit $rc
