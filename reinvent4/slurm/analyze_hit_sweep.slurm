#!/bin/bash
# Score the finished hit grid and test whether any axis moves the hit rate.
#
#   sbatch reinvent4/slurm/analyze_hit_sweep.slurm <sweep-job-id-parp1> <fa7> <5ht1b>
#   sbatch reinvent4/slurm/analyze_hit_sweep.slurm 426193 426194 426195
#
# Read-only and CPU-only: it opens history.csv files and computes the benchmark hit rate
# through benchmark/metrics/task_metrics.py. It chooses no thresholds of its own.
#
# WHY IT FILTERS SHARDS BY ROW COUNT. A sweep is scored while later array tasks are still
# running, and a half-written history.csv scores as a low hit rate rather than as missing
# data -- metric_hit_rate divides by the BUDGET, not by the rows present. Averaging a
# partial run into a combination's mean silently drags it down. So a shard is included
# only when every history.csv under it holds exactly the budget, and the shards used are
# printed, so the report can name them.
#SBATCH --job-name=rv4_analyze_hit
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_analyze_hit/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_analyze_hit/%j.err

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

# Echo every shard that is complete, skipping those with a partial history.csv.
complete_shards() {
  local job="$1" root shard n bad
  root="$SCRATCH_ROOT/results/sweeps/hit-$job"
  for shard in "$root"/shard-*; do
    [[ -d "$shard" ]] || continue
    n=0; bad=0
    while IFS= read -r h; do
      n=$((n + 1))
      [[ "$(($(wc -l < "$h") - 1))" -eq "$BUDGET" ]] || bad=$((bad + 1))
    done < <(find "$shard" -name history.csv)
    if (( n > 0 && bad == 0 )); then
      echo "$shard/reinvent4/hit/$STAMP"
    fi
  done
}

declare -A ROOTS
for pair in "parp1:$PARP1_JOB" "fa7:$FA7_JOB" "5ht1b:$HT1B_JOB"; do
  t="${pair%%:*}"; j="${pair##*:}"
  mapfile -t found < <(complete_shards "$j")
  ROOTS[$t]="${found[*]}"
  echo "$t (job $j): ${#found[@]} complete shard(s)"
  printf '    %s\n' "${found[@]}"
done
echo

for t in parp1 fa7 5ht1b; do
  read -r -a roots <<< "${ROOTS[$t]}"
  (( ${#roots[@]} )) || { echo "### $t: no complete shard, skipped"; echo; continue; }
  echo "######################## $t"
  "$REINVENT_PY" reinvent4/tools/analyze_sweep.py \
    --roots "${roots[@]}" --target "$t" --budget "$BUDGET"
  echo
done

echo "######################## blocked factorial ANOVA"
anova_args=()
for t in parp1 fa7 5ht1b; do
  read -r -a roots <<< "${ROOTS[$t]}"
  (( ${#roots[@]} )) && anova_args+=(--target "$t" "${roots[@]}")
done
if (( ${#anova_args[@]} )); then
  "$REINVENT_PY" reinvent4/tools/anova_hit_sweep.py "${anova_args[@]}" --budget "$BUDGET"
else
  echo "no complete shards on any target"
fi
