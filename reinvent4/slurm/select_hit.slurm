#!/bin/bash
# Score the three hit validation sweeps and select one configuration by their mean.
#   sbatch reinvent4/slurm/select_hit.slurm
#
# Reads 108 history.csv (3 targets x 12 combinations x 3 seeds) and scores each with
# benchmark/metrics/task_metrics.py. No docking: the scores are already in the CSVs, so
# this is pandas over ~324k rows and finishes in under a minute. It runs under SLURM
# anyway because the login node is shared and nothing in this project runs in a login
# shell.
#
# CPU-only. On yerevann-cluster that is `research_cpu`; on arubani, which has no
# CPU-only partition, it is `a100` with no --gres.
#SBATCH --job-name=rv4_select_hit
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0:20:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_select_hit/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_select_hit/%j.err

set -euo pipefail

# PROJECT_ROOT defaults to the directory sbatch was run from, which is the repo root --
# machine-neutral, unlike the old $HOME/projects/PMO-Dock default. Everything else
# (scratch, interpreters, conda) comes from the machine profile; see _machine.sh.
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"

source "$CONDA_SH"
eval "$(conda shell.bash hook)"
conda activate "$SCRATCH_ROOT/envs/reinvent4"

RESULTS="$SCRATCH_ROOT/results"
cd "$PROJECT_ROOT"

echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}"
echo

# Per-target hit rates first -- the same numbers analyze_sweep.py prints, so the
# aggregate below can be checked against them rather than taken on trust.
for t in parp1 fa7 5ht1b; do
  case "$t" in
    parp1) ROOT="$RESULTS/reinvent4/hit/2026-12-04-hparam" ;;
    fa7)   ROOT="$RESULTS/sweeps/hit-500367/shard-*/reinvent4/hit/2026-12-05-hparam" ;;
    5ht1b) ROOT="$RESULTS/sweeps/hit-500382/shard-*/reinvent4/hit/2026-12-05-hparam" ;;
  esac
  echo "################ $t ################"
  python reinvent4/tools/analyze_sweep.py --roots "$ROOT" --target "$t" --budget 3000
  echo
done

echo "################ SELECTION ################"
python reinvent4/tools/select_hit_config.py \
  --target parp1 "$RESULTS/reinvent4/hit/2026-12-04-hparam" \
  --target fa7   "$RESULTS/sweeps/hit-500367/shard-*/reinvent4/hit/2026-12-05-hparam" \
  --target 5ht1b "$RESULTS/sweeps/hit-500382/shard-*/reinvent4/hit/2026-12-05-hparam" \
  --budget 3000

echo
echo "################ ANOVA ################"
python reinvent4/tools/anova_hit_sweep.py \
  --target parp1 "$RESULTS/reinvent4/hit/2026-12-04-hparam" \
  --target fa7   "$RESULTS/sweeps/hit-500367/shard-*/reinvent4/hit/2026-12-05-hparam" \
  --target 5ht1b "$RESULTS/sweeps/hit-500382/shard-*/reinvent4/hit/2026-12-05-hparam" \
  --budget 3000
