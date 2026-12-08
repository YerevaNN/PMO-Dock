#!/bin/bash
# SUPERSEDED FOR PHASE 2 by phase2_spec.slurm, which splits the five antitarget pairs
# into five array tasks instead of one 3.5-day reservation. Keep this file for ad-hoc
# runs against an external oracle URL; do not use it for leaderboard numbers.
#
# REINVENT4 on spec tasks (6nzp vs. five antitargets).
#   sbatch reinvent4/slurm/spec.slurm <oracle_url> [extra runner args...]
# e.g.
#   sbatch reinvent4/slurm/spec.slurm http://172.26.26.195:5000
#   sbatch reinvent4/slurm/spec.slurm http://172.26.26.195:5000 --hparam_config spec/hparams.yaml
#
# Start the docking service first; REINVENT4 has no inline docking (no OpenBabel in its env).
#SBATCH --job-name=reinvent4_spec
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
# --mem: peak RSS is 1.75 GiB per run (jobs 500290-500292, all three within 1.6-1.8 GiB
# and budget-independent). 4 workers x 1.75 x 1.3 = 9.1 GiB; 24G leaves room for the CUDA
# context and page cache. Set explicitly because DefMemPerCPU here is 4000 MB, so the
# implicit value is coupled to --cpus-per-task and silently halves if CPUs are trimmed.
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
# Sized from job 500291 (arubani): 1547 s for budget 300 on 6nzp_7uyt => 5.157 s/call,
# 14.7x hit's. Spec docks 4x per molecule (1 target + 3 stochastic antitarget repeats,
# docking.py:359) and both at exhaustiveness 8 vs hit's 1, so ~32x the docking work; the
# measured 14.7x is lower because 16-way docking concurrency absorbs about half of it.
# 15 runs x 3000 calls = 15470 s/run = 4.3 h.
#   4 workers fully parallel: 4 waves x 4.3 h = 17.2 h
#   4 workers no speedup:     15 x 4.3 h      = 64.5 h
# 64.5 h x 1.3 = 84 h. CONSIDER SPLITTING: one job per antitarget pair (3 seeds each) is
# ~13 h pessimistic and backfills far sooner than a single 3.5-day reservation.
#SBATCH --time=3-12:00:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_spec/%j.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_spec/%j.err

set -euo pipefail

if [[ -z "${1:-}" ]]; then
  echo "Usage: sbatch reinvent4/slurm/spec.slurm <oracle_url> [extra runner args...]"
  exit 2
fi
ORACLE_URL="$1"; shift

# PROJECT_ROOT defaults to the directory sbatch was run from, which is the repo root --
# machine-neutral, unlike the old $HOME/projects/PMO-Dock default. Everything else
# (scratch, interpreters, conda) comes from the machine profile; see _machine.sh.
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
export OUT_DIR="${OUT_DIR:-$SCRATCH_ROOT/results}"
export REINVENT_PRIOR_BASE="${REINVENT_PRIOR_BASE:-$SCRATCH_ROOT/large-assets/reinvent4/src/priors}"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"
export DOCKING_VINA_URL="$ORACLE_URL"

source "$CONDA_SH"
eval "$(conda shell.bash hook)"
conda activate "$SCRATCH_ROOT/envs/reinvent4"

echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}"
echo "python: $(command -v python)"
echo "oracle: $DOCKING_VINA_URL"
echo "out:    $OUT_DIR"

cd "$PROJECT_ROOT"
python reinvent4/reinvent_hit_runner.py \
  --config_file reinvent4/configs/spec.json \
  --oracle_name 6nzp_7uyt 6nzp_5ut5 6nzp_7uyw 6nzp_4l00 6nzp_5khw \
  --seeds 0 1 2 \
  --max_oracle_calls 3000 \
  --reward_type geam \
  --oracle_url "$ORACLE_URL" \
  --max_workers 4 \
  "$@"
