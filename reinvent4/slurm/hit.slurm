#!/bin/bash
# SUPERSEDED FOR PHASE 2 by phase2_hit.slurm, which shards by target, starts its own
# oracle in-allocation (there is no long-lived oracle service here) and verifies the
# budget invariant before exiting. Keep this file for ad-hoc runs against an external
# oracle URL; do not use it for leaderboard numbers.
#
# REINVENT4 on hit (or spec) tasks.
#   sbatch reinvent4/slurm/hit.slurm <oracle_url> [extra runner args...]
# e.g.
#   sbatch reinvent4/slurm/hit.slurm http://172.26.26.195:5000
#   sbatch reinvent4/slurm/hit.slurm http://172.26.26.195:5000 --hparam_config hit/hparams.yaml
#
# Start the docking service first; REINVENT4 has no inline docking (no OpenBabel in its env).
#SBATCH --job-name=reinvent4_hit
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
# Sized from job 500290 (arubani): 105 s for budget 300 on parp1 => 0.350 s/call.
# All five hit targets run at exhaustiveness 1 (docking.py default_exhaustiveness), so
# parp1 is representative. 50 runs x 3000 calls = 1050 s/run.
#   4 workers fully parallel: 13 waves x 1050 s = 3.8 h
#   4 workers no speedup:     50 x 1050 s       = 14.6 h
# Oracle contention across the 4 workers is UNMEASURED, so the pessimistic bound is the
# one sized against: a TIMEOUT loses every run's compute, an overestimate only costs
# backfill position. 14.6 h x 1.3 = 19 h.
#SBATCH --time=20:00:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_hit/%j.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_hit/%j.err

set -euo pipefail

if [[ -z "${1:-}" ]]; then
  echo "Usage: sbatch reinvent4/slurm/hit.slurm <oracle_url> [extra runner args...]"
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
  --config_file reinvent4/configs/hit.json \
  --oracle_name parp1 fa7 5ht1b braf jak2 \
  --seeds 0 1 2 3 4 5 6 7 8 9 \
  --max_oracle_calls 3000 \
  --reward_type geam \
  --oracle_url "$ORACLE_URL" \
  --max_workers 4 \
  "$@"
