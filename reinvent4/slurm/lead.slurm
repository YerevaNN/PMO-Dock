#!/bin/bash
# SUPERSEDED FOR PHASE 2 by phase2_lead_m2m.slurm and phase2_lead_libinvent.slurm, which
# shard by target, cover both similarity thresholds, and carry the 14-of-15 LibInvent
# exclusion. Keep this file for ad-hoc runs against an external oracle URL; do not use it
# for leaderboard numbers.
#
# REINVENT4 on lead tasks with a seeded generator -- the run that distinguishes
# REINVENT4 from everything else in the benchmark.
#   sbatch reinvent4/slurm/lead.slurm <oracle_url> [extra runner args...]
# e.g.
#   sbatch reinvent4/slurm/lead.slurm http://172.26.26.195:5000
#   sbatch reinvent4/slurm/lead.slurm http://172.26.26.195:5000 --sim_thresholds 0.4
#   sbatch reinvent4/slurm/lead.slurm http://172.26.26.195:5000 --generator libinvent \
#          --config_file reinvent4/configs/lead_libinvent.json
#
# Defaults to Mol2Mol at similarity tier 06 (prior .m2m_high; tier 04 -> .m2m_medium).
#SBATCH --job-name=reinvent4_lead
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
# Sized from job 500292 (arubani): 145 s for budget 300 on parp1 with Mol2Mol =>
# 0.483 s/call. Slower per call than the hit RNN (0.350 s) at identical docking cost --
# the transformer's sampling is the difference. 45 runs x 1000 calls = 483 s/run.
#   4 workers fully parallel: 12 waves x 483 s = 1.6 h
#   4 workers no speedup:     45 x 483 s       = 6.0 h
# 6.0 h x 1.3 = 7.8 h.
#SBATCH --time=8:00:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_lead/%j.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_lead/%j.err

set -euo pipefail

if [[ -z "${1:-}" ]]; then
  echo "Usage: sbatch reinvent4/slurm/lead.slurm <oracle_url> [extra runner args...]"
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
python reinvent4/reinvent_lead_runner.py \
  --config_file reinvent4/configs/lead_m2m.json \
  --generator mol2mol \
  --oracle_name parp1 fa7 5ht1b braf jak2 \
  --start_mol_idx 0 1 2 \
  --seeds 0 1 2 \
  --sim_thresholds 0.6 \
  --max_oracle_calls 1000 \
  --reward_type geam \
  --oracle_url "$ORACLE_URL" \
  --max_workers 4 \
  "$@"
