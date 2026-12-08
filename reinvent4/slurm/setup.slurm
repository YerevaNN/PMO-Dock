#!/bin/bash
# One-off: build the reinvent4 env and verify the checkout + priors.
#   sbatch reinvent4/slurm/setup.slurm
#
# Must go through SLURM. On arubani there is no separate login node -- you are logged
# into `dgx`, the compute node itself, and shells there have no cgroup memory cap. The
# reason is contention, not OOM: `dgx` is shared with other users' jobs, so a conda
# solve plus an 8 GB install belongs in an allocation. No GPU needed -- this only installs.
# arubani has no CPU-only partition; `a100` without --gres is the CPU-only shape.
#SBATCH --job-name=reinvent4_setup
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_setup/%j.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_setup/%j.err

set -euo pipefail

# PROJECT_ROOT defaults to the directory sbatch was run from, which is the repo root --
# machine-neutral, unlike the old $HOME/projects/PMO-Dock default. Everything else
# (scratch, interpreters, conda) comes from the machine profile; see _machine.sh.
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
cd "$PROJECT_ROOT"

echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}"
bash reinvent4/env/setup.sh
