#!/bin/bash
# One-off: build the reinvent4 env and verify the checkout + priors.
#   sbatch reinvent4/slurm/setup.slurm
#
# Must go through SLURM, for different reasons per machine. On yerevann-cluster the
# login node is cgroup-capped at 4 GiB and OOM-kills a conda solve outright. On arubani
# there is no separate login node -- you are logged into `dgx` itself, which has no cap,
# so the reason there is contention rather than OOM. Either way a conda solve plus an
# 8 GB install belongs in an allocation. No GPU needed -- this only installs.
#
# CPU-only: `research_cpu` on yerevann-cluster, `a100` with no --gres on arubani.
#SBATCH --job-name=reinvent4_setup
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/reinvent4_setup/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/reinvent4_setup/%j.err

set -euo pipefail

# PROJECT_ROOT defaults to the directory sbatch was run from, which is the repo root --
# machine-neutral, unlike the old $HOME/projects/PMO-Dock default. Everything else
# (scratch, interpreters, conda) comes from the machine profile; see _machine.sh.
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
cd "$PROJECT_ROOT"

echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}"
bash reinvent4/env/setup.sh
