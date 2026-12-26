#!/bin/bash
# Report, per lead task, whether the seed molecule itself satisfies the lead filter.
#
#   sbatch benchmark/slurm/lead_seed_vs_constraints.slurm
#
# Reads actives.csv and the constraint tables; computes no docking. Seconds, CPU-only.
# First run as an ad-hoc script in jobs 464229 and 464241. Its result -- 13 of 15 lead
# seeds fail their own docking floor -- is why that floor was dropped from the lead
# filter on 2026-12-21. It now also checks the seeds against the filter AS IT STANDS,
# so the same question cannot go unasked a second time.
#SBATCH --job-name=lead_seed_vs_constraints
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/lead_seed_vs_constraints/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/lead_seed_vs_constraints/%j.err

set -euo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
cd "$PROJECT_ROOT"

"$REINVENT_PY" benchmark/lead_seed_vs_constraints.py
