#!/bin/bash
# Can the Reinvent RNN prior represent the lead tasks' seed molecules?
#
#   sbatch reinvent4/slurm/lead_vocab_feasibility.slurm
#
# Job 427588 lost 3 of the 6 lead VALIDATION tasks because `reinvent.prior`'s 34-token
# vocabulary has no stereocentre and no charged-atom tokens, and REINVENT4 raises rather
# than skips an inception seed it cannot tokenize (inception.py:129). This answers the
# question that pilot left open: does the same hold on the HELD-OUT lead tasks, and is a
# Reinvent-RNN lead row therefore feasible on the test split at all?
#
# It reads seed molecules and a vocabulary. No model runs, nothing is scored, no result is
# read and nothing is tuned, so it leaks nothing from the test split -- but it does touch
# held-out task definitions, which is why it is a launcher with a write-up rather than a
# line inside a sweep.
#
# Read-only, CPU-only, seconds.
#SBATCH --job-name=rv4_lead_vocab
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_lead_vocab/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_lead_vocab/%j.err

set -uo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
set +e +o pipefail

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"

"$REINVENT_PY" reinvent4/tools/lead_vocab_feasibility.py
