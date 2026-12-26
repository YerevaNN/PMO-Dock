#!/bin/bash
# Can Mol2Mol and LibInvent take each lead task's seed molecule as input?
#
#   sbatch reinvent4/slurm/seeded_generator_feasibility.slurm
#
# The companion to lead_vocab_feasibility.slurm, which asks the same question of the
# de-novo RNN. The two seeded generators fail earlier and differently: Mol2Mol takes the
# seed as model INPUT and cannot start on a SMILES its vocabulary will not tokenize;
# LibInvent needs a Murcko scaffold with attachment points and
# `reinvent_lead_runner.scaffold_with_attachment_points` raises for a lead that has no
# R-groups to decorate. Job 426165 only ever exercised the six VALIDATION seeds, and the
# leaderboard row comes from the nine held-out ones.
#
# It reads seed molecules, two prior vocabularies and RDKit. No model runs, nothing is
# scored, no result is read and nothing is tuned, so it leaks nothing from the test
# split -- but it does touch held-out task definitions, which is why it is a launcher
# with a write-up rather than a line inside a sweep.
#
# Read-only, CPU-only, seconds.
#SBATCH --job-name=rv4_seeded_feas
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_seeded_feas/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_seeded_feas/%j.err

set -uo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
set +e +o pipefail

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"
export REINVENT_PRIOR_BASE="${REINVENT_PRIOR_BASE:-$SCRATCH_ROOT/large-assets/reinvent4/src/priors}"

"$REINVENT_PY" reinvent4/tools/seeded_generator_feasibility.py
rc=$?

echo
echo "exit $rc"
exit $rc
