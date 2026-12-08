#!/bin/bash
# Run the REINVENT4 integration test suite on a compute node.
#   sbatch reinvent4/slurm/tests.slurm
#
# arubani has no CPU-only partition, so this runs on `a100` without --gres.
# Worth running in an allocation rather than in your shell on `dgx`: with REINVENT4 installed the suite
# also validates the shipped configs against upstream's pydantic schema and checks that
# every prior the configs name resolves on disk.
#SBATCH --job-name=reinvent4_tests
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=0:30:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_tests/%j.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/reinvent4_tests/%j.err

set -euo pipefail

# PROJECT_ROOT defaults to the directory sbatch was run from, which is the repo root --
# machine-neutral, unlike the old $HOME/projects/PMO-Dock default. Everything else
# (scratch, interpreters, conda) comes from the machine profile; see _machine.sh.
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
export REINVENT_PRIOR_BASE="${REINVENT_PRIOR_BASE:-$SCRATCH_ROOT/large-assets/reinvent4/src/priors}"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"

source "$CONDA_SH"
eval "$(conda shell.bash hook)"
conda activate "$SCRATCH_ROOT/envs/reinvent4"

echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}"
echo "python: $(command -v python)"

cd "$PROJECT_ROOT"
# Both suites. `benchmark/tests` was omitted until 2026-12-06, which meant the checks that
# matter most to a leaderboard number had never run under SLURM: `test_paper_conformance.py`
# (do the budgets, seed counts and metrics match arXiv:2610.19011) and `test_splits.py`
# (is the validation/test split the one the paper draws). The REINVENT4 suite cannot catch
# a benchmark-side regression, so running it alone was a green tick over an unchecked half.
python -m pytest reinvent4/tests benchmark/tests -q "$@"
