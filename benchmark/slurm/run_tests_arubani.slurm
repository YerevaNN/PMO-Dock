#!/bin/bash
# benchmark/ unit tests, on `arubani`.
#   sbatch benchmark/slurm/run_tests_arubani.slurm
#
# `benchmark/slurm/run_tests.slurm` is the yerevann-cluster job and does not run here:
# it names `--partition=research_cpu` and `/mnt/weka/gsimonyan/...`, neither of which
# exists on this machine. This is the same pytest invocation against arubani's paths.
#
# The env is `genmol` rather than a bare numpy env, because
# `benchmark/tests/test_oracle_determinism.py` shells out to the real `obabel` -- its
# whole point is to catch an Open Babel upgrade taking the deterministic `--gen3D fast`
# path away, which an env without Open Babel would silently skip.
#
# CPU-only: no --gres.
#SBATCH --job-name=bm_tests
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
# Explicit because DefMemPerCPU here is 4000 MB. The tests fake out qvina02 entirely;
# the only real subprocess is obabel, at a few hundred MiB.
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/bm_tests/%j.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/bm_tests/%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
TEST_PY="${TEST_PY:-$HOME/miniforge3/envs/genmol/bin/python}"
export PATH="$(dirname "$TEST_PY"):$PATH"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

mkdir -p "/nfs/dgx/raid/chem/${USER}/results/slurm_logs/bm_tests"
cd "$PROJECT_ROOT"

echo "host:   $(hostname)  job: ${SLURM_JOB_ID:-none}"
echo "python: $TEST_PY"
"$TEST_PY" -VV
echo "obabel: $(command -v obabel || echo '(none -- the real-obabel tests will skip)')"
echo

"$TEST_PY" -m pytest benchmark/tests/ -v
