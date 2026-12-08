#!/bin/bash
# Machine profile resolution, sourced by every reinvent4 SLURM script.
#
#   PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
#   source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
#
# WHY THIS EXISTS. Every script used to carry arubani's paths as its own defaults --
# `$HOME/projects/PMO-Dock`, `/nfs/dgx/raid/chem/$USER`, `$HOME/miniforge3/envs/genmol`.
# They were overridable by environment variable, but the override had to be remembered on
# every submission, and `REINVENT_PY` was not overridable at all. Moving to a second
# machine therefore meant editing the body of a dozen scripts, with a silent wrong answer
# (the wrong conda env, results written somewhere unintended) as the failure mode.
#
# Now the body of every script is machine-neutral and one file per machine holds the
# paths. What is left to adapt by hand is the `#SBATCH` block -- partition, cpus, mem,
# gres, time, and the log paths, which SLURM reads before any shell runs and which
# therefore CANNOT come from here. `reinvent4/slurm/preflight.sh` checks that those
# directives agree with the profile, so a missed edit is caught before a job is queued
# rather than after it lands on the wrong partition.
#
# Selecting a profile:
#   PMO_MACHINE=<name>   explicit, wins over everything
#   otherwise            SLURM's ClusterName, then the hostname
# Profiles live in reinvent4/slurm/machines/<name>.env. Copy template.env to start one.

set -euo pipefail

if [[ -z "${PROJECT_ROOT:-}" ]]; then
  echo "_machine.sh: PROJECT_ROOT must be set before sourcing this file" >&2
  exit 1
fi

_pmo_machines_dir="$PROJECT_ROOT/reinvent4/slurm/machines"

# ------------------------------------------------------------------ pick the profile
if [[ -z "${PMO_MACHINE:-}" ]]; then
  # ClusterName is what SLURM itself calls this cluster, and is stable across nodes and
  # login shells in a way that a hostname is not. `dgx` is a node name; `arubani` is the
  # cluster. Fall back to the short hostname only if scontrol is unavailable.
  # The trailing `|| true` is load-bearing. `scontrol show config` prints the whole
  # config and THEN exits 1 whenever the primary slurmctld is reported down (it is on
  # yerevann-cluster, where a backup serves and every other SLURM command works). With
  # this file's `set -e` and `set -o pipefail`, that non-zero status killed the shell
  # that sourced this file -- every launcher and preflight.sh died silently right here,
  # after printing nothing. arubani's controller is up, so it never showed there.
  PMO_MACHINE="$(scontrol show config 2>/dev/null \
    | sed -n 's/^ClusterName[[:space:]]*=[[:space:]]*//p' | tr -d '[:space:]' || true)"
  # NOT `[[ -z ... ]] && PMO_MACHINE=...`: when ClusterName resolves, that test is false,
  # the enclosing `if` block returns 1, and this file's own `set -e` then kills the shell
  # that sourced it -- every launcher, and preflight.sh, dying immediately after printing
  # the profile banner. An `if` block returns 0 when its condition is false; a trailing
  # `&&` list does not. Found porting to yerevann-cluster, where it broke everything.
  if [[ -z "$PMO_MACHINE" ]]; then
    PMO_MACHINE="$(hostname -s 2>/dev/null || echo unknown)"
  fi
fi

_pmo_profile="$_pmo_machines_dir/$PMO_MACHINE.env"

if [[ ! -f "$_pmo_profile" ]]; then
  {
    echo "ERROR: no machine profile for '$PMO_MACHINE'."
    echo "       Looked for: $_pmo_profile"
    echo "       Available:"
    for _p in "$_pmo_machines_dir"/*.env; do
      [[ -e "$_p" ]] || continue
      echo "         $(basename "$_p" .env)"
    done
    echo
    echo "       To add this machine:"
    echo "         cp $_pmo_machines_dir/template.env $_pmo_profile"
    echo "         \$EDITOR $_pmo_profile"
    echo "       Then run reinvent4/slurm/preflight.sh before submitting anything."
  } >&2
  exit 1
fi

# shellcheck source=/dev/null
source "$_pmo_profile"

# ------------------------------------------------------------------------- the values
# Each may be overridden per submission; the profile is the default, not a ceiling.
export PMO_MACHINE
export SCRATCH_ROOT="${SCRATCH_ROOT:-${WEKA_ROOT:-${PMO_SCRATCH_ROOT:?profile must set PMO_SCRATCH_ROOT}}}"
export REINVENT_PRIOR_BASE="${REINVENT_PRIOR_BASE:-${PMO_PRIOR_BASE:-$SCRATCH_ROOT/large-assets/reinvent4/src/priors}}"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"

ORACLE_PY="${ORACLE_PY:-${PMO_ORACLE_PY:?profile must set PMO_ORACLE_PY}}"
REINVENT_PY="${REINVENT_PY:-${PMO_REINVENT_PY:-$SCRATCH_ROOT/envs/reinvent4/bin/python}}"
CONDA_SH="${CONDA_SH:-${PMO_CONDA_SH:-}}"
export ORACLE_PY REINVENT_PY CONDA_SH

# ------------------------------------------------------------------------ fail early
# A missing interpreter is the difference between a job that dies in its first second and
# one that dies after an hour of queueing, so check both before anything else runs.
for _var in ORACLE_PY REINVENT_PY; do
  _path="${!_var}"
  if [[ ! -x "$_path" ]]; then
    {
      echo "ERROR: $_var is not an executable: $_path"
      echo "       Profile: $_pmo_profile (PMO_MACHINE=$PMO_MACHINE)"
      echo "       Build the environment, or point the profile at the right one."
    } >&2
    exit 1
  fi
done

export PATH="$(dirname "$ORACLE_PY"):$PATH"

echo "machine: $PMO_MACHINE  (profile: ${_pmo_profile#"$PROJECT_ROOT"/})"
echo "paths:   project=$PROJECT_ROOT scratch=$SCRATCH_ROOT"
echo "python:  oracle=$ORACLE_PY"
echo "         agent=$REINVENT_PY"

unset _pmo_machines_dir _pmo_profile _var _path _p
