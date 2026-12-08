#!/bin/bash
# Check that this machine is ready to run the REINVENT4 experiments, BEFORE queueing any.
#
#   bash reinvent4/slurm/preflight.sh
#
# Read-only, no GPU, a second or two. It does NOT dock anything and does not replace the
# smoke run -- it answers "will these jobs fail in their first minute", which is the
# question worth answering while a queue is long. A missing conda env or a partition
# typo otherwise costs a full wait before it is discovered.
#
# Exit 0 = ready. Exit 1 = at least one hard failure; the output names each one.
# Warnings do not fail the run: they are things to look at, not things that stop a job.

set -uo pipefail   # NOT -e: this script's job is to collect failures, not stop at one

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$PROJECT_ROOT"

FAIL=0
WARN=0
ok()   { printf '  \033[32mok\033[0m    %s\n' "$*"; }
bad()  { printf '  \033[31mFAIL\033[0m  %s\n' "$*"; FAIL=$((FAIL + 1)); }
warn() { printf '  \033[33mwarn\033[0m  %s\n' "$*"; WARN=$((WARN + 1)); }
head_() { printf '\n\033[1m%s\033[0m\n' "$*"; }

head_ "1. Machine profile"
# Sourced in a subshell first so a failure here is reported rather than exiting us.
if ! ( PROJECT_ROOT="$PROJECT_ROOT"; source reinvent4/slurm/_machine.sh ) >/dev/null 2>&1; then
  ( PROJECT_ROOT="$PROJECT_ROOT"; source reinvent4/slurm/_machine.sh ) 2>&1 | sed 's/^/  /'
  bad "machine profile did not resolve -- nothing else can be checked"
  echo
  echo "Preflight FAILED ($FAIL hard)."
  exit 1
fi
# shellcheck source=/dev/null
source reinvent4/slurm/_machine.sh >/dev/null
# _machine.sh runs `set -euo pipefail`, which LEAKS into this shell and overrides the
# `set -uo pipefail` chosen at the top of this file. Under -e the first command that
# returns non-zero kills this script mid-section, printing nothing further -- which reads
# as "preflight stopped caring" rather than as an error. Restore the contract: this
# script's whole job is to collect failures and keep going.
set +e +o pipefail
ok "profile $PMO_MACHINE resolved"
ok "scratch root $SCRATCH_ROOT"

head_ "2. Interpreters and environments"
# _machine.sh already refused to load if these were not executable, so reaching here
# means both exist. What is left is whether they can import what the runs need.
if "$ORACLE_PY" -c "import flask, rdkit" 2>/dev/null; then
  ok "oracle env imports flask and rdkit"
else
  bad "oracle env cannot import flask and/or rdkit: $ORACLE_PY"
fi

OBABEL="$(dirname "$ORACLE_PY")/obabel"
if [[ -x "$OBABEL" ]]; then
  OB_VERSION="$("$OBABEL" -V 2>&1 | head -1)"
  ok "Open Babel: $OB_VERSION"
  warn "record that version in the machine's report -- docking scores are NOT comparable"
  warn "  molecule-for-molecule across Open Babel versions, or with other machines"
else
  bad "no obabel beside the oracle python ($OBABEL); 3D embedding will fail"
fi

if "$REINVENT_PY" -c "import reinvent" 2>/dev/null; then
  ok "agent env imports reinvent"
else
  bad "agent env cannot import reinvent: $REINVENT_PY"
fi

if "$REINVENT_PY" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  ok "agent env sees a CUDA device"
else
  warn "agent env sees no CUDA device here (expected on a login node; the job needs one)"
fi

head_ "3. Repo data"
for f in benchmark/actives.csv benchmark/splits.py benchmark/docking_oracle/oracle_app.py; do
  [[ -f "$f" ]] && ok "$f" || bad "missing: $f"
done

GRIDS="benchmark/docking_oracle/docking_grids"
if [[ -x "$GRIDS/qvina02" ]]; then
  ok "$GRIDS/qvina02 is executable"
else
  bad "missing or not executable: $GRIDS/qvina02"
fi
# Every target the experiments touch, from the split rather than a hand-written list.
for t in $("$ORACLE_PY" -c "
import sys; sys.path.insert(0, '.')
from benchmark.splits import HIT_VALIDATION_TARGETS, HIT_TEST_TARGETS
print(' '.join(HIT_VALIDATION_TARGETS + HIT_TEST_TARGETS))" 2>/dev/null); do
  if compgen -G "$GRIDS/$t*" >/dev/null; then ok "docking grid: $t"; else bad "no docking grid for $t"; fi
done

head_ "4. Priors"
if [[ -d "$REINVENT_PRIOR_BASE" ]]; then
  N=$(find "$REINVENT_PRIOR_BASE" -maxdepth 1 -name "*.prior" -o -maxdepth 1 -name "*.chkpt" 2>/dev/null | wc -l)
  (( N > 0 )) && ok "$N prior file(s) in $REINVENT_PRIOR_BASE" \
               || bad "no .prior/.chkpt files in $REINVENT_PRIOR_BASE"
else
  bad "prior directory does not exist: $REINVENT_PRIOR_BASE"
fi

head_ "5. Writable paths"
for d in "$SCRATCH_ROOT" "$SCRATCH_ROOT/results"; do
  if mkdir -p "$d" 2>/dev/null && [[ -w "$d" ]]; then ok "writable: $d"; else bad "not writable: $d"; fi
done
AVAIL_G=$(df -BG --output=avail "$SCRATCH_ROOT" 2>/dev/null | tail -1 | tr -dc '0-9')
if [[ -n "$AVAIL_G" ]]; then
  (( AVAIL_G >= 50 )) && ok "scratch has ${AVAIL_G}G free" \
                      || warn "scratch has only ${AVAIL_G}G free"
fi

head_ "6. SBATCH directives vs the profile"
# These are the lines a human must adapt per machine: SLURM reads them before any shell
# runs, so they cannot come from the profile. This is the check that a missed edit does
# not cost a queue slot.
for s in reinvent4/slurm/*.slurm; do
  part=$(sed -n 's/^#SBATCH --partition=//p' "$s" | head -1)
  if [[ -z "$part" ]]; then
    bad "$s has no '#SBATCH --partition=' line"
  elif [[ " $PMO_ALLOWED_PARTITIONS " != *" $part "* ]]; then
    bad "$s: partition '$part' is not in PMO_ALLOWED_PARTITIONS ($PMO_ALLOWED_PARTITIONS)"
  fi
  out=$(sed -n 's/^#SBATCH --output=//p' "$s" | head -1)
  if [[ -n "$out" && "$out" != "$PMO_LOG_ROOT"* ]]; then
    bad "$s: --output is '$out', which is not under PMO_LOG_ROOT ($PMO_LOG_ROOT)"
  fi
done
(( FAIL == 0 )) && ok "every script's partition and log path agrees with the profile"

head_ "7. The partitions actually exist and are up"
for p in $PMO_ALLOWED_PARTITIONS; do
  state=$(sinfo -h -p "$p" -o "%a %D %t" 2>/dev/null | head -1)
  if [[ -z "$state" ]]; then
    bad "partition '$p' does not exist on this cluster"
  elif [[ "$state" != up* ]]; then
    bad "partition '$p' is not up: $state"
  else
    ok "partition '$p': $state"
  fi
done

head_ "8. Limits, for sizing the resource block"
# Reported, not enforced. A resource block copied from another machine is usually wrong
# in exactly these three numbers.
# `|| true`: scontrol prints the config and then exits 1 whenever the primary slurmctld
# is reported down (it is on yerevann-cluster, where a backup serves it). The value is
# still correct; only the status is not.
real_defmem=$(scontrol show config 2>/dev/null | sed -n 's/^DefMemPerCPU *= *//p' | tr -dc '0-9' || true)
real_qos=$(sacctmgr -nP show qos format=Name,MaxTRESPerUser 2>/dev/null \
           | awk -F'|' '$1=="normal"{print $2}')
printf '  profile says: cpu cap %s, mem cap %sG, %s GPUs, DefMemPerCPU %s MB\n' \
  "${PMO_QOS_CPU_CAP:-?}" "${PMO_QOS_MEM_CAP_GB:-?}" "${PMO_GPUS:-?}" "${PMO_DEF_MEM_PER_CPU_MB:-?}"
printf '  machine says: QOS normal MaxTRESPerUser = %s, DefMemPerCPU = %s MB\n' \
  "${real_qos:-<none found>}" "${real_defmem:-<unknown>}"
if [[ -n "$real_defmem" && -n "${PMO_DEF_MEM_PER_CPU_MB:-}" && "$real_defmem" != "$PMO_DEF_MEM_PER_CPU_MB" ]]; then
  warn "DefMemPerCPU disagrees with the profile -- update the profile"
fi
warn "array width is bounded by (cpu cap / --cpus-per-task) AND by GPUs at --gres=gpu:1;"
warn "  size the '%N' in --array=0-M%N from the smaller of the two"

printf '\n\033[1mPreflight: %d failure(s), %d warning(s).\033[0m\n' "$FAIL" "$WARN"
if (( FAIL > 0 )); then
  echo "Fix the failures above before submitting. Nothing here has been queued."
  exit 1
fi
echo "Ready. Next step is the smoke run, not the full sweep:"
echo "  sbatch reinvent4/slurm/smoke.slurm"
echo "See reports/2026-12-04-arubani-port/11-porting-the-experiments.md for the rest."
