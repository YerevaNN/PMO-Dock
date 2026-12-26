#!/bin/bash
# Shared body of the four Phase 2 (test / leaderboard) array scripts. Sourced, not run.
#
# Each phase2_*.slurm file owns its own #SBATCH block -- the walltime and memory evidence
# differs per task and belongs next to the line it sizes -- and delegates everything that
# is identical to the functions here: environment, the in-allocation oracle, the frozen
# config assertion, and the verification block.
#
# The caller sets, before sourcing:
#   TASK_LABEL   short name, used for the per-array output subtree
#   SHARD_NAME   this array task's slice (e.g. the target), used for its OUT_DIR
# and afterwards calls, in order:
#   p2_setup_env
#   p2_assert_frozen_config <config.json> <sigma> <batch_size> <bucket_size|->
#   p2_start_oracle          -> exports DOCKING_VINA_URL
#   ... the runner ...
#   p2_verify <expected_runs> <budget> <elapsed_s> <runner_rc>

set -euo pipefail

p2_setup_env() {
  : "${TASK_LABEL:?p2_setup_env: set TASK_LABEL before sourcing}"
  : "${SHARD_NAME:?p2_setup_env: set SHARD_NAME before sourcing}"

  export PROJECT_ROOT="${PROJECT_ROOT:-$HOME/projects/PMO-Dock}"
  export SCRATCH_ROOT="${SCRATCH_ROOT:-${WEKA_ROOT:-/nfs/dgx/raid/chem/$USER}}"

  # One OUT_DIR per array task, for the same reason sweep_array.slurm has one:
  # benchmark/experiment_utils.py:_next_exp_dir() chooses exp-N by testing which
  # directories do not exist and only creates it later, inside the runner. Five tasks
  # starting together would all choose exp-0 and interleave their writes. Underneath
  # this root get_log_dir() still writes the standard
  # <method>/<task>/<date>/<exp-N>/... layout, unchanged.
  P2_ROOT="$SCRATCH_ROOT/results/phase2/${TASK_LABEL}-${SLURM_ARRAY_JOB_ID:-local}"
  export OUT_DIR="$P2_ROOT/$SHARD_NAME"

  export REINVENT_PRIOR_BASE="${REINVENT_PRIOR_BASE:-$SCRATCH_ROOT/large-assets/reinvent4/src/priors}"
  export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"

  ORACLE_PY="${ORACLE_PY:-$HOME/miniforge3/envs/genmol/bin/python}"
  REINVENT_PY="${REINVENT_PY:-$SCRATCH_ROOT/envs/reinvent4/bin/python}"

  # NUM_CPU_DOCK stays at 2: job 500325 showed --cpu 1 and --cpu 2 differ by no more than
  # two runs of the SAME setting differ, and job 500359 showed the slot count is already
  # on a flat part of the curve, so there is nothing to gain by moving it.
  export NUM_CPU_DOCK="${NUM_CPU_DOCK:-2}"
  # MAX_CONCURRENT_DOCKING is deliberately NOT exported. The oracle's own default is
  # 1.5x cores / NUM_CPU_DOCK from sched_getaffinity
  # (benchmark/docking_oracle/docking.py:_default_max_concurrent), a measured value that
  # sweep_array.slurm used to overwrite with a 1.0x guess -- see
  # reports/2026-12-04-arubani-port/04-resource-utilisation.md section 1.
  export PATH="$(dirname "$ORACLE_PY"):$PATH"

  echo "host:    $(hostname)   job: ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-none}}_${SLURM_ARRAY_TASK_ID:-0}"
  echo "task:    $TASK_LABEL   shard: $SHARD_NAME"
  echo "out:     $OUT_DIR"
  echo "cpus:    ${SLURM_CPUS_PER_TASK:-?}   mem: ${SLURM_MEM_PER_NODE:-?}M"
  echo "docking: num_cpu=$NUM_CPU_DOCK  max_concurrent=<oracle default, 1.5x cores / num_cpu>"
}

# Phase 2 is the leaderboard run, so it must execute the configuration BEST_HPARAMS.md
# names and nothing else. The runner CLI has no --sigma/--batch_size/--bucket_size flag
# (reinvent_hit_runner.py:45-60): the only routes are the config JSON or a grid file. So
# the config is checked here, at second one, rather than discovered after a day of
# docking. Pass "-" for a field the frozen row does not pin.
p2_assert_frozen_config() {
  local cfg="$1" want_sigma="$2" want_batch="$3" want_bucket="$4"
  [[ "$cfg" = /* ]] || cfg="$PROJECT_ROOT/$cfg"
  echo "config:  $cfg   (asserting sigma=$want_sigma batch_size=$want_batch bucket_size=$want_bucket)"
  "$REINVENT_PY" - "$cfg" "$want_sigma" "$want_batch" "$want_bucket" <<'PY'
import json, sys
path, want_sigma, want_batch, want_bucket = sys.argv[1:5]
cfg = json.load(open(path))
# run_staged_learning.py honours a top-level diversity_filter and learning_strategy, with
# the last stage able to override; check the stage first and fall back to the top level.
learning = cfg["stage"][-1].get("learning_strategy") or cfg.get("learning_strategy") or {}
dfilter = cfg["stage"][-1].get("diversity_filter") or cfg.get("diversity_filter") or {}
got = {
    "sigma": learning.get("sigma"),
    "batch_size": cfg["parameters"].get("batch_size"),
    "bucket_size": dfilter.get("bucket_size"),
}
bad = []
for key, want in (("sigma", want_sigma), ("batch_size", want_batch), ("bucket_size", want_bucket)):
    if want == "-":
        continue
    if str(got[key]) != want:
        bad.append(f"  {key}: config has {got[key]!r}, BEST_HPARAMS.md says {want}")
if bad:
    sys.exit(
        "FAIL: %s does not hold the frozen Phase 2 configuration.\n%s\n"
        "This job would produce a leaderboard number for a configuration nobody chose.\n"
        "Edit the config (or point CONFIG= at one that matches) and resubmit."
        % (path, "\n".join(bad))
    )
print("config matches BEST_HPARAMS.md: " + ", ".join(f"{k}={v}" for k, v in got.items()))
PY
}

# Phase 2 writes leaderboard rows, so it must run ONLY held-out test tasks. The sweep
# scripts enforce the opposite -- validation tasks only -- and between them no run can
# land on the wrong side of the split without a job refusing to start.
#
# This matters more than it looks. All three Phase 2 scripts were written with
# `--array=0-4` spanning every target or antitarget pair, which silently included the
# validation tasks the configuration had just been tuned on. Reporting those as test
# numbers is a leak that is invisible in the output: the table simply has more columns.
#
#   p2_assert_test_task hit  --target braf
#   p2_assert_test_task lead --target braf --seed-mols "0 1 2"
#   p2_assert_test_task spec --antitarget 4l00
p2_assert_test_task() {
  local category="$1"; shift
  "$REINVENT_PY" - "$category" "$@" <<'PY'
import sys
from benchmark.splits import is_test_task

category, rest = sys.argv[1], sys.argv[2:]
opts = dict(zip(rest[::2], rest[1::2]))
target = opts.get("--target")
antitarget = opts.get("--antitarget")
mols = [int(x) for x in opts.get("--seed-mols", "").split()] or [None]

bad = []
for mol in mols:
    if not is_test_task(category, target=target, seed_mol=mol, antitarget=antitarget):
        label = f"{target}" if mol is None else f"{target} mol {mol}"
        bad.append(label if category != "spec" else f"6nzp-{antitarget}")
if bad:
    sys.exit(
        f"REFUSING: these {category} tasks are VALIDATION tasks, not held-out test "
        f"tasks:\n  " + "\n  ".join(bad) + "\n"
        "Phase 2 writes leaderboard rows. A validation task reported as a test number is "
        "a leak,\nand the configuration was tuned on exactly these tasks. Submit only the "
        "held-out array\nindices -- benchmark/splits.py names them."
    )
what = antitarget if category == "spec" else target
print(f"split check: {category} {what} {mols if mols != [None] else ''} -- held-out test task, OK")
PY
}

# The mirror image, for a run on VALIDATION tasks at the frozen configuration. Spec has
# no validation numbers at all -- its row in BEST_HPARAMS.md was inherited from hit rather
# than swept -- so a paper update needs the two validation antitargets run at the same
# configuration the test tasks will use.
#
# This checks POSITIVE membership in the validation tuple rather than `not
# is_test_task`. The difference matters: is_test_task returns False for an antitarget it
# has never heard of, so a typo would sail through a negated check and be reported as a
# validation number.
#
#   p2_assert_validation_task spec --antitarget 7uyt
#   p2_assert_validation_task hit  --target parp1
p2_assert_validation_task() {
  local category="$1"; shift
  "$REINVENT_PY" - "$category" "$@" <<'PYVALID'
import sys
from benchmark.splits import (
    HIT_VALIDATION_TARGETS, LEAD_VALIDATION_TASKS, SPEC_VALIDATION_ANTITARGETS,
)

category, rest = sys.argv[1].lower(), sys.argv[2:]
opts = dict(zip(rest[::2], rest[1::2]))
target, antitarget = opts.get("--target"), opts.get("--antitarget")
mols = [int(x) for x in opts.get("--seed-mols", "").split()] or [None]

if category == "hit":
    ok, what = target in HIT_VALIDATION_TARGETS, target
elif category == "spec":
    ok, what = antitarget in SPEC_VALIDATION_ANTITARGETS, antitarget
elif category == "lead":
    ok = all((target, m) in LEAD_VALIDATION_TASKS for m in mols)
    what = f"{target} mols {mols}"
else:
    sys.exit(f"unknown task category {category!r}")

if not ok:
    sys.exit(
        f"REFUSING: {category} {what!r} is not a VALIDATION task.\n"
        "This script runs validation tasks only. A held-out test task belongs in the\n"
        "phase2_* launchers, and a name this module does not recognise is a typo --\n"
        "benchmark/splits.py enumerates both sides of the split."
    )
print(f"split check: {category} {what} -- validation task, OK")
PYVALID
}

# One oracle process per array task. Not two: job 500361's 14% single-interpreter penalty
# was measured for ONE oracle serving 120 cores; at ~24 cores per task this is the same
# cores-per-oracle regime as that job's 8-process row, which was the fastest it measured.
p2_start_oracle() {
  local base_port="${1:-5200}"
  local port=$(( base_port + ${SLURM_ARRAY_TASK_ID:-0} ))
  while ss -tln 2>/dev/null | grep -q ":${port} "; do port=$(( port + 100 )); done
  P2_ORACLE_URL="http://127.0.0.1:${port}"

  local log_dir="$SCRATCH_ROOT/results/slurm_logs/${SLURM_JOB_NAME:-reinvent4_phase2}"
  mkdir -p "$log_dir"
  P2_ORACLE_LOG="$log_dir/${SLURM_ARRAY_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}.oracle.log"

  cd "$PROJECT_ROOT"
  "$ORACLE_PY" benchmark/docking_oracle/oracle_app.py --host 127.0.0.1 --port "$port" \
    > "$P2_ORACLE_LOG" 2>&1 &
  P2_ORACLE_PID=$!
  trap 'kill "$P2_ORACLE_PID" 2>/dev/null || true' EXIT

  echo "oracle:  pid $P2_ORACLE_PID on $P2_ORACLE_URL   log $P2_ORACLE_LOG"
  local i
  for i in $(seq 1 180); do
    curl -fsS "$P2_ORACLE_URL/health" > /dev/null 2>&1 && break
    if ! kill -0 "$P2_ORACLE_PID" 2>/dev/null; then
      echo "FAIL: oracle died during startup; see $P2_ORACLE_LOG" >&2
      tail -40 "$P2_ORACLE_LOG" >&2
      exit 1
    fi
    sleep 2
  done
  curl -fsS "$P2_ORACLE_URL/health" > /dev/null || {
    echo "FAIL: oracle never became healthy" >&2; tail -40 "$P2_ORACLE_LOG" >&2; exit 1
  }
  echo "oracle:  healthy"
  export DOCKING_VINA_URL="$P2_ORACLE_URL"
}

# The invariant this job exists to satisfy: exactly <expected_runs> history.csv files,
# each with exactly <budget> data rows. A Phase 2 task that produced nothing, or produced
# truncated histories, must not exit 0 -- a silent short history becomes a wrong hit rate
# in task_metrics.py, which is a worse outcome than a failed job.
p2_verify() {
  local expected_runs="$1" budget="$2" elapsed="$3" runner_rc="$4"
  echo
  echo "=== verification ==="
  local rc=0
  local hists=()
  mapfile -t hists < <(find "$OUT_DIR" -name history.csv 2>/dev/null | sort)

  echo "history.csv files: ${#hists[@]} (expected $expected_runs)"
  if (( ${#hists[@]} != expected_runs )); then
    echo "FAIL: wrong number of runs under $OUT_DIR" >&2
    rc=1
  fi

  local short=0 h rows
  for h in "${hists[@]}"; do
    rows=$(awk 'END {print NR - 1}' "$h")
    if [[ "$rows" != "$budget" ]]; then
      echo "FAIL: $rows rows (expected $budget): $h" >&2
      short=$(( short + 1 ))
    fi
    if [[ ! -s "$(dirname "$h")/config.json" ]]; then
      echo "FAIL: no config.json beside $h -- the run is not self-describing" >&2
      short=$(( short + 1 ))
    fi
  done
  if (( short == 0 )); then
    echo "every history has exactly $budget rows, each with its config.json"
  else
    rc=1
  fi

  local calls=$(( expected_runs * budget ))
  echo
  echo "=== sizing feedback: put these in the report and in the #SBATCH comments ==="
  echo "runner exit=$runner_rc  wall=${elapsed}s for $expected_runs runs x $budget calls"
  if (( elapsed > 0 )); then
    echo "per oracle call: $(awk -v e="$elapsed" -v n="$calls" 'BEGIN{printf "%.4f", e/n}') s"
    echo "aggregate:       $(awk -v e="$elapsed" -v n="$calls" 'BEGIN{printf "%.2f", n/e}') calls/s on ${SLURM_CPUS_PER_TASK:-?} CPUs"
  fi
  if [[ -n "${SLURM_ARRAY_JOB_ID:-}" ]]; then
    echo "CPU utilisation = TotalCPU / (Elapsed x AllocCPUS):"
    echo "  sacct -j ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0} --format=JobID,State,Elapsed,AllocCPUS,TotalCPU,MaxRSS"
    echo "  array 500310 ran this benchmark at 54.5%; anything near that means cores were held idle."
    echo "aggregate throughput for the WHOLE array must use Start/End, not one task's Elapsed:"
    echo "  sacct -j ${SLURM_ARRAY_JOB_ID} --format=JobID,Start,End   (see 05-oracle-saturation.md section 4)"
  fi

  (( runner_rc == 0 )) || rc="$runner_rc"
  echo
  echo "verification: $([[ $rc -eq 0 ]] && echo PASS || echo FAIL)"
  return "$rc"
}
