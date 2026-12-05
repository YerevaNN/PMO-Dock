#!/bin/bash
# What does ONE spec oracle call cost, against one hit oracle call, on the same machine?
#   sbatch benchmark/slurm/probe_spec_call_cost.slurm
#   SMILES_FILE=<a run's history.csv> sbatch --cpus-per-task=64 benchmark/slurm/probe_spec_call_cost.slurm
#
# WHY. Sizing a spec sweep needs a number nobody has. A hit oracle call is ONE qvina02
# dock at exhaustiveness 1. A spec oracle call is a 6nzp dock at exhaustiveness 8 PLUS an
# antitarget dock that docking.py runs THREE times with different seeds and aggregates
# (DEFAULT_SPEC_EXHAUSTIVENESS=8, DEFAULT_ANTITARGET_DOCK_REPEATS=3). That is nominally an
# order of magnitude, but "nominally" is doing all the work in that sentence: gen_3d is
# roughly half of a hit call and does not scale with exhaustiveness, so the real ratio is
# smaller than 8x3 and can only be measured.
#
# METHOD. One oracle, one allocation, one load shape, one molecule set -- vary only the
# target. Everything that would otherwise differ between a hit number and a spec number is
# held fixed, so the RATIO is the result and is robust to the things this job does not
# control (core count, the 14% single-process interpreter cost measured in job 500361,
# which applies equally to every target here and therefore cancels).
#
# WHAT IS NOT MEASURED. Absolute calls/s at 64 cores is NOT the 16 calls/s ceiling from
# reports/2026-12-04-arubani-port/05-oracle-saturation.md -- that was ~128 cores at the
# knee. Do not quote the absolute from here as a ceiling; quote the ratio.
#
# REAL MOLECULES, NOT ASPIRIN. 05-oracle-saturation.md section 2 found the built-in pool of small
# drug molecules runs 2.2-2.6x faster than molecules a run actually generated, because
# gen_3d scales with molecular complexity. SMILES_FILE defaults to a finished sweep shard
# so this probe cannot accidentally measure the easy case.
#SBATCH --job-name=probe_spec_call_cost
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
# 24, not the 128 the saturation probe used, and not the 64 this file first asked for.
# Two separate limits, measured at submit time on 2026-12-05, not assumed:
#   * QOS cap cpu=128 per user, and job 500362 (reinvent4_leadfeas) holds 32 of it;
#   * another user holds 100 of the node's 256 CPUs with a second 100-CPU job queued
#     ahead of us, which leaves ~24 free. `sbatch --test-only` at 64 CPUs projected a
#     start 12 days out; at 24 it backfills into the gap now.
# This costs nothing that matters here. The deliverable is a RATIO between four targets
# measured under identical conditions, and every target is equally starved of cores. The
# absolute s/call simply must not be quoted as a throughput -- which the header already
# says, for a different reason.
#SBATCH --cpus-per-task=24
# MEASURED, job 500365: MaxRSS 631 MB. 24G was a 38x over-request -- the estimate below
# counted concurrent docking processes but those are children, not resident in the job's
# own RSS accounting the way it assumed. 4G is 6x the measured peak and still ample.
# (An implicit --mem would take 24 x DefMemPerCPU 4000MB = 96G of the 500G cap for nothing.)
#SBATCH --mem=4G
# MEASURED, job 500365: 14:15 elapsed at these defaults on 24 cores (projection was ~26
# min, so the estimate was 1.8x high). 30 min is 2.1x the measurement, which keeps room
# for a slower shape via CALLS_* without being so long it loses backfill priority.
#SBATCH --time=00:30:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/probe_spec_call_cost/%j.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/probe_spec_call_cost/%j.err

set -euo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-$HOME/projects/PMO-Dock}"
export SCRATCH_ROOT="${SCRATCH_ROOT:-${WEKA_ROOT:-/nfs/dgx/raid/chem/$USER}}"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

ORACLE_PY="${ORACLE_PY:-$HOME/miniforge3/envs/genmol/bin/python}"
export PATH="$(dirname "$ORACLE_PY"):$PATH"

CPUS="${SLURM_CPUS_PER_TASK:-24}"
export NUM_CPU_DOCK="${NUM_CPU_DOCK:-2}"

# A finished hit-sweep shard. The same molecules go to every target, which is what makes
# the per-target numbers a ratio rather than four unrelated measurements.
SMILES_FILE="${SMILES_FILE:-$SCRATCH_ROOT/results/reinvent4/hit/2026-12-04-hparam/exp-2/parp1/seed-0/history.csv}"

# Load shape, identical for every target. 2x32 = 64 molecules in flight against ~18
# docking slots (24 cores x 1.5 / NUM_CPU_DOCK 2), so the oracle stays fed without the
# queue growing so long that p95 stops meaning anything. Past the knee for this core
# count, and equally so for every target -- which is the only property the ratio needs.
CLIENTS="${CLIENTS:-2}"
BATCH="${BATCH:-32}"

OUT="$SCRATCH_ROOT/results/probes/spec_call_cost/${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
cd "$PROJECT_ROOT"

echo "host:    $(hostname)   job: ${SLURM_JOB_ID:-none}"
echo "cpus:    $CPUS   num_cpu_dock=$NUM_CPU_DOCK"
echo "shape:   clients=$CLIENTS batch=$BATCH (in flight $((CLIENTS * BATCH)))"
echo "smiles:  $SMILES_FILE"
echo "out:     $OUT"
echo

[[ -f "$SMILES_FILE" ]] || { echo "FAIL: SMILES_FILE not found: $SMILES_FILE" >&2; exit 1; }

# --- one oracle for every target ----------------------------------------------------------
PORT=5500
while ss -tln 2>/dev/null | grep -q ":${PORT} "; do PORT=$((PORT + 1)); done
ORACLE_URL="http://127.0.0.1:${PORT}"
ORACLE_LOG="$OUT/oracle.log"

"$ORACLE_PY" benchmark/docking_oracle/oracle_app.py --host 127.0.0.1 --port "$PORT" \
  > "$ORACLE_LOG" 2>&1 &
ORACLE_PID=$!
cleanup() { kill "$ORACLE_PID" 2>/dev/null || true; }
trap cleanup EXIT

echo "oracle pid $ORACLE_PID on $ORACLE_URL"
for _ in $(seq 1 180); do
  curl -fsS "$ORACLE_URL/health" > /dev/null 2>&1 && break
  if ! kill -0 "$ORACLE_PID" 2>/dev/null; then
    echo "FAIL: oracle died during startup"; tail -40 "$ORACLE_LOG"; exit 1
  fi
  sleep 2
done
curl -fsS "$ORACLE_URL/health" > /dev/null || { echo "FAIL: oracle not healthy"; tail -40 "$ORACLE_LOG"; exit 1; }
echo "oracle healthy"
echo
echo "--- what the oracle thinks it is running (exhaustiveness per target) ---"
curl -fsS "$ORACLE_URL/health"
echo
echo

# --- the points ---------------------------------------------------------------------------
RESULTS="$OUT/spec_call_cost.csv"
"$ORACLE_PY" benchmark/tests/loadtest_oracle.py --header > "$RESULTS"

# Call counts fall as the per-call cost rises, so every point takes a similar wall time.
# Rates are rates: a point with fewer calls is not a less valid measurement, only a noisier
# one, and p50/p95 in the CSV show how much noisier.
point() {  # $1 = target, $2 = calls, $3 = what it is
  echo "--- $1 ($3): $2 calls at clients=$CLIENTS batch=$BATCH ---"
  "$ORACLE_PY" benchmark/tests/loadtest_oracle.py \
      --url "$ORACLE_URL" --target "$1" --smiles-file "$SMILES_FILE" \
      --clients "$CLIENTS" --batch-size "$BATCH" --calls "$2" --label "$1" \
    | tee -a "$RESULTS"
  sleep 3
}

point parp1 "${CALLS_HIT:-320}"   "hit baseline, exhaustiveness 1"
point 6nzp  "${CALLS_SPEC:-128}"  "spec on-target, exhaustiveness 8"
point 7uyt  "${CALLS_ANTI:-64}"  "antitarget, exhaustiveness 8 x 3 repeats (validation pair)"
point 4l00  "${CALLS_ANTI:-64}"  "antitarget, exhaustiveness 8 x 3 repeats (test pair)"

# --- the answer -----------------------------------------------------------------------------
echo
echo "=== raw ==="
column -s, -t < "$RESULTS"

echo
echo "=== derived: what one oracle call costs, by task category ==="
"$ORACLE_PY" - "$RESULTS" <<'PY'
import csv, sys

rows = {r["label"]: r for r in csv.DictReader(open(sys.argv[1]))}
need = ["parp1", "6nzp", "7uyt", "4l00"]
missing = [t for t in need if t not in rows]
if missing:
    sys.exit(f"FAIL: no result row for {missing} -- the probe produced nothing usable")

bad = [t for t in need if int(rows[t]["failed_batches"]) > 0]
spc = {t: float(rows[t]["s_per_call"]) for t in need}
if any(v <= 0 for v in spc.values()):
    sys.exit("FAIL: a non-positive s_per_call; the oracle was not actually docking")

hit = spc["parp1"]
print(f"  hit  call (parp1, exh 1)              {hit:8.4f} s")
print(f"  spec on-target (6nzp, exh 8)          {spc['6nzp']:8.4f} s   {spc['6nzp']/hit:5.1f}x hit")
for anti in ("7uyt", "4l00"):
    print(f"  antitarget ({anti}, exh 8 x3)         {spc[anti]:8.4f} s   {spc[anti]/hit:5.1f}x hit")
print()
for anti in ("7uyt", "4l00"):
    total = spc["6nzp"] + spc[anti]
    print(f"  ONE spec call (6nzp + {anti})        {total:8.4f} s   {total/hit:5.1f}x a hit call")
print()
print("  Projected, at this shape and core count -- NOT a ceiling, see the header:")
for anti in ("7uyt", "4l00"):
    total = spc["6nzp"] + spc[anti]
    print(f"    3000-call spec run, 6nzp+{anti}:  {3000*total/3600:6.2f} h   "
          f"(a 3000-call hit run: {3000*hit/3600:.2f} h)")
if bad:
    print()
    print(f"  WARNING: failed batches on {bad} -- treat those rows as unreliable")
PY

echo
echo "=== how to read it ==="
echo "The RATIO is the deliverable. The absolute s/call is at $CPUS cores at one load shape,"
echo "and 05-oracle-saturation.md measured the ceiling at ~128 cores -- they are not the same"
echo "number and must not be quoted as if they were."
echo
echo "csv:   $RESULTS"
echo "sacct -j ${SLURM_JOB_ID:-} --format=JobID,State,Elapsed,AllocCPUS,TotalCPU,MaxRSS"
