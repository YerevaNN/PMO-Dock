#!/bin/bash
# Find the docking oracle's throughput ceiling on one big allocation, and what is
# saturated at it.
#   sbatch benchmark/slurm/oracle_saturation.slurm            # 128 CPUs, the whole QOS cap
#   CPUS=64 sbatch --cpus-per-task=64 benchmark/slurm/oracle_saturation.slurm
#
# WHY THIS EXISTS. Every throughput number on this benchmark came from a sweep: one
# allocation shape, one client, whatever concurrency the runner happened to use. Job
# 500294 measured 0.185 s/call at 32 CPUs, array 500310 measured 0.43 s/call at 16. Two
# points from two different shapes cannot say where the ceiling is, or which resource it
# is a ceiling of -- and the whole question of how to carve 128 CPUs into jobs depends on
# exactly that.
#
# So: hold the allocation fixed at the full per-user cap, hold the molecules fixed, and
# vary the load until throughput stops rising. The knee, and what is busy at the knee, is
# the answer.
#
# CPU-ONLY ON PURPOSE -- no --gres. This measures the oracle, which never touches the GPU.
# Separating it from the generator is the point: once the CPU ceiling is known, the next
# question ("can one runner on one GPU reach it?") becomes answerable, and a job that
# measured both at once could not answer either.
#
# WHAT IT EXPECTS TO FIND, so a null result is still readable. docking.py has two
# concurrency knobs that do not line up:
#   * MAX_CONCURRENT_DOCKING is a semaphore around qvina02 ONLY, acquired inside
#     docking().
#   * the per-request thread pool is max_workers = min(len(smiles_list), 200) -- sized by
#     the CALLER's batch size -- and gen_3d() runs inside it but OUTSIDE that semaphore.
# A batch of 64 therefore starts 64 unthrottled `obabel --gen3D` processes and only then
# queues them through a much smaller docking semaphore. If gen_3d is roughly half the cost
# per call (session "why the docking oracle doesn't reproduce" measured it at 0.212 s/call
# against a 0.372-0.43 s/call total), that convoy is where the missing CPU time went --
# not the `--cpu 2` slack reported in reports/2026-12-04-arubani-port/04-resource-
# utilisation.md, which is real but smaller.
#
# The process sampler below tests that directly, by counting obabel and qvina02 processes
# once a second. It needs no instrumentation inside the oracle -- which matters, because
# another session is editing docking.py in this same checkout and two writers on one file
# is how a measurement gets quietly invalidated.
#SBATCH --job-name=oracle_saturation
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
# The whole QOS cap (cpu=128 per user). Deliberate: the ceiling being measured is the
# ceiling of everything this account can run at once, so measuring it on less would need
# an extrapolation, and extrapolating is what put two incompatible numbers in the reports
# to begin with. Nothing else of ours can run while this does -- it is minutes, not hours.
#SBATCH --cpus-per-task=128
# ~128 concurrent obabel/qvina02 at ~25 MiB each is ~3.2 GiB; Flask and the loaded grids
# add little. 64G is generous and stays far under the QOS mem=500G cap, which an implicit
# --mem would blow through at 128 CPUs x DefMemPerCPU 4000 MB = 512G.
#SBATCH --mem=64G
# 11 load points. The slowest (1 client) is the floor of the curve and dominates: at array
# 500310's 0.43 s/call it would be ~275 s for 640 calls, and the rest are faster by
# construction. ~25 min expected, 1.5 h requested because the whole point is that the
# throughput here is not yet known.
#SBATCH --time=01:30:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/oracle_saturation/%j.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/oracle_saturation/%j.err

set -euo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-$HOME/projects/PMO-Dock}"
export SCRATCH_ROOT="${SCRATCH_ROOT:-${WEKA_ROOT:-/nfs/dgx/raid/chem/$USER}}"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

ORACLE_PY="${ORACLE_PY:-$HOME/miniforge3/envs/genmol/bin/python}"
export PATH="$(dirname "$ORACLE_PY"):$PATH"

CPUS="${SLURM_CPUS_PER_TASK:-128}"
TARGET="${TARGET:-parp1}"
CALLS="${CALLS:-640}"

export NUM_CPU_DOCK="${NUM_CPU_DOCK:-2}"
# Left unset so the oracle applies its own 1.5x-cores default
# (docking.py:_default_max_concurrent) = 1.5 * 128 / 2 = 96 docking slots. Overriding it
# is one of the variables under test, not a thing to hard-code here.
SLOTS_EXPECTED=$(( CPUS / NUM_CPU_DOCK * 3 / 2 ))

OUT="$SCRATCH_ROOT/results/probes/oracle_saturation/${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
cd "$PROJECT_ROOT"

echo "host:   $(hostname)  job: ${SLURM_JOB_ID:-none}"
echo "cpus:   $CPUS   num_cpu_dock=$NUM_CPU_DOCK   expected docking slots ~$SLOTS_EXPECTED"
echo "target: $TARGET   calls per load point: $CALLS"
echo "out:    $OUT"
echo

# --- the oracle, once, for every load point ----------------------------------------------
PORT=5400
while ss -tln 2>/dev/null | grep -q ":${PORT} "; do PORT=$((PORT + 1)); done
ORACLE_URL="http://127.0.0.1:${PORT}"
ORACLE_LOG="$OUT/oracle.log"

"$ORACLE_PY" benchmark/docking_oracle/oracle_app.py --host 127.0.0.1 --port "$PORT" \
  > "$ORACLE_LOG" 2>&1 &
ORACLE_PID=$!
SAMPLER_PID=""
cleanup() {
  [[ -n "$SAMPLER_PID" ]] && kill "$SAMPLER_PID" 2>/dev/null || true
  kill "$ORACLE_PID" 2>/dev/null || true
}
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

# --- the idle-time instrument -------------------------------------------------------------
# One line a second: how many 3D-generation processes and how many docking processes are
# alive, and the run-queue length. This is the whole "where is time going inside the job"
# question, answered without touching the oracle's code. A convoy shows up as obabel and
# qvina02 counts that alternate instead of overlapping; a saturated CPU shows up as
# load1 >= CPUS; an under-fed oracle shows up as both counts well below the slot count.
SAMPLES="$OUT/processes.csv"
EVENTS="$OUT/events.csv"
echo "t_s,n_obabel,n_qvina,load1" > "$SAMPLES"
echo "t_s,event" > "$EVENTS"
SAMPLER_T0=$(date +%s)
export SAMPLER_T0
# `pgrep -c` prints "0" AND exits 1 when nothing matches, so a `|| echo 0` fallback fires
# as well and injects a second "0" -- with a newline between them, which splits the record
# across two lines. Job 500352's trace lost 348 of 416 rows to exactly that, so count with
# a plain command substitution and default only a genuinely empty result.
count_of() {
  local n
  n=$(pgrep -u "$USER" -c "$1" 2>/dev/null) || true
  printf '%s' "${n:-0}"
}
(
  while true; do
    printf '%s,%s,%s,%s\n' \
      "$(( $(date +%s) - SAMPLER_T0 ))" \
      "$(count_of obabel)" "$(count_of qvina02)" \
      "$(awk '{print $1}' /proc/loadavg)" >> "$SAMPLES"
    sleep 1
  done
) &
SAMPLER_PID=$!

# --- the load points -----------------------------------------------------------------------
RESULTS="$OUT/saturation.csv"
"$ORACLE_PY" benchmark/tests/loadtest_oracle.py --header > "$RESULTS"

# Each point brackets itself in events.csv, so the process trace can be sliced per load
# point afterwards instead of only summarised over the whole job.
point() {  # $1 = label, $2 = clients, $3 = batch size
  echo "--- $1: clients=$2 batch=$3 (in flight: $(( $2 * $3 ))) ---"
  echo "$(( $(date +%s) - SAMPLER_T0 )),start:$1" >> "$EVENTS"
  "$ORACLE_PY" benchmark/tests/loadtest_oracle.py \
      --url "$ORACLE_URL" --target "$TARGET" \
      --clients "$2" --batch-size "$3" --calls "$CALLS" --label "$1" \
    | tee -a "$RESULTS"
  echo "$(( $(date +%s) - SAMPLER_T0 )),end:$1" >> "$EVENTS"
  # Let the stragglers drain so the next point's window is not polluted by this one's tail.
  sleep 3
}

# Arm 1 -- vary CLIENT concurrency at a fixed, realistic batch size. batch 64 is the upper
# value of the sweep's own parameters.batch_size axis, so this arm is the one that maps
# onto a real run.
for C in 1 2 4 8 16; do point "clients-$C" "$C" 64; done

# Arm 2 -- vary BATCH SIZE at fixed client concurrency. Batch size sets the oracle's
# internal thread-pool width (max_workers = min(len(smiles), 200)), so this arm moves the
# unthrottled gen_3d concurrency while holding the number of callers constant. If the
# convoy prediction is right, the two arms do NOT give the same throughput at equal
# molecules-in-flight -- which is exactly the thing a single-point measurement cannot see.
for B in 8 16 32 128; do point "batch-$B" 4 "$B"; done

# Arm 3 -- the sweep's own shape, for a direct comparison with array 500310.
point "sweep-shape" 3 64

# Arm 4 -- the SAME shapes on the molecules REINVENT4 actually generated, not the built-in
# pool of small drug molecules. gen_3d is roughly half an oracle call and its cost scales
# with molecular complexity, so without this arm the ceiling above can only be compared
# with array 500310 by assuming the two molecule sets cost the same -- which is exactly the
# kind of unstated assumption that produced two incompatible s/call numbers already.
#   SMILES_FILE=<a shard's history.csv> sbatch benchmark/slurm/oracle_saturation.slurm
SMILES_FILE="${SMILES_FILE:-}"
if [[ -n "$SMILES_FILE" ]]; then
  if [[ ! -f "$SMILES_FILE" ]]; then
    echo "FAIL: SMILES_FILE not found: $SMILES_FILE" >&2; exit 1
  fi
  echo
  echo "=== arm 4: real generated molecules, from $SMILES_FILE ==="
  real_point() {  # $1 = label, $2 = clients, $3 = batch
    echo "--- $1: clients=$2 batch=$3 ---"
    echo "$(( $(date +%s) - SAMPLER_T0 )),start:$1" >> "$EVENTS"
    "$ORACLE_PY" benchmark/tests/loadtest_oracle.py \
        --url "$ORACLE_URL" --target "$TARGET" --smiles-file "$SMILES_FILE" \
        --clients "$2" --batch-size "$3" --calls "$CALLS" --label "$1" \
      | tee -a "$RESULTS"
    echo "$(( $(date +%s) - SAMPLER_T0 )),end:$1" >> "$EVENTS"
    sleep 3
  }
  # The saturating point, and the array's own shape, on the same molecules. The ratio
  # between these two IS the pooling gain, with the molecule set held constant.
  real_point "real-saturating" 8 64
  real_point "real-sweep-shape" 3 64
fi

kill "$SAMPLER_PID" 2>/dev/null || true
SAMPLER_PID=""

echo
echo "=== saturation curve ==="
column -s, -t < "$RESULTS"

echo
echo "=== malformed sample rows (must be 0; see count_of) ==="
awk -F, 'NR>1 && NF!=4 {n++} END {print (n+0) " of " (NR-1) " rows malformed"}' "$SAMPLES"

echo
echo "=== stage concurrency per load point ==="
echo "in-flight molecules vs what was actually running, sliced by the event marks."
awk -F, -v cpus="$CPUS" '
  FNR==NR { if (FNR>1) { split($2,e,":"); if (e[1]=="start") s[e[2]]=$1; else t[e[2]]=$1 } next }
  FNR>1 && NF==4 { n=split("",x); for (lbl in s) if ($1>=s[lbl] && $1<=t[lbl]) {
      cnt[lbl]++; so[lbl]+=$2; sq[lbl]+=$3; sl[lbl]+=$4;
      if ($2>po[lbl]) po[lbl]=$2; if ($3>pq[lbl]) pq[lbl]=$3; if ($4>pl[lbl]) pl[lbl]=$4;
      if ($2>0 && $3>0) both[lbl]++ } }
  END {
    printf "%-14s %6s %8s %8s %8s %8s %8s %8s\n", "point", "n", "obabel~", "obabelP", "qvina~", "qvinaP", "load~", "overlap";
    for (lbl in cnt) if (cnt[lbl]>0)
      printf "%-14s %6d %8.1f %8d %8.1f %8d %8.1f %7.0f%%\n", lbl, cnt[lbl],
             so[lbl]/cnt[lbl], po[lbl], sq[lbl]/cnt[lbl], pq[lbl], sl[lbl]/cnt[lbl],
             100*both[lbl]/cnt[lbl];
    printf "\n(~ = mean, P = peak, overlap = %% of samples with BOTH stages busy; allocation %s CPUs)\n", cpus;
  }' "$EVENTS" "$SAMPLES" | (read -r h; echo "$h"; sort)

echo
echo "=== how to read it ==="
echo "Throughput flat from some point on  -> that is the ceiling; see which stage is at its peak."
echo "obabel peak >> qvina peak           -> the convoy is real: gen_3d is unthrottled and docking is not."
echo "load1 >= $CPUS at the knee          -> CPU-bound. More CPUs would help; more workers would not."
echo "load1 << $CPUS at the knee          -> NOT CPU-bound. Something inside the oracle is serialising."
echo
echo "full curve:   $RESULTS"
echo "process trace: $SAMPLES"
echo "sacct -j ${SLURM_JOB_ID:-} --format=JobID,State,Elapsed,AllocCPUS,TotalCPU,MaxRSS"
