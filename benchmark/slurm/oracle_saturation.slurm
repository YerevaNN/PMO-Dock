#!/bin/bash
# Find the docking oracle's throughput ceiling on one big allocation, and what is
# saturated at it.
#   sbatch benchmark/slurm/oracle_saturation.slurm            # hit receptor, 128 CPUs
#   CPUS=64 sbatch --cpus-per-task=64 benchmark/slurm/oracle_saturation.slurm
#
# THE SPEC SCALING PAIR (2026-12-09). Does docking throughput scale 64 -> 128 cores?
#   TARGET=7uyt CALLS=160 sbatch --cpus-per-task=64  --time=04:00:00 \
#     benchmark/slurm/oracle_saturation.slurm
#   TARGET=7uyt CALLS=160 sbatch --cpus-per-task=128 --time=04:00:00 \
#     benchmark/slurm/oracle_saturation.slurm
# 7uyt, not the composite task name `6nzp_7uyt`: the oracle's endpoint is
# /predict/<receptor> and the composite is a *task* name the runner splits into two calls,
# 6nzp (1 dock) and 7uyt (ANTITARGET_DOCK_REPEATS=3 docks). 7uyt is therefore ~3/4 of a
# spec call's docking work and the right single receptor to scale-test. CALLS=160 rather
# than 640 because each call is ~3 docks at exhaustiveness 8.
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
#SBATCH --partition=research_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
# PORTED 2026-12-09 to yerevann-cluster. On arubani this line was "the whole QOS cap
# (cpu=128 per user)" and the argument for it was that measuring on less would need an
# extrapolation. NEITHER HALF SURVIVES THE PORT: there is no per-user CPU cap here
# (machines/slurm.env records PMO_QOS_CPU_CAP=0; `sacctmgr show qos` gives the researcher
# QOS gres/gpu=14 and nothing else), and extrapolation is now the *point* -- the question
# this probe is being run to answer is whether throughput scales from 64 to 128 cores, so
# it is run TWICE, once at each, and --cpus-per-task is overridden on the sbatch line.
#SBATCH --cpus-per-task=128
# ~128 concurrent obabel/qvina02 at ~25 MiB each is ~3.2 GiB; Flask and the loaded grids
# add little. 64G is generous. Explicit because DefMemPerCPU is 8192 MB here, so an
# implicit --mem would silently ask for 1 TB at 128 CPUs.
#SBATCH --mem=64G
# 1.5 h was sized for a HIT receptor at 0.43 s/call. A spec receptor is a different
# animal: 7uyt docks at exhaustiveness 8 and `predict()` runs ANTITARGET_DOCK_REPEATS=3
# stochastic docks per molecule, so one call is ~3 docks at 8x the hit effort. Array
# 429068 implies ~31 CPU-seconds per dock, which at 640 calls x 11 points would be hours
# on 64 cores. Spec submissions therefore pass CALLS=160 and override --time; see the
# usage block. The default below stays sized for the hit curve it was written for.
#SBATCH --time=01:30:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/oracle_saturation/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/oracle_saturation/%j.err

set -euo pipefail

# PORTED 2026-12-09: these three used to carry arubani's paths as their own defaults
# ($HOME/projects/PMO-Dock, /nfs/dgx/raid/chem/$USER, $HOME/miniforge3/envs/genmol), which
# on this machine resolve to a checkout that does not exist and a conda install this
# account does not have. _machine.sh sets PROJECT_ROOT-relative SCRATCH_ROOT, ORACLE_PY
# and REINVENT_PY from machines/<cluster>.env, exactly as every reinvent4 launcher does.
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
# PYTHONPATH and PATH are NOT re-set here. _machine.sh exports both (PYTHONPATH with the
# plugins directory, PATH with the oracle env's bin on the front, which is how `obabel`
# and `qvina02` resolve). The lines that used to stand here overwrote the first and
# duplicated the second.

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
# FIXED 2026-12-09, job 432161. The oracle builds its per-dock scratch at
# $OUT_DIR/tmp/<t>/tmp<i> (docking.py:239) and OUT_DIR DEFAULTS TO /tmp. On this machine
# /tmp/tmp is not writable by this account, so every one of the eleven receptors failed to
# initialize -- "Oracle service ready: 0 targets initialized" -- and the probe then drove a
# healthy-but-empty oracle, collecting 160 HTTP 400s per load point as if they were timing
# data. The health check passed because /health reports the process, not the receptors.
# Every sweep launcher exports OUT_DIR for the runner and so set this by accident; this
# probe has no runner, which is why it was the script that found the defect.
export OUT_DIR="$OUT"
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
# /health returns 200 from a process that initialized ZERO receptors (job 432161), so
# "healthy" is not enough: check the target this run will actually post to is loaded.
if ! curl -fsS "$ORACLE_URL/targets" | grep -q "\"$TARGET\""; then
  echo "FAIL: target '$TARGET' is not loaded. /targets says:"
  curl -fsS "$ORACLE_URL/targets" || true
  echo; echo "oracle log:"; grep -E "Error initializing|ready" "$ORACLE_LOG" | head -20
  exit 1
fi
echo "oracle healthy, target $TARGET loaded"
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

# Arm 3 -- the sweep's own shapes, for direct comparison with a real array.
# `sweep-shape` is what arrays 429068/429069 ran: COMBOS_PER_TASK=1 x 3 seeds = 3 workers,
# each posting a batch of 64. `proposed-shape` is the 6-worker shape recorded in
# sweep_array.slurm's usage block on 2026-12-09. Running BOTH at 64 and again at 128 CPUs
# is the whole experiment: if proposed-shape at 128 beats sweep-shape at 64 by ~2x, the
# cores are being converted into throughput and the resize is right; if it does not, the
# extra cores buy only a worse place in the queue.
point "sweep-shape" 3 64
point "proposed-shape" 6 64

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
