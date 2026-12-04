#!/bin/bash
# What is the right MAX_CONCURRENT_DOCKING on this machine, for the molecules this
# benchmark actually generates?
#   SMILES_FILE=<a shard's history.csv> sbatch benchmark/slurm/oracle_slots.slurm
#
# WHY. Job 500357 measured the oracle at its saturating load on real generated molecules
# and the process trace showed qvina02 pinned at exactly 96 -- the semaphore cap -- for
# the whole window, while load1 sat at 134-147 on a 128-CPU allocation. So the oracle is
# docking-slot-limited AND the node is over-committed at the same time: 96 docking
# processes at ~1 core each, plus bursts of up to 153 unthrottled `obabel --gen3D`
# children, against 128 cores.
#
# 96 is not a tuned number. It is docking.py's default of 1.5 x cores / NUM_CPU_DOCK, and
# its docstring says that 1.5x was measured "on a 96-CPU oracle service" -- a different
# machine, a different molecule set, and crucially a service that was not also running
# gen_3d inside the same allocation. Over-committing by 15% is the kind of thing that
# costs throughput rather than buying it, so this measures the curve instead of assuming
# either value.
#
# One oracle restart per slot value, because MAX_CONCURRENT_DOCKING is read once in
# DockingOracle.__init__ and cached in a class attribute.
#
# REAL MOLECULES ARE THE POINT. Job 500357 found generated molecules cost 2.2-2.5x what
# the built-in pool of small drug molecules costs (15.76 vs 35.21 calls/s at the same
# load), so a slot count tuned on the built-in pool would be tuned for the wrong workload.
# SMILES_FILE is therefore required, not optional.
#SBATCH --job-name=oracle_slots
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
# 120, not 128. The full cap means this job can only start when nothing else of this
# account is running -- job 500357 sat at QOSMaxCpuPerUserLimit behind an 8-CPU probe from
# another session for exactly that reason. 120 leaves room for a small job to coexist and
# costs 6% of the cores. The slot values below are scaled to this number, not to 128.
#SBATCH --cpus-per-task=120
#SBATCH --mem=64G
# 6 slot values x ~45 s per load point at the slowest setting, plus ~20 s of oracle
# startup each. ~10 min expected.
#SBATCH --time=01:00:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/oracle_slots/%j.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/oracle_slots/%j.err

set -euo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-$HOME/projects/PMO-Dock}"
export SCRATCH_ROOT="${SCRATCH_ROOT:-${WEKA_ROOT:-/nfs/dgx/raid/chem/$USER}}"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
ORACLE_PY="${ORACLE_PY:-$HOME/miniforge3/envs/genmol/bin/python}"
export PATH="$(dirname "$ORACLE_PY"):$PATH"

CPUS="${SLURM_CPUS_PER_TASK:-120}"
TARGET="${TARGET:-parp1}"
CALLS="${CALLS:-640}"
CLIENTS="${CLIENTS:-8}"
BATCH="${BATCH:-64}"
export NUM_CPU_DOCK="${NUM_CPU_DOCK:-2}"

SMILES_FILE="${SMILES_FILE:-}"
if [[ -z "$SMILES_FILE" ]]; then
  echo "FAIL: set SMILES_FILE to a finished run's history.csv -- see the header" >&2
  exit 2
fi
if [[ ! -f "$SMILES_FILE" ]]; then
  echo "FAIL: no such file: $SMILES_FILE" >&2
  exit 2
fi

OUT="$SCRATCH_ROOT/results/probes/oracle_slots/${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
cd "$PROJECT_ROOT"

echo "host:  $(hostname)  job: ${SLURM_JOB_ID:-none}"
echo "cpus:  $CPUS   num_cpu_dock=$NUM_CPU_DOCK   load: ${CLIENTS}x${BATCH}"
echo "pool:  $SMILES_FILE"
echo "out:   $OUT"
echo

RESULTS="$OUT/slots.csv"
"$ORACLE_PY" benchmark/tests/loadtest_oracle.py --header > "$RESULTS"

# Expressed against the allocation so the intent survives a different --cpus-per-task:
#   0.5x cores  -- deliberately under-committed
#   0.75x
#   1.0x cores  -- one docking process per core, the obvious guess
#   1.25x
#   1.5x cores  -- docking.py's current default (= 90 here, 96 at 128 CPUs)
#   2.0x        -- past the default, to show the curve turning over rather than just ending
SLOT_VALUES=""
for M in 50 75 100 125 150 200; do
  SLOT_VALUES="$SLOT_VALUES $(( CPUS * M / 100 / NUM_CPU_DOCK ))"
done
echo "slot values to test:$SLOT_VALUES"
echo

for SLOTS in $SLOT_VALUES; do
  echo "=== MAX_CONCURRENT_DOCKING=$SLOTS ($(awk -v s="$SLOTS" -v c="$CPUS" -v n="$NUM_CPU_DOCK" 'BEGIN{printf "%.2fx cores", s*n/c}')) ==="
  PORT=5500
  while ss -tln 2>/dev/null | grep -q ":${PORT} "; do PORT=$((PORT + 1)); done
  URL="http://127.0.0.1:${PORT}"
  MAX_CONCURRENT_DOCKING="$SLOTS" "$ORACLE_PY" benchmark/docking_oracle/oracle_app.py \
      --host 127.0.0.1 --port "$PORT" > "$OUT/oracle-$SLOTS.log" 2>&1 &
  PID=$!
  ok=0
  for _ in $(seq 1 120); do
    if curl -fsS "$URL/health" > /dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 "$PID" 2>/dev/null; then break; fi
    sleep 2
  done
  if [[ "$ok" != 1 ]]; then
    echo "  FAIL: oracle did not come up at $SLOTS slots"; tail -20 "$OUT/oracle-$SLOTS.log"
    kill "$PID" 2>/dev/null || true
    continue
  fi

  # Peak concurrency during the point, to confirm the semaphore is the thing that moved.
  ( for _ in $(seq 1 600); do
      q=$(pgrep -u "$USER" -c qvina02 2>/dev/null) || true
      echo "${q:-0} $(awk '{print $1}' /proc/loadavg)"
      sleep 1
    done > "$OUT/trace-$SLOTS.txt" ) &
  TPID=$!

  "$ORACLE_PY" benchmark/tests/loadtest_oracle.py \
      --url "$URL" --target "$TARGET" --smiles-file "$SMILES_FILE" \
      --clients "$CLIENTS" --batch-size "$BATCH" --calls "$CALLS" --label "slots-$SLOTS" \
    | tee -a "$RESULTS"

  kill "$TPID" 2>/dev/null || true
  kill "$PID" 2>/dev/null || true
  wait "$PID" 2>/dev/null || true
  awk -v s="$SLOTS" '{if ($1>pq) pq=$1; if ($2>pl) pl=$2; n++; sq+=$1}
      END {if (n) printf "    qvina peak %d (cap %s), mean %.1f | load peak %.1f\n", pq, s, sq/n, pl}' \
      "$OUT/trace-$SLOTS.txt"
  sleep 3
done

echo
echo "=== throughput against docking slots, on real generated molecules ==="
column -s, -t < "$RESULTS"
echo
echo "best:"
awk -F, 'NR>1 {if ($7+0 > b) {b=$7+0; l=$1}} END {print "  " l " at " b " calls/s"}' "$RESULTS"
echo
echo "A peak inside the range means the current 1.5x default is not the optimum here."
echo "Throughput still rising at 2.0x means the node tolerates more over-commit than"
echo "load1 suggested. Flat throughout means the slot count was never the binding"
echo "constraint and the ceiling is elsewhere -- gen_3d, or the Flask layer."
echo
echo "full curve: $RESULTS"
