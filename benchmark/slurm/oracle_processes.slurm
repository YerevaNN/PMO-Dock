#!/bin/bash
# Is the single oracle process itself the ceiling?
#   SMILES_FILE=<a shard's history.csv> sbatch benchmark/slurm/oracle_processes.slurm
#
# WHY. Three measurements now disagree with the obvious story:
#   * job 500359 swept the docking semaphore from 30 to 120 slots on real generated
#     molecules and throughput went 8.2 -> 15.4 calls/s, plateauing from ~75 slots on.
#     So the slot count is NOT the binding constraint near the default, and the
#     "over-committed node" theory is dead: the best point had load1 at 148 on 120 cores.
#   * one 128-CPU oracle tops out at ~15.8 calls/s on real molecules (job 500357).
#   * the 8x16-CPU array did 8 x 2.42 = 19.4 calls/s on the SAME 128 cores (array 500310).
#
# Eight small oracles beat one big one on identical hardware and identical molecules. The
# cores cannot explain it and the semaphore cannot explain it. What differs is the number
# of *Python processes*: oracle_app.py runs Flask with threaded=True, so every request is
# a Python thread in ONE interpreter, sharing one GIL for all the subprocess management,
# file I/O and JSON work around each dock. Eight allocations meant eight GILs.
#
# THE CONTROL. Vary only the number of oracle processes inside ONE allocation, holding
# everything else fixed:
#   * total cores            -- one job, 120 CPUs, whatever N is
#   * total docking slots    -- 90 overall, split 90/N per oracle
#   * total molecules in flight -- 512 overall, split (8/N) clients x 64 per oracle
# If aggregate throughput rises with N at constant cores and constant slots, the
# interpreter is the ceiling and the answer is "more oracle processes", not "more cores",
# "more jobs" or "more slots". If it is flat, the GIL theory is wrong and the array's
# advantage is something else still unaccounted for.
#SBATCH --job-name=oracle_processes
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
# 120, not the full 128 cap, so a small job from another session can still start -- job
# 500357 sat at QOSMaxCpuPerUserLimit behind an 8-CPU probe for exactly that reason.
#SBATCH --cpus-per-task=120
# N oracle processes, each loading every target's grids, plus up to 90 qvina02 and bursts
# of obabel. Job 500357 peaked at 2.6 GiB with one oracle; 8 of them plus children is the
# worst case here.
#SBATCH --mem=96G
# 4 values of N x ~45 s per point + ~25 s oracle startup each (x N, in parallel). ~10 min.
#SBATCH --time=01:00:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/oracle_processes/%j.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/oracle_processes/%j.err

set -euo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-$HOME/projects/PMO-Dock}"
export SCRATCH_ROOT="${SCRATCH_ROOT:-${WEKA_ROOT:-/nfs/dgx/raid/chem/$USER}}"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
ORACLE_PY="${ORACLE_PY:-$HOME/miniforge3/envs/genmol/bin/python}"
export PATH="$(dirname "$ORACLE_PY"):$PATH"

CPUS="${SLURM_CPUS_PER_TASK:-120}"
TARGET="${TARGET:-parp1}"
export NUM_CPU_DOCK="${NUM_CPU_DOCK:-2}"

TOTAL_SLOTS="${TOTAL_SLOTS:-90}"     # the oracle's own 1.5x default at 120 CPUs
TOTAL_CLIENTS="${TOTAL_CLIENTS:-8}"  # x BATCH = 512 molecules in flight, the saturating load
BATCH="${BATCH:-64}"
CALLS_PER_ORACLE="${CALLS_PER_ORACLE:-320}"

SMILES_FILE="${SMILES_FILE:-}"
if [[ -z "$SMILES_FILE" || ! -f "$SMILES_FILE" ]]; then
  echo "FAIL: set SMILES_FILE to a finished run's history.csv -- see the header" >&2
  exit 2
fi

OUT="$SCRATCH_ROOT/results/probes/oracle_processes/${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
cd "$PROJECT_ROOT"

echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}  cpus: $CPUS"
echo "held constant: $TOTAL_SLOTS docking slots, $(( TOTAL_CLIENTS * BATCH )) molecules in flight"
echo "pool: $SMILES_FILE"
echo "out:  $OUT"
echo

SUMMARY="$OUT/processes.csv"
echo "n_oracles,slots_each,clients_each,calls_total,elapsed_s,calls_per_s,qvina_peak,load_peak" > "$SUMMARY"

for N in 1 2 4 8; do
  SLOTS_EACH=$(( TOTAL_SLOTS / N ))
  CLIENTS_EACH=$(( TOTAL_CLIENTS / N ))
  (( CLIENTS_EACH < 1 )) && CLIENTS_EACH=1
  echo "=== N=$N oracle process(es): $SLOTS_EACH slots each, $CLIENTS_EACH client(s) each ==="

  PIDS=(); PORTS=(); BASE=5600
  for i in $(seq 0 $(( N - 1 ))); do
    PORT=$(( BASE + i * 10 ))
    while ss -tln 2>/dev/null | grep -q ":${PORT} "; do PORT=$((PORT + 1)); done
    MAX_CONCURRENT_DOCKING="$SLOTS_EACH" "$ORACLE_PY" benchmark/docking_oracle/oracle_app.py \
        --host 127.0.0.1 --port "$PORT" > "$OUT/oracle-N$N-$i.log" 2>&1 &
    PIDS+=("$!"); PORTS+=("$PORT")
  done

  ok=1
  for p in "${PORTS[@]}"; do
    up=0
    for _ in $(seq 1 150); do
      curl -fsS "http://127.0.0.1:$p/health" > /dev/null 2>&1 && { up=1; break; }
      sleep 2
    done
    (( up )) || { echo "  FAIL: oracle on port $p never became healthy"; ok=0; }
  done
  if (( ! ok )); then
    for q in "${PIDS[@]}"; do kill "$q" 2>/dev/null || true; done
    continue
  fi

  ( for _ in $(seq 1 600); do
      c=$(pgrep -u "$USER" -c qvina02 2>/dev/null) || true
      echo "${c:-0} $(awk '{print $1}' /proc/loadavg)"
      sleep 1
    done > "$OUT/trace-N$N.txt" ) &
  TPID=$!

  # All N clients at once: the aggregate over the whole group is the number that matters,
  # so wall time is measured around the group, not summed per client.
  START=$(date +%s)
  CPIDS=()
  for i in $(seq 0 $(( N - 1 ))); do
    "$ORACLE_PY" benchmark/tests/loadtest_oracle.py \
        --url "http://127.0.0.1:${PORTS[$i]}" --target "$TARGET" --smiles-file "$SMILES_FILE" \
        --clients "$CLIENTS_EACH" --batch-size "$BATCH" --calls "$CALLS_PER_ORACLE" \
        --label "N$N-oracle$i" > "$OUT/client-N$N-$i.csv" 2>"$OUT/client-N$N-$i.log" &
    CPIDS+=("$!")
  done
  for q in "${CPIDS[@]}"; do wait "$q" || true; done
  ELAPSED=$(( $(date +%s) - START ))

  kill "$TPID" 2>/dev/null || true
  for q in "${PIDS[@]}"; do kill "$q" 2>/dev/null || true; done
  wait 2>/dev/null || true

  TOTAL_CALLS=$(( CALLS_PER_ORACLE * N ))
  read -r QPEAK LPEAK <<< "$(awk '{if ($1>pq) pq=$1; if ($2>pl) pl=$2} END {print pq+0, pl+0}' "$OUT/trace-N$N.txt")"
  RATE=$(awk -v c="$TOTAL_CALLS" -v e="$ELAPSED" 'BEGIN{printf "%.3f", (e>0)? c/e : 0}')
  echo "$N,$SLOTS_EACH,$CLIENTS_EACH,$TOTAL_CALLS,$ELAPSED,$RATE,$QPEAK,$LPEAK" >> "$SUMMARY"
  echo "  aggregate: $RATE calls/s over ${ELAPSED}s | qvina peak $QPEAK (cap $TOTAL_SLOTS) | load peak $LPEAK"
  echo
  sleep 5
done

echo "=== aggregate throughput against number of oracle PROCESSES ==="
echo "cores, docking slots and molecules in flight are identical across these rows."
column -s, -t < "$SUMMARY"
echo
awk -F, 'NR>1 {r[NR]=$6; n[NR]=$1} END {
  lo=r[2]; hi=lo; best=n[2];
  for (i=2;i<=NR;i++) if (r[i]+0>hi) {hi=r[i]+0; best=n[i]}
  printf "N=1: %.2f calls/s   best N=%s: %.2f calls/s   ratio %.2fx\n", lo, best, hi, (lo>0)? hi/lo : 0;
  print "";
  print "Rising with N  -> the interpreter is the ceiling. Run several oracle processes per";
  print "                  job; the array was winning for this reason and nothing else.";
  print "Flat with N    -> the GIL theory is wrong and the array advantage is unexplained.";
}' "$SUMMARY"
echo
echo "compare: 15.4 calls/s single oracle (job 500359), 19.4 calls/s for the 8x16 array (500310)"
echo "full data: $SUMMARY"
