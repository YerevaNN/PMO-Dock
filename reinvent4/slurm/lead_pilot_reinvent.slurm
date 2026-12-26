#!/bin/bash
# PILOT: the de-novo Reinvent RNN on the six lead validation tasks.
#
#   sbatch reinvent4/slurm/lead_pilot_reinvent.slurm
#
# THE QUESTION. Every other method on the leaderboard contributes ONE algorithm to all
# three task families; REINVENT4 currently would not, because hit and spec use the
# Reinvent RNN and lead uses the Mol2Mol transformer. The protocol in arXiv:2610.19011
# S3.2 constrains the selection rule, not the generator -- REINVENT4 is not one of the
# paper's four methods, so there is no external precedent either way. What decides it is
# whether the RNN can clear the lead constraint AT ALL: QED >= 0.6, SA <= 4, docking at
# or past the floor, AND Tanimoto >= 0.6 to a specific lead molecule it was never shown.
#
# THIS IS NOT A SWEEP and produces no leaderboard number. One configuration, one seed,
# six tasks, budget 1000 = 6 runs / 6000 oracle calls. The decision it feeds is whether
# a 12-point Reinvent-RNN lead grid is worth running at all.
#
# READ THE RESULT AS A FLOOR, NOT A VERDICT. Mol2Mol is handed the lead as model input;
# the RNN gets it only through inception's replay memory and must rediscover the
# neighbourhood from the reward. A near-zero result here is the expected outcome of an
# untuned de-novo generator on a similarity-constrained task, and would mean the grid is
# not worth running -- not that the task is impossible.
#
# Compare against jobs 500401 / 500416 and the exp-0 arm of 426165/426560, which are the
# SAME six tasks at the same budget with Mol2Mol.
#SBATCH --job-name=rv4_lead_pilot_rnn
#SBATCH --partition=research
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Matches the lead sweep's shard shape so the per-call numbers are comparable with it.
#SBATCH --cpus-per-task=32
# 6 concurrent runs x 1.78 GiB measured (job 500416) x 1.3 = 14 GiB. 24G matches the
# lead sweep. Set explicitly: DefMemPerCPU is 8192 MB here, so an implicit value tracks
# --cpus-per-task instead of what the job needs.
#SBATCH --mem=24G
# VRAM: the hit RNN peaked at 1361 MiB (job 500292). 6 x 1361 x 1.15 = 9.4 GB of 40 --
# well clear, and below Mol2Mol's 1809 MiB per run.
#SBATCH --gres=gpu:1
# 6000 calls. The hit RNN measured 0.1826 s/call at 9 workers on these same 32 CPUs
# (array 500367) => 18 min; the pessimistic lead figure, 0.344 s/call aggregate at 6
# workers (job 500416, Mol2Mol), => 34 min. 3 h is ~5x the pessimistic estimate and keeps
# the job backfillable. A de-novo generator does not duplicate the way Mol2Mol does, so
# the 2.08 s/call saturation figure from 500416 should not apply here -- if this job
# nevertheless hits the wall, that duplication is itself the finding.
#SBATCH --time=3:00:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/rv4_lead_pilot_rnn/%j.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/rv4_lead_pilot_rnn/%j.err

set -euo pipefail

CONFIG="${CONFIG:-reinvent4/configs/lead_reinvent.json}"
BUDGET="${BUDGET:-1000}"
SEEDS="${SEEDS:-0}"
TARGETS="${TARGETS:-parp1 fa7 5ht1b}"
START_MOLS="${START_MOLS:-0 1}"

export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
export OUT_DIR="${OUT_DIR:-$SCRATCH_ROOT/results/pilots/lead-rnn-${SLURM_JOB_ID:-local}}"
export REINVENT_PRIOR_BASE="${REINVENT_PRIOR_BASE:-$SCRATCH_ROOT/large-assets/reinvent4/src/priors}"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"
export NUM_CPU_DOCK="${NUM_CPU_DOCK:-2}"

N_SEEDS=$(wc -w <<< "$SEEDS")
N_TASKS=$(( $(wc -w <<< "$TARGETS") * $(wc -w <<< "$START_MOLS") ))
N_RUNS=$(( N_TASKS * N_SEEDS ))
MAX_WORKERS="${MAX_WORKERS:-$N_RUNS}"

echo "host:    $(hostname)  job: ${SLURM_JOB_ID:-none}"
echo "task:    lead PILOT, generator=reinvent (de-novo RNN), delta 0.6, budget $BUDGET"
echo "tasks:   targets [$TARGETS] x start mols [$START_MOLS] x seeds [$SEEDS] = $N_RUNS runs"
echo "config:  $CONFIG"
echo "out:     $OUT_DIR"

cd "$PROJECT_ROOT"

# --- split guard -----------------------------------------------------------------------
# A pilot tunes nothing, but it must still not touch a held-out pair: its numbers end up
# in a report and reports get cited.
source "$PROJECT_ROOT/reinvent4/slurm/_lead_split_guard.sh"

# --- this job's own oracle ---------------------------------------------------------------
PORT=$(( 5400 ))
while ss -tln 2>/dev/null | grep -q ":${PORT} "; do
  PORT=$((PORT + 100))
done
ORACLE_URL="http://127.0.0.1:${PORT}"
ORACLE_LOG_DIR="$SCRATCH_ROOT/results/slurm_logs/rv4_lead_pilot_rnn"
mkdir -p "$ORACLE_LOG_DIR"
ORACLE_LOG="$ORACLE_LOG_DIR/${SLURM_JOB_ID:-local}.oracle.log"

"$ORACLE_PY" benchmark/docking_oracle/oracle_app.py --host 127.0.0.1 --port "$PORT" \
  > "$ORACLE_LOG" 2>&1 &
ORACLE_PID=$!
trap 'kill "$ORACLE_PID" 2>/dev/null || true' EXIT

echo "oracle pid $ORACLE_PID on $ORACLE_URL, log $ORACLE_LOG"
for _ in $(seq 1 120); do
  if curl -fsS "$ORACLE_URL/health" > /dev/null 2>&1; then break; fi
  if ! kill -0 "$ORACLE_PID" 2>/dev/null; then
    echo "FAIL: oracle died during startup; see $ORACLE_LOG"; tail -40 "$ORACLE_LOG"; exit 1
  fi
  sleep 2
done
curl -fsS "$ORACLE_URL/health" > /dev/null || {
  echo "FAIL: oracle not healthy"; tail -40 "$ORACLE_LOG"; exit 1
}
echo "oracle healthy"
echo

export DOCKING_VINA_URL="$ORACLE_URL"

START=$(date +%s)
set +e
"$REINVENT_PY" reinvent4/reinvent_lead_runner.py \
  --config_file "$CONFIG" \
  --generator reinvent \
  --oracle_name $TARGETS \
  --start_mol_idx $START_MOLS \
  --seeds $SEEDS \
  --sim_thresholds 0.6 \
  --max_oracle_calls "$BUDGET" \
  --reward_type geam \
  --oracle_url "$ORACLE_URL" \
  --max_workers "$MAX_WORKERS" \
  "$@"
RC=$?
set -e
ELAPSED=$(( $(date +%s) - START ))

# Count the calls that were actually made, not the ones that were planned. On the first
# run (job 427588) three of six runs were refused by REINVENT4 before sampling anything,
# and dividing the wall-clock by the nominal 6000 calls reported 0.0713 s/call when the
# true figure over the three surviving runs was 0.143. A per-call cost that silently
# assumes every run started is the kind of number that ends up in a sizing decision.
N_CALLS=$(find "$OUT_DIR" -name history.csv -exec sh -c 'expr $(wc -l < "$1") - 1' _ {} \; \
  2>/dev/null | awk '{s+=$1} END{print s+0}')
N_STARTED=$(find "$OUT_DIR" -name history.csv 2>/dev/null | wc -l)
echo
echo "lead RNN pilot exit=$RC"
echo "  wall=${ELAPSED}s;  $N_STARTED of $N_RUNS runs produced a history.csv"
echo "  oracle calls actually made: $N_CALLS (of $(( N_RUNS * BUDGET )) planned)"
echo "  per oracle call ($MAX_WORKERS workers, ${SLURM_CPUS_PER_TASK:-?} CPUs): $(awk -v e="$ELAPSED" -v n="$N_CALLS" 'BEGIN{if(n>0) printf "%.4f", e/n; else printf "n/a"}') s"
echo "  compare 0.1826 s/call (hit RNN, array 500367) and 0.3347 s/call (lead Mol2Mol, job 500401)."
echo
echo "Score it with:  sbatch reinvent4/slurm/analyze_lead_screen.slurm   # see 06- in the report"
exit $RC
