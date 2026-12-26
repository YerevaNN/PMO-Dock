#!/bin/bash
# Phase 1 sweep as a SLURM job array: COMBOS_PER_TASK grid combinations per array task.
#   sbatch --array=0-3 --time=3:00:00 reinvent4/slurm/sweep_array.slurm hit
#   sbatch --array=0-3 reinvent4/slurm/sweep_array.slurm spec
# 12 combinations / 3 per task = 4 tasks. One task per combination is still available:
#   COMBOS_PER_TASK=1 sbatch --array=0-11 ... reinvent4/slurm/sweep_array.slurm hit
#
# THE SPEC SHAPE. This is what arrays 429068/429069 ran and what to run again:
#   COMBOS_PER_TASK=1 SEEDS="0 1 2" PORT_BASE=5100 ORACLE_NAME_OVERRIDE=6nzp_7uyt \
#     sbatch --array=0-11%7 --cpus-per-task=64 --mem=24G --time=7:00:00 \
#     --job-name=rv4_spec_sweep reinvent4/slurm/sweep_array.slurm spec
# 3 workers (1 combination x 3 seeds) on 64 CPUs. Twelve array tasks cover the twelve
# combinations. The second antitarget is the same line with PORT_BASE=5300
# ORACLE_NAME_OVERRIDE=6nzp_5ut5. Measured: 1.982 s/call, 98.5% CPU efficiency, 7.90 G
# peak RSS, ~5.0 h per task (job 429068_6) -- so --mem=24G is ~3x the peak and
# --time=7:00:00 is ~40% headroom. Do not trim --mem: the peak is the ORACLE holding its
# receptors, one per task whatever the worker count, so it does not scale with workers.
#
# A 6-WORKER / 128-CPU SHAPE WAS TRIED AND REJECTED, 2026-12-09/10. The argument for it
# was that the researcher QOS caps us at 14 CARDS rather than cores, so work per card
# held is what to maximise and more cores per card is the only lever. That argument is
# sound and the measurement backs it: jobs 432171/432172/432173 ran
# benchmark/slurm/oracle_saturation.slurm on 7uyt at 32/64/96 CPUs for peak throughputs
# of 0.921 / 1.359 / 1.865 calls/s. Cores DO convert into throughput.
#
# But sublinearly. Doubling 32 -> 64 on the SAME node bought x1.48, an exponent of 0.56,
# and 64 -> 96 bought x1.37; 64 -> 128 should therefore be expected to give about x1.5,
# not x2. Costed out, the doubled shape buys ONE wave instead of two under the 14-card
# cap -- ~6.7 h wall against ~9.9 h -- for ~10,300 core-hours against ~7,600. That is
# +36% of a SHARED partition's cores to save a third of the wall clock, and 12 tasks x
# 128 CPUs would hold 1536 of the research partition's 1792 cores while they ran. Judged
# not worth it (user's call, 2026-12-10): wall clock here is not the scarce thing.
#
# Keep the rejection, not just the conclusion: the knee, the exponent and the price are
# what make it re-decidable if the queue ever empties. Full write-up in
# reports/2026-12-08-yerevann-port/11-oracle-scaling-probe.md.
#
# Two findings from that probe that DO apply to the shape above. More workers alone buy
# nothing -- 6 clients vs 3 differed by +4.7% at 64 CPUs, +0.4% at 96, -1.9% at 32,
# because the oracle is already saturated at three. And slot starvation is real: batch-8
# (32 molecules in flight) was the slowest point at every core count, which is the same
# effect as the batch_size=32 arms running 8% slower than batch_size=64 in 429068/429069.
#
# WHY 3 COMBINATIONS AND 32 CPUs PER TASK, not 1 and 16 (the shape array 500310 ran).
#
# Two caps bind this array at once, and the first version only respected one of them:
#   * QOS `normal` caps cpu=128 per user  -> 128 / cpus-per-task concurrent tasks
#   * the node has 8 A100s                -> 8 concurrent tasks, since each holds --gres=gpu:1
# At 16 CPUs those are 8 and 8, which looks balanced and is why it went unnoticed. It also
# means *shrinking* cpus-per-task buys nothing: at 8 CPUs the limits are 16 and 8, so the
# GPU count still pins concurrency at 8 and the array would run on half the cores. The
# only way past 8 concurrent combinations is to stop giving each combination its own card.
#
# That is affordable because the card is doing almost nothing. Job 500294's GPU trace:
# 109 of 118 samples at 0% utilisation, peak 11%, 4.5 GB of 40 GB. Three combinations
# (9 runs) share one A100 at ~1.3 GB each.
#
# And the cores were half idle. sacct on array 500310: TotalCPU / (Elapsed x AllocCPUS) =
# 54.5%, within half a point across all eight tasks. `ps` inside a running task showed
# why: eight qvina02 processes launched `--cpu 2`, each using ~1 core, because a hit
# target docks at exhaustiveness 1 -- one Monte-Carlo run, nothing for a second thread.
# On top of that this script exported MAX_CONCURRENT_DOCKING = CPUS / NUM_CPU_DOCK, which
# is 1.0x cores and silently replaced the oracle's own 1.5x default
# (docking.py:_default_max_concurrent, whose docstring records 1.5x beating 1.0x by 23%).
# That export is gone; the oracle sizes its own semaphore now.
#
# Net: 4 tasks x 32 CPUs = the same 128 cores, but ~24 docking slots each instead of 8,
# all 12 combinations in ONE wave instead of two, and 4 cards held instead of 8.
#
# Changing NUM_CPU_DOCK was considered and rejected as pointless rather than unsafe: job
# 500325 found `--cpu 1` and `--cpu 2` differ by no more than two runs of the SAME setting
# differ (control mean |delta| 0.175 vs treatment 0.200 kcal/mol on parp1). The oracle
# does not reproduce at a fixed seed at all -- see
# reports/2026-12-04-arubani-port/04-resource-utilisation.md. That is its own problem and
# is NOT fixed here.
#
# An array still schedules better than one big reservation: 4 medium tasks backfill into
# what the node has free and queue the rest. Nothing here overrides that -- no
# --partition override, and never this machine's priority partition (`premium` on
# yerevann-cluster, `priority_a100` on arubani), which needs the user's say-so first.
#
# IMPORTANT -- why each task gets its own OUT_DIR: benchmark/experiment_utils.py's
# _next_exp_dir() picks exp-N by testing which directories do not exist yet and only
# creates it later, in the runner. Two tasks starting together would both choose exp-0 and
# then write different configurations into the same seed directories. Per-task OUT_DIR
# removes the shared counter entirely. Every run writes its own fully expanded config.json
# beside its history.csv (reinvent_hit_runner.py:148), so a run is self-describing and
# nothing depends on the exp-N number meaning anything.
#SBATCH --job-name=reinvent4_sweep
#SBATCH --partition=research
#SBATCH --nodes=1
#SBATCH --ntasks=1
# THE HIT DEFAULT. 32 CPUs gives the oracle 1.5x32 / NUM_CPU_DOCK = 24 docking slots, and
# on hit a dock uses ~1 core (see header), so demand is ~24 cores of 32 plus the runner.
# Spec overrides it on the sbatch line; see the usage block at the top and the spec note
# under --time.
#
# CORRECTED 2026-12-09: this comment used to derive 32 from "128 (QOS cpu cap) / 4 tasks".
# There is no CPU cap on yerevann-cluster. `sacctmgr show qos` gives the researcher QOS
# gres/gpu=14 and nothing else, so what bounds concurrency is CARDS HELD, not cores -- the
# 128 was arubani's `normal` QOS, carried over in the port. That makes cpus-per-task a free
# parameter to be sized from measured throughput rather than divided out of a cap, which is
# what the spec shape now does.
#SBATCH --cpus-per-task=32
# 9 runner workers x 1.75 GiB (jobs 500290-500292, budget-independent) x 1.3 = 20.5 GiB,
# plus the oracle and its Open Babel children. Explicit because DefMemPerCPU here is
# 4000 MB -- an implicit --mem would silently track --cpus-per-task.
#SBATCH --mem=40G
# One card for all 9 runs in this task: 9 x ~1.3 GB = ~12 GB of 40, and job 500294's trace
# puts utilisation at 0-11%. This is the line that lets 12 combinations run in one wave.
#SBATCH --gres=gpu:1
# Per task: 3 combinations x 3 seeds x 3000 calls = 27,000 oracle calls.
#   hit:  array 500310 measured 0.43 s/call at 8 docking slots. At ~24 slots, if throughput
#         tracks slots, ~0.15 s/call => 4000 s. Sized at 3x that against the chance it does
#         not: sbatch --array=0-3 --time=3:00:00 ...
#   spec: MEASURED 2026-12-09 on arrays 429068/429069, at 3 workers / 64 CPUs / 24G.
#         Task 429068_6: 9000 calls in 17,841 s = 1.982 s/call, 98.5% CPU efficiency
#         (TotalCPU / (Elapsed x AllocCPUS)), 7.90 G peak RSS. That reproduces the
#         dedicated Phase 2 spec job 428511_0 (9000 calls / 17,939 s) to within 0.5%, so
#         three workers sharing one oracle cost nothing against three separate jobs. The
#         earlier guess of ~2.2 s/call at this shape was close; it is superseded here.
#
#         WHY --mem DOES NOT SCALE WITH COMBOS_PER_TASK. The 7.90 G peak is the oracle
#         server holding its receptors, and there is exactly one oracle per task whatever
#         the worker count; the RNN workers are the small part. A 1-worker Phase 2 spec
#         task peaked in the same range (7.3-10.2 G, jobs 428511/428512). So --mem is set
#         by the receptors, not by COMBOS_PER_TASK, and 24G -- already ~3x the measured
#         peak -- is correct at any worker count.
#         Memory is nowhere near binding on this machine either way: the nodes carry
#         ~2.0 TB and allocation sat at 139-884 G while this array ran.
#
#         THE SHAPE TO SUBMIT, and the 6-worker/128-CPU alternative that was measured
#         and rejected, are both in the usage block at the top of this file. For
#         walltime, which is what this directive is: a 3-worker spec task on 64 CPUs
#         lands in ~5.0 h, so spec submissions override to --time=7:00:00. The 17 h
#         default below stays sized for the hit shape it was written for.
#SBATCH --time=17:00:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/reinvent4_sweep/%A_%a.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/reinvent4_sweep/%A_%a.err

set -euo pipefail

TASK="${1:-hit}"
case "$TASK" in
  hit)  CONFIG="reinvent4/configs/hit.json";  GRID="hit/hparams.yaml";  ORACLE_NAME="parp1";     DEFAULT_SEEDS="0 1 2 3 4 5 6 7 8 9" ;;
  spec) CONFIG="reinvent4/configs/spec.json"; GRID="spec/hparams.yaml"; ORACLE_NAME="6nzp_7uyt"; DEFAULT_SEEDS="0 1 2" ;;
  *) echo "Usage: sbatch --array=0-11 $0 {hit|spec}"; exit 2 ;;
esac
shift || true

# The sweep target is overridable because PMO-Dock selects a configuration by its MEAN
# over the validation tasks in a category, not from one task (arXiv:2610.19011 section
# 3.2; the split is in benchmark/splits.py). Hard-coding parp1 is how the first hit
# sweep came to cover one of the three hit validation targets.
#
# Only VALIDATION tasks may be swept. Tuning on a held-out task would invalidate the
# leaderboard row, so the override is checked against the split rather than trusted.
ORACLE_NAME="${ORACLE_NAME_OVERRIDE:-$ORACLE_NAME}"

SHARD="${SLURM_ARRAY_TASK_ID:?this script must be submitted with --array}"
COMBOS_PER_TASK="${COMBOS_PER_TASK:-3}"
# PER TASK, not a flat 3. CORRECTED 2026-12-06: this line read `${SEEDS:-0 1 2}` for every
# task, so the hit sweep ran three seeds where arXiv:2610.19011 section 2.1 fixes ten ("We
# run each algorithm with ten random seeds and report the average metric"). That sentence
# closes the task definition, beside B=3000; it is not an evaluation-only rule, and the
# paper never licenses a smaller count for tuning. Sections 2.2/2.3 fix three for lead and
# specificity, which is why spec keeps three. Pinned by
# benchmark/tests/test_paper_conformance.py::test_sweep_scripts_default_to_the_paper_seed_count.
#
# The already-run hit grid (jobs 500294/500310/500367/500382) covers seeds 0-2 on all three
# validation targets, so completing it is a seeds-3-9 pass:
#   COMBOS_PER_TASK=1 SEEDS="3 4 5 6 7 8 9" ORACLE_NAME_OVERRIDE=fa7 \
#     sbatch --array=0-11%4 --time=3:00:00 reinvent4/slurm/sweep_array.slurm hit
SEEDS="${SEEDS:-$DEFAULT_SEEDS}"
N_SEEDS=$(wc -w <<< "$SEEDS")
RANGE_START=$(( SHARD * COMBOS_PER_TASK ))
RANGE_END=$(( RANGE_START + COMBOS_PER_TASK ))
# One worker per run in this task, so the whole task runs concurrently against its own
# oracle rather than in COMBOS_PER_TASK sequential passes.
MAX_WORKERS="${MAX_WORKERS:-$(( COMBOS_PER_TASK * N_SEEDS ))}"

# PROJECT_ROOT defaults to the directory sbatch was run from, which is the repo root --
# machine-neutral, unlike the old $HOME/projects/PMO-Dock default. Everything else
# (scratch, interpreters, conda) comes from the machine profile; see _machine.sh.
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
# One subtree per array task: see the _next_exp_dir note above.
SWEEP_ROOT="$SCRATCH_ROOT/results/sweeps/${TASK}-${SLURM_ARRAY_JOB_ID:-local}"
export OUT_DIR="$SWEEP_ROOT/shard-${RANGE_START}-$(( RANGE_END - 1 ))"
export REINVENT_PRIOR_BASE="${REINVENT_PRIOR_BASE:-$SCRATCH_ROOT/large-assets/reinvent4/src/priors}"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:${PYTHONPATH:-}"


export NUM_CPU_DOCK="${NUM_CPU_DOCK:-2}"
# MAX_CONCURRENT_DOCKING is deliberately NOT exported. This script used to set it to
# CPUS / NUM_CPU_DOCK, which is 1.0x cores and overrode the oracle's own 1.5x default
# (docking.py:_default_max_concurrent) -- a measured value replaced by a guess. Left
# unset, the oracle sizes the semaphore from sched_getaffinity, so it tracks whatever
# --cpus-per-task this array was submitted with. Override only to test a different ratio.

echo "host:    $(hostname)  job: ${SLURM_ARRAY_JOB_ID:-none}_${SHARD}"
echo "task:    $TASK   grid combinations [$RANGE_START,$RANGE_END)   oracle $ORACLE_NAME"
echo "out:     $OUT_DIR"
echo "runner:  seeds [$SEEDS]  max_workers=$MAX_WORKERS"
echo "docking: num_cpu=$NUM_CPU_DOCK max_concurrent=<oracle default, 1.5x cores>"

# --- this task's own oracle, on a port nobody else on the node is using -----------------
# Several array tasks share the node, so the port scan matters more here than it does in
# the single-allocation scripts.
# PORT_BASE is overridable because two arrays run concurrently when a grid is swept over
# more than one oracle: both number their shards from 0, so both would compute the same
# base port. The scan below mostly recovers from that, but two tasks landing on one node
# can each see the port free before either binds, and the loser dies after queueing.
# Give each array its own base instead: PORT_BASE=5100 for the first, 5300 for the second.
PORT=$(( ${PORT_BASE:-5100} + SHARD ))
while ss -tln 2>/dev/null | grep -q ":${PORT} "; do
  PORT=$((PORT + 100))
done
ORACLE_URL="http://127.0.0.1:${PORT}"
ORACLE_LOG_DIR="$SCRATCH_ROOT/results/slurm_logs/reinvent4_sweep"
mkdir -p "$ORACLE_LOG_DIR"
ORACLE_LOG="$ORACLE_LOG_DIR/${SLURM_ARRAY_JOB_ID:-local}_${SHARD}.oracle.log"

cd "$PROJECT_ROOT"

# Only VALIDATION tasks may be swept: tuning on a held-out task would invalidate the
# leaderboard row, so an overridden target is checked against benchmark/splits.py rather
# than trusted. Runs before the oracle starts, so a bad target costs seconds, not hours.
# CORRECTED 2026-12-09: the condition on the line below used to read
#     -n "${ORACLE_NAME_OVERRIDE:-}" && "$TASK" == "hit"
# which carried two independent defects. It checked nothing for the spec category, so a
# sweep pointed at a held-out antitarget would have run in silence and invalidated the
# spec leaderboard row; and it only fired when an override was set, so the built-in
# defaults were never checked either. It now runs always, for both categories.
#
# The check is POSITIVE membership in the validation tuple, mirroring
# p2_assert_validation_task in _phase2_common.sh and for the reason recorded there: a
# negated check returns False for a name it has never heard of, so a typo sails through.
"$REINVENT_PY" - "$TASK" "$ORACLE_NAME" <<'PYCHECK' || exit 2
import sys
from benchmark.splits import (
    HIT_TEST_TARGETS, HIT_VALIDATION_TARGETS,
    SPEC_TEST_ANTITARGETS, SPEC_VALIDATION_ANTITARGETS,
)

category, name = sys.argv[1], sys.argv[2]

if category == "hit":
    key, test, valid, what = name, HIT_TEST_TARGETS, HIT_VALIDATION_TARGETS, "target"
elif category == "spec":
    # spec oracles are named "<target>_<antitarget>", e.g. 6nzp_7uyt; the split is
    # defined on the ANTITARGET. The separator is REQUIRED: `name.split("_", 1)[-1]`
    # returns the whole string when there is no underscore, so a bare "7uyt" would be
    # read as its own antitarget and quietly approved. Caught by
    # test_sweep_split_guard.py::test_names_the_splits_do_not_know_are_refused.
    if "_" not in name:
        sys.exit(f"REFUSING: {name!r} is not a spec oracle name; expected "
                 f"'<target>_<antitarget>', e.g. '6nzp_7uyt'")
    key = name.split("_", 1)[1]
    test, valid, what = SPEC_TEST_ANTITARGETS, SPEC_VALIDATION_ANTITARGETS, "antitarget"
else:
    sys.exit(f"REFUSING: unknown category {category!r}")

if key in test:
    sys.exit(f"REFUSING: {key!r} is a HELD-OUT TEST {what}. Sweeping it would invalidate "
             f"the leaderboard row. Validation {what}s: {list(valid)}")
if key not in valid:
    sys.exit(f"REFUSING: {key!r} is not a {category} validation {what} "
             f"({list(valid)}). Nothing is swept on a name splits.py does not know.")
print(f"split check: {name} -> {key} is a {category} validation {what} -- OK")
PYCHECK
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
"$REINVENT_PY" reinvent4/reinvent_hit_runner.py \
  --config_file "$CONFIG" \
  --hparam_config "$GRID" \
  --search_range "$RANGE_START" "$RANGE_END" \
  --oracle_name "$ORACLE_NAME" \
  --seeds $SEEDS \
  --max_oracle_calls 3000 \
  --reward_type geam \
  --oracle_url "$ORACLE_URL" \
  --max_workers "$MAX_WORKERS" \
  "$@"
RC=$?
set -e
ELAPSED=$(( $(date +%s) - START ))

N_RUNS=$(( COMBOS_PER_TASK * N_SEEDS ))
N_CALLS=$(( N_RUNS * 3000 ))
echo
echo "shard $SHARD (combinations [$RANGE_START,$RANGE_END)) exit=$RC"
echo "  wall=${ELAPSED}s for $N_RUNS runs x 3000 calls"
echo "  per oracle call ($MAX_WORKERS workers, ${SLURM_CPUS_PER_TASK:-?} CPUs): $(awk -v e="$ELAPSED" -v n="$N_CALLS" 'BEGIN{printf "%.4f", e/n}') s"
echo "  compare 0.43 s/call measured on array 500310 at 16 CPUs / 8 slots / 3 workers."
if [[ -n "${SLURM_ARRAY_JOB_ID:-}" ]]; then
  echo "  CPU utilisation -- the number array 500310 was missing. Expect >> 54.5%:"
  echo "    sacct -j ${SLURM_ARRAY_JOB_ID}_${SHARD} --format=JobID,State,Elapsed,AllocCPUS,TotalCPU,MaxRSS"
  echo "    utilisation = TotalCPU / (Elapsed x AllocCPUS)"
fi
exit "$RC"
