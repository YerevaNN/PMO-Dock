#!/bin/bash
# PHASE 2 (test / leaderboard) -- lead, Mol2Mol: the NINE HELD-OUT (target, start
# molecule) pairs x seeds 0-2 x 1000 calls = 27 runs, at delta = 0.6.
#   sbatch --array=0-4 reinvent4/slurm/phase2_lead_m2m.slurm
# One array task per target. The shards are deliberately uneven, because the split is:
#   parp1, fa7, 5ht1b -> start molecule 2 only      (3 runs each)
#   braf, jak2        -> start molecules 0, 1, 2    (9 runs each)
#
# CORRECTED 2026-12-05. This script used to run 5 targets x 3 molecules x 2 thresholds =
# 90 runs. That was wrong twice over. Seed molecules 0 and 1 of parp1/fa7/5ht1b are
# VALIDATION tasks -- the ones the configuration is tuned on -- so reporting them as test
# numbers is a leak, and the lead split is by (target, start molecule), not by target.
# And delta = 0.4 is a transfer study (paper appendix F.3, which reports that
# configurations tuned at 0.4 do not reliably transfer to 0.6); it appears in no
# leaderboard column, so running it doubled the cost for nothing. The split now comes
# from benchmark/splits.py and is enforced below rather than written out by hand.
#
# UNBLOCKED 2026-12-19: the configuration is frozen. The 48-combination grid completed
# (jobs 453185 + 461750 + 461916, 864 runs) and was scored by job 463949; BEST_HPARAMS.md
# now carries the Mol2Mol lead row and footnote. The pick is
#   sigma=512  batch_size=32  distance_threshold=99999  temperature=1.0  bucket_size=1000
# held in reinvent4/configs/lead_m2m_frozen.json, which is this script's default CONFIG.
# PHASE2_LEAD_CONFIG_FROZEN=1 is still required, and p2_assert_frozen_config below now
# pins real values instead of "-", so a config edit that drifts from BEST_HPARAMS.md
# fails the job rather than minting a leaderboard number at settings nobody chose.
# Seventeen of the 48 arms tie with this one at 1 SE -- see BEST_HPARAMS.md note ¶.
#SBATCH --job-name=reinvent4_p2_lead_m2m
#SBATCH --partition=research
#SBATCH --nodes=1
#SBATCH --ntasks=1
# 120 / 5 tasks; same cap arithmetic as phase2_hit.slurm -- concurrency is
# min(128 / cpus-per-task, 8 cards), so below 16 CPUs per task the GPU count pins the
# width and the freed cores buy nothing.
# 32, not 24. Report 27- measured that throughput on this cluster is set by CPUs per
# worker, not workers per GPU, and that ~3.6 is the knee: 9 workers x 3.6 = 32. At 24 the
# ratio is 2.7 and the grid's own 9-worker shards, which used 32, are the timing this
# script's walltime is taken from.
#SBATCH --cpus-per-task=32
# 9 concurrent runs x ~1.5G per run (the slope measured across jobs 500290/500310/500294)
# x 1.3 = 17.6G plus the oracle's 18 docking slots. Mol2Mol had the LOWEST host RSS of the
# three pilots (1.59 GiB, job 500292) -- its extra footprint is on the GPU, not here.
#SBATCH --mem=32G
# MAX_WORKERS is 9 here for a different reason than the comment this replaced gave. That
# comment was A100-40GB arithmetic ("18 x 1809 MiB x 1.15 = 37.5 GB of 40 -- over the
# packing gate"); this cluster's cards are 80 GB H100s and jobs 461819/461820 ran 18
# Mol2Mol workers on one with no OOM. The real cap here is the SHARD: the widest array
# task is braf or jak2 at 3 start molecules x 3 seeds = 9 runs, so 9 workers already run
# everything concurrently and a tenth would idle. See 27-.
#SBATCH --gres=gpu:1
# MEASURED, replacing the old extrapolation from job 500292. The frozen configuration is
# sigma=512 / batch_size=32, and the grid's twelve shards at that setting (461750_24-_35,
# 9 workers on 32 CPUs) ran 18 runs in 1 h 37 m - 2 h 58 m, i.e. two waves of 9. A Phase 2
# shard is ONE wave of at most 9 runs, so ~1 h 30 m is the expectation and 3 h holds a
# 2x margin. The margin is wanted: braf and jak2 have never been run as lead targets, so
# their docking cost is unmeasured. If a shard times out, read its wall and resubmit with
# --time rather than cutting the budget.
#SBATCH --time=3:00:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/reinvent4_p2_lead_m2m/%A_%a.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/reinvent4_p2_lead_m2m/%A_%a.err

set -euo pipefail

if [[ "${PHASE2_LEAD_CONFIG_FROZEN:-0}" != "1" ]]; then
  echo "REFUSING TO RUN: BEST_HPARAMS.md's REINVENT4 lead row is 'pending' -- the lead" >&2
  echo "validation sweep has not chosen a configuration, so this would produce a" >&2
  echo "leaderboard number for settings nobody picked." >&2
  echo "Once the sweep has run and BEST_HPARAMS.md records the pick, update the" >&2
  echo "p2_assert_frozen_config line below and submit with:" >&2
  echo "  PHASE2_LEAD_CONFIG_FROZEN=1 sbatch --array=0-4 $0" >&2
  exit 2
fi

TARGETS=(parp1 fa7 5ht1b braf jak2)
SHARD="${SLURM_ARRAY_TASK_ID:?submit with --array=0-4}"
TARGET="${TARGETS[$SHARD]:?array index $SHARD is outside 0-4}"

# The held-out start molecules for THIS target, read from benchmark/splits.py rather than
# written out here, so the script cannot drift from the split the tests pin.
# PROJECT_ROOT defaults to the directory sbatch was run from, which is the repo root --
# machine-neutral, unlike the old $HOME/projects/PMO-Dock default. Everything else
# (scratch, interpreters, conda) comes from the machine profile; see _machine.sh.
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"
START_MOLS="${START_MOLS:-$(cd "$PROJECT_ROOT" && PYTHONPATH="$PROJECT_ROOT" \
  "$REINVENT_PY" -c \
  "from benchmark.splits import LEAD_TEST_TASKS
print(' '.join(str(m) for t, m in sorted(LEAD_TEST_TASKS) if t == '$TARGET'))")}"
[[ -n "$START_MOLS" ]] || { echo "no held-out start molecules for $TARGET" >&2; exit 2; }

# delta = 0.6 only; see the header. Overridable for an ablation, never for a leaderboard row.
SIM_THRESHOLDS="${SIM_THRESHOLDS:-0.6}"
SEEDS="${SEEDS:-0 1 2}"
BUDGET="${BUDGET:-1000}"
CONFIG="${CONFIG:-reinvent4/configs/lead_m2m_frozen.json}"
N_RUNS=$(( $(wc -w <<< "$START_MOLS") * $(wc -w <<< "$SIM_THRESHOLDS") * $(wc -w <<< "$SEEDS") ))
# 9, not N_RUNS: the VRAM gate above, not the oracle, sets this one.
MAX_WORKERS="${MAX_WORKERS:-9}"

TASK_LABEL=lead_m2m
SHARD_NAME="$TARGET"
source "$PROJECT_ROOT/reinvent4/slurm/_phase2_common.sh"

p2_setup_env

# Phase 2 is the mirror image of the sweep guard: there, only validation tasks were
# allowed; here, only HELD-OUT tasks are.
p2_assert_test_task lead --target "$TARGET" --seed-mols "$START_MOLS"
# The frozen lead Mol2Mol row from BEST_HPARAMS.md note ¶, pinned 2026-12-19. The helper
# checks sigma, batch_size and bucket_size; distance_threshold=99999 and temperature=1.0
# are the other two frozen axes and are asserted just below, since the shared helper does
# not know about them.
p2_assert_frozen_config "$CONFIG" "${LEAD_SIGMA:-512}" "${LEAD_BATCH:-32}" "${LEAD_BUCKET:-1000}"
CFG_ABS="$CONFIG"; [[ "$CFG_ABS" = /* ]] || CFG_ABS="$PROJECT_ROOT/$CFG_ABS"
"$REINVENT_PY" - "$CFG_ABS" "${LEAD_DIST:-99999}" "${LEAD_TEMP:-1.0}" <<'PY'
import json, sys
path, want_dist, want_temp = sys.argv[1:4]
params = json.load(open(path))["parameters"]
bad = [f"  {k}: config has {params.get(k)!r}, BEST_HPARAMS.md says {w}"
       for k, w in (("distance_threshold", want_dist), ("temperature", want_temp))
       if str(params.get(k)) != str(w)]
if bad:
    sys.exit("FAIL: %s drifts from the frozen Mol2Mol lead row.\n%s" % (path, "\n".join(bad)))
print("config also matches on distance_threshold=%s, temperature=%s" % (want_dist, want_temp))
PY
p2_start_oracle 5400
echo "runner:  $TARGET  mols [$START_MOLS]  sim [$SIM_THRESHOLDS]  seeds [$SEEDS]"
echo "         budget $BUDGET  runs $N_RUNS  max_workers $MAX_WORKERS (shard-gated)"
echo

START=$(date +%s)
set +e
"$REINVENT_PY" reinvent4/reinvent_lead_runner.py \
  --config_file "$CONFIG" \
  --generator mol2mol \
  --oracle_name "$TARGET" \
  --start_mol_idx $START_MOLS \
  --sim_thresholds $SIM_THRESHOLDS \
  --seeds $SEEDS \
  --max_oracle_calls "$BUDGET" \
  --reward_type geam \
  --oracle_url "$DOCKING_VINA_URL" \
  --max_workers "$MAX_WORKERS" \
  "$@"
RC=$?
set -e

p2_verify "$N_RUNS" "$BUDGET" "$(( $(date +%s) - START ))" "$RC"
