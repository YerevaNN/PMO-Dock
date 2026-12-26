#!/bin/bash
# PHASE 2 (test / leaderboard) -- lead, Reinvent RNN: the NINE HELD-OUT (target, start
# molecule) pairs x seeds 0-2 x 1000 calls = 27 runs, at delta = 0.6.
#
#   PHASE2_LEAD_CONFIG_FROZEN=1 sbatch --array=0-4 reinvent4/slurm/phase2_lead_reinvent.slurm
#
# One array task per target. The shards are deliberately uneven, because the split is:
#   parp1, fa7, 5ht1b -> start molecule 2 only      (3 runs each)
#   braf, jak2        -> start molecules 0, 1, 2    (9 runs each)
#
# WHY A REINVENT COPY OF phase2_lead_m2m.slurm. The user's directive (2026-12-09) is that
# the lead row be produced by the SAME de-novo RNN that produces the hit and spec rows,
# so that REINVENT4 appears on the leaderboard as one algorithm across all three
# families. The Mol2Mol script is left untouched rather than given a GENERATOR flag: it
# is a leaderboard-gating script with its own frozen-config assertion, and the two rows
# would need different frozen values, different VRAM arithmetic and different walltimes.
# The shared safety code -- the test-split guard and the frozen-config check -- is sourced
# from _phase2_common.sh, so neither copy can drift on the parts that matter.
#
# READ THE § FOOTNOTE IN BEST_HPARAMS.md BEFORE CITING ANYTHING THIS SCRIPT PRODUCES.
# The lead validation grid (job 435534, analysed by 436064) is a measured NULL: 0 of
# 215,856 generated molecules cleared the delta = 0.6 similarity floor, all 216 runs fell
# back to the seed's own docking score, and all twelve combinations tie at exactly
# 6.717 +/- 1.136. The configuration below was chosen on a secondary diagnostic (mean
# similarity drift, monotone in batch_size) because the headline metric could not
# discriminate. This job is therefore expected to be 100 % fallback: it measures that the
# RNN does not clear the lead constraint, which is a real and reportable result, but it
# is NOT a measurement of the generator's lead optimisation.
#
# AMENDED 2026-12-26. The 2026-12-21 metric change broke that exact tie: under the
# current rule (no per-target docking floor) the 24-arm grid spreads 6.717-6.750 and its
# argmax is sigma=512 / batch_size=64 / bucket=1000, which is what this script now
# freezes. The spread is 0.011 from first to second against a per-run sd of 1.169, and
# both arms have earned=0, so the selection is made on oracle noise in the seed
# re-docks. It is followed anyway because it is the protocol's selection and the earlier
# one existed only because the metric was degenerate. See 41- and BEST_HPARAMS.md's §.
#
# The inception-seed rule matters here too. Of the nine held-out leads, 7 tokenize
# as-is, `parp1` molecule 2 needs stereo-stripping (free: Tanimoto 1.0000), and `5ht1b`
# molecule 2 runs WITHOUT inception because only neutralising would make it spellable and
# that costs 0.2069 of Tanimoto. See reinvent4/inception_seed.py; each run records what
# happened in its own inception_seed.json.
#SBATCH --job-name=reinvent4_p2_lead_rnn
#SBATCH --partition=research
#SBATCH --nodes=1
#SBATCH --ntasks=1
# MEASURED on this machine, not inherited. The validation grid (job 435534) ran 18
# concurrent RNN runs on 64 CPUs at 0.0782 s/call aggregate. There is no per-user CPU cap
# on yerevann-cluster -- that is an arubani-era belief the Mol2Mol copy still carries --
# so cpus-per-task is free, and the binding limit is the `researcher` QOS at gres/gpu=14.
# The largest shard here is 9 runs, half the grid's width, so 32 CPUs holds the same
# cores-per-worker ratio the measurement was taken at.
#SBATCH --cpus-per-task=32
# MEASURED. Job 435534 peaked at 26.8 GiB (sacct MaxRSS 28088192K) running 18 concurrent
# RNN runs plus the oracle -- about 1.5 GiB per worker. The largest shard here is 9 runs,
# so 9 x 1.5 x 1.3 + the oracle is comfortably under 32G. DefMemPerCPU is 8192 MB here,
# so leaving --mem implicit would couple it to the CPU count instead.
#SBATCH --mem=32G
# VRAM is NOT the binding constraint for the RNN, unlike the Mol2Mol copy. The Reinvent
# RNN peaked at 1361 MiB (job 500291) against Mol2Mol's 1809 on the same 40 GB A100, so
# 9 concurrent runs is 9 x 1361 MiB x 1.15 = 14.1 GB of 40. The largest shard is 9 runs
# and they all run at once; MAX_WORKERS is set to N_RUNS below rather than gated.
#SBATCH --gres=gpu:1
# MEASURED, not extrapolated. Job 435534's twelve shards each ran 18 runs x 1000 calls in
# 21-28 minutes at 18 workers on 64 CPUs. The largest shard here is 9 runs x 1000 calls at
# 9 workers on 32 CPUs -- the same cores-per-worker and half the work -- so ~15 minutes.
# 1 h is 4x that. It was sized when the frozen row was batch_size=8 (125 gradient steps
# per run against the grid screen's 31); at batch_size=64 the step count falls to ~16, so
# the headroom only grows. Left at 1 h rather than re-measured downward.
#SBATCH --time=1:00:00
#SBATCH --output=/mnt/weka/%u/results/slurm_logs/reinvent4_p2_lead_rnn/%A_%a.out
#SBATCH --error=/mnt/weka/%u/results/slurm_logs/reinvent4_p2_lead_rnn/%A_%a.err

set -euo pipefail

if [[ "${PHASE2_LEAD_CONFIG_FROZEN:-0}" != "1" ]]; then
  echo "REFUSING TO RUN without PHASE2_LEAD_CONFIG_FROZEN=1." >&2
  echo >&2
  echo "BEST_HPARAMS.md's REINVENT4 lead row now HAS values -- sigma=512, batch_size=64 --" >&2
  echo "but read its § footnote first. The validation grid (job 435534) is a measured" >&2
  echo "NULL: 0 of 215,856 molecules cleared the similarity floor and all twelve" >&2
  echo "combinations tie exactly, so that row was picked on a secondary diagnostic and" >&2
  echo "this job is expected to be 100% fallback." >&2
  echo >&2
  echo "The flag is deliberately still required: it is the acknowledgement that a" >&2
  echo "leaderboard number is being minted from a null validation result." >&2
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
CONFIG="${CONFIG:-reinvent4/configs/lead_reinvent.json}"
N_RUNS=$(( $(wc -w <<< "$START_MOLS") * $(wc -w <<< "$SIM_THRESHOLDS") * $(wc -w <<< "$SEEDS") ))
# N_RUNS, not a VRAM gate: see the --gres note. The largest shard is 9 runs and nine
# RNNs fit the card with room to spare, so nothing here needs serialising.
MAX_WORKERS="${MAX_WORKERS:-$N_RUNS}"

# Overridable so an ABLATION does not land in the leaderboard tree. The output root is
# $SCRATCH_ROOT/results/phase2/$TASK_LABEL-$SLURM_ARRAY_JOB_ID, and a run at anything
# other than the frozen row must be impossible to mistake for the row later -- the same
# reason spec-validation-428511 is deliberately not named spec-428511 (see 08-).
TASK_LABEL="${TASK_LABEL:-lead_reinvent}"
SHARD_NAME="$TARGET"
source "$PROJECT_ROOT/reinvent4/slurm/_phase2_common.sh"

p2_setup_env

# Phase 2 is the mirror image of the sweep guard: there, only validation tasks were
# allowed; here, only HELD-OUT tasks are.
p2_assert_test_task lead --target "$TARGET" --seed-mols "$START_MOLS"
# Replace "- - -" with the frozen lead row from BEST_HPARAMS.md when the sweep has picked
# one; "-" means "this field is not pinned" and is here only because the row is pending.
# The frozen lead row from BEST_HPARAMS.md. Pinned, not "-": the row now has values, and
# a Phase 2 run at anything else would be a leaderboard number for a config nobody chose.
p2_assert_frozen_config "$CONFIG" "${LEAD_SIGMA:-512}" "${LEAD_BATCH:-64}" "${LEAD_BUCKET:-1000}"
p2_start_oracle 5600
echo "runner:  $TARGET  mols [$START_MOLS]  sim [$SIM_THRESHOLDS]  seeds [$SEEDS]"
echo "         budget $BUDGET  runs $N_RUNS  max_workers $MAX_WORKERS  generator reinvent"
echo

START=$(date +%s)
set +e
"$REINVENT_PY" reinvent4/reinvent_lead_runner.py \
  --config_file "$CONFIG" \
  --generator reinvent \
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
