# The lead test tasks at the hit/spec frozen row

**Machine:** `yerevann-cluster` (see `reports/MACHINES.md`). Partition `research`.

**Status:** done — 2026-12-11.

## Goal

Hit and spec are both frozen at `sigma=128, batch_size=32`, and both test splits were run
there. Lead is not: its row is `sigma=512, batch_size=8, bucket_size=1000`, and job
`436089` produced 8.811 at that configuration.

`13-` predicted, in writing and before the fact, that `sigma=128, batch_size=32` "would be
expected to give the identical leaderboard number". That prediction was never tested. The
user asked for it to be, so this runs the nine held-out lead tasks at the hit/spec row.

**`bucket_size` is already matched.** Lead's budget is 1000 and its grid levels are
{25, 1000}, so `bucket_size=1000` *is* the full-budget setting and `436089` already used
it. The only differences are σ and `batch_size`.

## What was set up, and what it protects

| Piece | Why |
|---|---|
| `reinvent4/configs/lead_reinvent_sigma128_batch32.json` (new) | A copy of the frozen lead config with σ 512→128 and `batch_size` 8→32. A real file, so `p2_assert_frozen_config` still checks what actually runs instead of being bypassed by a runner flag. |
| `TASK_LABEL` made overridable in `phase2_lead_reinvent.slurm` | The output root is `phase2/$TASK_LABEL-$JOBID`. An ablation must not land where a leaderboard tree lands — the same reason `spec-validation-428511` is deliberately not named `spec-428511` (`08-`). |
| The new config added to `test_configs_validate.py` | Structural drift fails in the suite, not on a GPU. |

The ablation tree is `phase2/lead_reinvent_s128b32-442598`. This matters beyond
tidiness: `lead_similarity_by_task.slurm`'s `WITH_TEST=1` globs
`phase2/lead_reinvent-*`, which does **not** match `lead_reinvent_s128b32-*` because the
character after `lead_reinvent` is `_` and not `-`. The ablation therefore cannot leak
into `17-`'s page by accident.

`PHASE2_LEAD_CONFIG_FROZEN=1` was still required to launch. The flag means "a leaderboard
number is being minted from a null validation result"; here it is mechanically required
but semantically wrong, because **this run is an ablation and its number is not a
leaderboard row.** Recorded so nobody reads the flag's presence as a claim.

## Results

**Job `442598`**, `phase2_lead_reinvent.slurm --array=0-4` at
`sigma=128, batch_size=32, bucket_size=1000`, 9 held-out (target, start molecule) pairs ×
3 seeds = **27 runs × 1000 calls**. All five shards PASS: 27 histories, every one exactly
1000 rows with its `config.json`, 0 short. Scored by **job `442620`**.

| target | mol | runs | fallback | score | H-pass/run | inception |
|---|---|---|---|---|---|---|
| `5ht1b` | 2 | 3 | 3 | 9.800 | 0.00 | omitted |
| `braf` | 0 | 3 | 3 | 9.300 | 0.00 | as-is |
| `braf` | 1 | 3 | 3 | 9.400 | 0.00 | as-is |
| `braf` | 2 | 3 | 3 | 9.800 | 0.00 | as-is |
| `fa7` | 2 | 3 | 3 | 8.500 | 0.00 | as-is |
| `jak2` | 0 | 3 | 3 | 7.700 | 0.00 | as-is |
| `jak2` | 1 | 3 | 3 | 8.000 | 0.00 | as-is |
| `jak2` | 2 | 3 | 3 | 8.600 | 0.00 | as-is |
| `parp1` | 2 | 3 | 3 | 8.200 | 0.00 | stereo-stripped |

**Lead score = 8.811**, sd across tasks 0.787, **27/27 fallback**, 0 H-passers in any run.

**Identical to job `436089` in every digit**, per task and in the mean. `13-`'s advance
prediction is now measured rather than predicted. The leaderboard row is unaffected, and
`BEST_HPARAMS.md` needs no change.

This identity is not a coincidence and is worth stating precisely: when no molecule
clears the constraint set, every run reports its seed's own docking score, so the score
is a property of the nine held-out **seed molecules** and not of the generator. Any
configuration that passes nothing returns 8.811. The run confirms that σ and `batch_size`
are among the configurations that pass nothing.

Cost: 27,000 oracle calls, five shards, 435–1207 s each, 0.1450 s/call aggregate on
32 CPUs.

## The part that is not a tautology

Two configurations tying at a saturated metric says nothing about either. But the lead row
was not chosen on that metric — it was chosen on **mean Tanimoto drift toward the seed**,
by the validation ANOVA of job `436625`, because the headline metric could not
discriminate. **That selection had never been checked out-of-sample.** Both trees now
exist at the same nine tasks, so it can be.

**Job `442621`**, `lead_similarity_ab.slurm`, comparing the two Phase 2 trees task by task
(26,976 molecules each; δ = B − A, so negative means the frozen row is ahead):

| task | `512/8` (frozen) | `128/32` | δ |
|---|---|---|---|
| `5ht1b:2` | 0.0934 ± 0.0319 | 0.0886 ± 0.0310 | −0.0047 |
| `braf:0` | 0.1290 ± 0.0426 | 0.1215 ± 0.0397 | −0.0074 |
| `braf:1` | 0.1273 ± 0.0447 | 0.1240 ± 0.0432 | −0.0033 |
| `braf:2` | 0.1218 ± 0.0501 | 0.1127 ± 0.0443 | −0.0091 |
| `fa7:2` | 0.1173 ± 0.0360 | 0.1148 ± 0.0351 | −0.0025 |
| `jak2:0` | 0.1027 ± 0.0309 | 0.0965 ± 0.0290 | −0.0062 |
| `jak2:1` | 0.1394 ± 0.0352 | 0.1306 ± 0.0334 | −0.0089 |
| `jak2:2` | 0.1226 ± 0.0319 | 0.1174 ± 0.0318 | −0.0052 |
| `parp1:2` | 0.1120 ± 0.0359 | 0.1064 ± 0.0290 | −0.0057 |
| **MEAN** | **0.1184** | **0.1125** | **−0.0059** |

**The frozen row is ahead on all nine held-out tasks.** Nine of nine in the predicted
direction is p = 0.004 on a two-sided sign test, and the effect was chosen on the
validation split, so this is a genuine out-of-sample confirmation.

**The magnitude was predicted too.** The validation marginals (`13-`) were
`batch_size` 8: 0.1154 vs 32: 0.1116, and `sigma` 512: 0.1134 vs 128: 0.1119. If the two
main effects simply add, moving from `128/32` to `512/8` should buy
0.0038 + 0.0015 = **0.0053**. Measured on the held-out tasks: **0.0059**. (Additivity is
an assumption; those marginals are each averaged over the other axis.)

The best molecule follows the same pattern. The frozen row produced 2 molecules at or
above the 0.60 floor, including the 0.7273 on `parp1:2` that is the best in this entire
body of work. **At `128/32` there are none**, and its best anywhere is 0.4268.

## What this establishes, and what it does not

- **Established.** The lead leaderboard number is 8.811 at the hit/spec row as well, by
  measurement. The secondary diagnostic used to pick the lead row generalises to the
  held-out tasks, in direction on 9/9 tasks and in magnitude to within 0.0006.
- **Not established.** That the diagnostic matters. The agent needs to climb from ~0.118
  to 0.60, about **0.49**. The whole measured advantage of the chosen row is **0.0059**,
  roughly **1.2 %** of the gap — real, replicated out-of-sample, and about two orders of
  magnitude short of changing any outcome. `13-` said this about the validation effect;
  it is now also true of the test effect.
- **Not established.** Anything about Mol2Mol, which has still never had a lead validation
  grid.
- **Three seeds per task**, as everywhere in the lead family. The per-task sds above are
  over 3000 molecules but only 3 runs.

## Open items

- [ ] The two configurations differ by 0.0059 of similarity and by **zero** on the
      leaderboard. If the lead row is ever re-justified, this is the measurement to cite —
      and the honest framing is that the selection was correct and irrelevant at the same
      time.
- [ ] `PHASE2_LEAD_CONFIG_FROZEN=1` now gates both leaderboard runs and ablations, so its
      meaning has been diluted. A separate `PHASE2_LEAD_ABLATION=1` that skips the
      leaderboard warning and *requires* a non-default `TASK_LABEL` would restore it.
