# Phase 2: the held-out Mol2Mol lead result

**Machine:** `yerevann-cluster` (see `reports/MACHINES.md`)
**Date:** 2026-12-19
**Jobs:** **463967** (Phase 2, `--array=0-4`, COMPLETED), **464226** (scoring, both rules),
464229 + 464241 + **464244** (seed vs floor), 464238 + 464245 (tests)

This is the first lead Phase 2 number the Mol2Mol generator has ever produced. The
configuration is the one frozen in `30-`; nothing about it was changed after seeing
these results.

## The run

`PHASE2_LEAD_CONFIG_FROZEN=1 sbatch --array=0-4 reinvent4/slurm/phase2_lead_m2m.slurm`,
config `reinvent4/configs/lead_m2m_frozen.json`, budget 1000, 27 runs = 9 held-out
tasks x 3 seeds.

| shard | task | runs | elapsed |
|---|---|---|---|
| `463967_0` | `parp1` [2] | 3 | 00:24:03 |
| `463967_1` | `fa7` [2] | 3 | 00:54:33 |
| `463967_2` | `5ht1b` [2] | 3 | 02:00:16 |
| `463967_3` | `braf` [0 1 2] | 9 | 00:51:02 |
| `463967_4` | `jak2` [0 1 2] | 9 | 01:55:13 |

All five COMPLETED, exit 0, `verification: PASS`. Every shard logged
`held-out test task, OK` and matched all five frozen axes at runtime.

**All 27 histories are 1001 lines -- full budget, zero short runs.** On the validation
grid this arm was short in 3.2 % of runs; on the test split it was short in none. The
walltime margin held: the longest shard used 2h00m of 3h00m, so the decision in `30-`
to keep the 2x margin for the unmeasured `braf`/`jak2` targets was load-bearing --
`5ht1b` and `jak2`, not the new targets, were the slow ones.

## The two numbers (job 464226)

`score_lead_phase2.slurm` was extended this day to print **both** rules. A configuration
chosen under one rule and reported only under another cannot be checked, so both run,
and both now sit behind the same test-split guard.

### 1. The benchmark metric -- **9.500**

H = per-target docking floor AND QED AND SA AND similarity >= 0.60; seed-score fallback.

```
  target  mol | runs short fallback |    score      sd | H-pass/run
   5ht1b    2 |    3     0        0 |   10.767   0.153 |     113.33
    braf    0 |    3     0        3 |    9.300   0.000 |       0.00
    braf    1 |    3     0        2 |    9.800   0.693 |       1.33
    braf    2 |    3     0        1 |   10.333   0.551 |       4.33
     fa7    2 |    3     0        3 |    8.500   0.000 |       0.00
    jak2    0 |    3     0        1 |    8.767   0.929 |       3.00
    jak2    1 |    3     0        0 |    9.833   0.351 |      37.00
    jak2    2 |    3     0        0 |   10.000   0.265 |       5.33
   parp1    2 |    3     0        3 |    8.200   0.000 |       0.00

runs 27   fallback 13/27
LEADERBOARD lead score = mean over the 9 held-out tasks = 9.500
  sd across tasks 0.867   pooled over runs 9.500
```

**13 of 27 runs (48 %) report their seed molecule's score, not a generated one.** That
is in line with the validation grid's 53 % and is a property of the metric, not of this
configuration. Three of the nine held-out tasks -- `parp1` [2], `fa7` [2], `braf` [0] --
are **pure fallback**: 3 of 3 runs, 0.00 H-passers per run. Their rows are the seed
molecules' docking scores and nothing else.

### 2. The selection rule -- **9.770**

H = QED AND SA AND similarity >= 0.60, docking floor dropped. This is the rule the
configuration was chosen under (job 463949) and is **not** the benchmark metric.

```
  target  mol | runs full short |    mean      sd | no-improve | pass/run sim(top1)
   5ht1b    2 |    3    3     0 |  10.767   0.153 |    0/3     |    208.0     0.627
    braf    0 |    3    3     0 |   9.500   0.346 |    2/3     |      2.0     0.608
    braf    1 |    3    3     0 |  10.133   0.416 |    0/3     |    154.7     0.666
    braf    2 |    3    3     0 |  10.333   0.551 |    1/3     |     57.3     0.635
     fa7    2 |    3    3     0 |   8.500   0.000 |    3/3     |     13.3     0.614
    jak2    0 |    3    3     0 |   9.200   0.200 |    0/3     |    571.3     0.671
    jak2    1 |    3    3     0 |   9.833   0.351 |    0/3     |    747.3     0.702
    jak2    2 |    3    3     0 |  10.000   0.265 |    0/3     |     21.0     0.638
   parp1    2 |    3    3     0 |   9.667   0.153 |    0/3     |    578.0     0.626

mean over the 9 tasks = 9.770   sd across tasks 0.663   pooled over runs 9.770
no-improve 6/27   mean sim(top1) 0.646
```

## What the seed-floor check found (job 464229)

The three pure-fallback tasks prompted a check of every held-out seed against its own
target's docking floor.

| target | mol | seed DS | docking floor | seed clears it? |
|---|---|---|---|---|
| `parp1` | 2 | 8.200 | 10.000 | **NO** |
| `fa7` | 2 | 8.500 | 8.500 | yes (exactly at it) |
| `5ht1b` | 2 | 9.800 | 8.784 | yes |
| `braf` | 0 | 9.300 | 10.300 | **NO** |
| `braf` | 1 | 9.400 | 10.300 | **NO** |
| `braf` | 2 | 9.800 | 10.300 | **NO** |
| `jak2` | 0 | 7.700 | 9.100 | **NO** |
| `jak2` | 1 | 8.000 | 9.100 | **NO** |
| `jak2` | 2 | 8.600 | 9.100 | **NO** |

**Seven of the nine held-out lead seeds do not clear their own task's docking floor.**
The fallback therefore reports a number the benchmark's own filter H would reject. On
`parp1` [2] the gap is 1.8 kcal/mol: a run that generates nothing eligible is scored
8.200, while the cheapest eligible molecule would have had to reach 10.000.

This is a property of the benchmark's lead metric and applies to **every** method
evaluated on it, not to Mol2Mol. It is recorded here because it bears directly on how
the 9.500 should be read: a method that improves its seed from 7.700 to 9.000 on
`jak2` [0] scores identically to one that generates nothing at all, since neither
clears 9.100. The metric cannot distinguish them.

### It is worse on validation: 6 of 6 (jobs 464241, 464244)

The same check was then run on the validation split.

| target | mol | seed DS | docking floor | clears it? |
|---|---|---|---|---|
| `parp1` | 0 | 7.300 | 10.000 | **NO** |
| `parp1` | 1 | 7.800 | 10.000 | **NO** |
| `fa7` | 0 | 6.400 | 8.500 | **NO** |
| `fa7` | 1 | 6.700 | 8.500 | **NO** |
| `5ht1b` | 0 | 4.500 | 8.784 | **NO** |
| `5ht1b` | 1 | 7.600 | 8.784 | **NO** |

**Every validation seed fails its own target's floor**, `5ht1b` [0] by 4.3 kcal/mol
(4.500 against 8.784). Across the whole lead benchmark that is **13 of 15 tasks**: only
`fa7` [2] (exactly at its floor) and `5ht1b` [2] have a seed the filter would admit.

Two consequences follow.

1. **The 53 % grid fallback and the 48 % test fallback have the same structural cause**,
   and the two splits are more comparable than the raw numbers suggest -- validation is
   the harder split on this axis (6/6 against 7/9), not the easier one.
2. **On 13 of 15 lead tasks the benchmark's fallback value is unreachable by the
   benchmark's own filter.** The metric defines "report the seed's score when nothing
   qualifies", but the seed does not qualify either. Every method is scored this way, so
   the leaderboard ordering is not invalidated; what is lost is resolution. On
   `5ht1b` [0] a method must gain 4.3 kcal/mol over its seed before its score moves at
   all, and below that threshold every method scores exactly 4.500.

The check now lives in the repo as `benchmark/lead_seed_vs_floor.py` +
`benchmark/slurm/lead_seed_vs_floor.slurm`, because a finding cited in two reports must
not depend on a scratch file. Job **464244** reproduces 464229 and 464241 exactly --
and through a different code path: the repo tool reads `benchmark.tasks.lead_constraints`
directly where the ad-hoc script went via `verify_phase0.constraints_for`. The two agree
on all 15 floors, which was not planned but is worth having.

## Did the choice transfer?

| | validation (463949, 6 tasks) | test (464226, 9 tasks) |
|---|---|---|
| selection-rule mean | 9.511 +- 1.628 | 9.770 +- 0.663 across tasks |
| runs at full budget | 18/18 | **27/27** |
| no-improve | 1/18 (5.6 %) | **6/27 (22 %)** |
| mean `sim(top1)` | -- | 0.646 |

**The two means are not comparable and must not be presented as a validation-to-test
delta.** They are computed over different targets on different docking scales; `braf`
and `jak2` appear only in the test set. That 9.770 > 9.511 says nothing about
generalisation.

What *is* comparable is behaviour. Budget feasibility transferred completely -- the
reason `sigma=512` was frozen, and the only axis choice that rested on measured
evidence beyond `temperature=1.0`. The no-improve rate is four times worse on the test
split (22 % against 5.6 %), driven by `fa7` [2] at 3/3 and `braf` [0] at 2/3. Whether
that is the new targets or the new start molecules is not separable from this run: the
test split changes both at once.

## Changes made to get here

- `reinvent4/tools/score_lead_qedsa.py`: added `--by-task` (per-task breakdown -- with
  one configuration the per-axis marginals and the `centred` column both degenerate to
  zero, and the tool now says so rather than printing `+0.000` unexplained) and
  `--require-test-split` (refuses any run not in `LEAD_TEST_TASKS`, the mirror of
  `score_lead_phase2.py`'s guard). Without that flag this tool would happily average a
  validation task into a held-out number.
- `reinvent4/slurm/score_lead_phase2.slurm`: runs both scorers, each under the guard,
  and exits nonzero if either refuses. Neither can mask the other's failure.
- `reinvent4/tests/test_score_lead_qedsa.py`: new, 11 tests. They pin that the filter
  *selects* keys from `benchmark.tasks.lead_constraints` rather than restating any
  threshold, that `docking_score` is absent and the other three present, that the guard
  refuses `parp1` mol 0 and accepts `parp1` mol 2 (it keys on the pair, so a
  target-level check gets this exactly backwards), and that a budget-short run is
  counted but never averaged.

Job 464238: **405 passed, 1 skipped, 2 failed** in 58.97 s. The two failures are the
long-standing `test_paper_conformance.py` pair pointing at `saturn/run_saturn_hit.slurm`
and `genetic_chemllama/` -- untouched here, failing before this change. Pass count rose
394 -> 405.

Re-run after adding `benchmark/lead_seed_vs_floor.py` and its launcher, job **464245**:
**405 passed, 1 skipped, 2 failed** in 52.02 s -- the same two. The new SLURM script does
not trip the conformance checks that scan launchers.

A first version of the by-task test failed (job 464231) because its one-row fixture is
short against the default budget 1000, so the summary line it asserted on never
printed. The fix was in the test, not the tool; the behaviour it caught -- a short run
being excluded from the mean -- is now pinned by a test of its own.

## What is not known

- **Which lead row is THE leaderboard row is still undecided.** `BEST_HPARAMS.md`
  carries both the RNN row (a measured null: 0 of 431,712 molecules cleared 0.6) and
  this Mol2Mol row, and says the choice is not made here.
- **No oracle-noise floor on the lead metric itself.** Report 27 measured per-docking
  noise (`5ht1b` moves > 2 kcal/mol on 21.7 % of repeat dockings); nobody has measured
  what that does to a top-1-of-1000 statistic. The per-task sds above (0.000-0.929) are
  not known to be larger than that floor.
- **The 48 % fallback is not yet in any caption.** It must travel with the 9.500
  wherever that number goes.
- **No comparison with the other methods on the test split.** 9.500 is a number without
  a baseline beside it in this report.

## Open items

- [x] Run the seed-vs-floor check on the six **validation** tasks. Done, job 464241:
      **6 of 6 fail**, 13 of 15 across the whole lead benchmark. Same structural cause.
- [ ] **Decide whether the lead metric's fallback should be the seed's score at all.**
      On 13 of 15 tasks it is a value the filter H would reject. This is a benchmark
      design question, not a REINVENT4 one, and it affects every method's lead row.
- [ ] Decide whether `parp1` [2], `fa7` [2] and `braf` [0] are reported as results at
      all, or flagged as tasks on which the metric is uninformative.
- [ ] Put the 48 % fallback into every caption that carries 9.500.
- [ ] Decide the leaderboard lead row: RNN or Mol2Mol.
- [ ] Measure the oracle-noise floor on the lead metric itself (re-score the replicate
      arms 453185 vs 461819/461820 at grid indices 16 and 36).
