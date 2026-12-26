# The Mol2Mol lead validation grid: what it measured and what it selects

**Machine:** `yerevann-cluster`. **Date:** 2026-12-17.
**Jobs:** 453185 (the grid), 454584 (scoring), 454599 / 454600 / 454601 (ANOVA).

The grid ran. This file is its result: what was measured, what is significant, what is
not, and which configuration the measurement selects for the test split.

## 1. The run

**Job 453185**, `rv4_lead_m2m_grid`:

```
COMBOS_PER_TASK=1 sbatch --array=12-23,36-47%7 --mem=48G \
  --job-name=rv4_lead_m2m_grid reinvent4/slurm/lead_sweep_array.slurm
```

24 combinations (the `batch_size=64` half -- see `25-` for why the other half was not
submitted) x 6 lead validation tasks x 3 seeds = **432 runs, 432,000 oracle calls**.
Submitted 2026-12-17 ~03:5x, first shard RUNNING 04:00:10, last shard ended 09:58:20 --
**about 6 hours wall from submission to the whole grid being on disk**, with `%7`
holding it to 7 concurrent GPUs.

No shard timed out. The longest was 453185_12 at 02:52:38 against the 7 h limit, so the
walltime sizing had a 2.4x margin; the sizing argument in `25-` was sound but
conservative. The `--mem=48G` override was necessary and sufficient: nothing OOMed.

### Cost, measured

| Half | Shards | Wall per shard | s/call |
|---|---|---|---|
| `sigma=128` (12-23) | 12 | 1:47 - 2:53 | 0.3333 - 0.5752 |
| `sigma=512` (36-47) | 12 | 0:36 - 0:52 | 0.1228 - 0.1731 |

The `sigma=512` half is **~3x cheaper per oracle call**, and lands at 0.12-0.17 s/call
against the 0.1826 s/call the de-novo hit array (500367) measured at this same
32-CPU / 9-worker shape. That is the key to reading the whole table: a Mol2Mol shard is
only slow when the agent is re-proposing molecules the oracle has already scored. Those
duplicates cost GPU time and advance no counter. **An arm's s/call is a duplication
measure, not a docking measure**, and the arms that spend their budget run at the same
rate as de-novo generation.

## 2. Budget: `sigma=512` closes the failure that `batch_size=64` left open

Of the 432 runs, **406 spent the full 1,000-call budget and 26 did not.**

| sigma | runs | short | share short |
|---|---|---|---|
| 128 | 190 | **26** | 12.0% |
| 512 | 216 | **0** | 0.0% |

**Every short run is a `sigma=128` run.** All 12 `sigma=512` shards came in at 18/18
runs x 1000 calls. This was not predicted -- `sigma` had never been measured at any
batch size before this grid (`25-`, open items), and the probes that found `batch_size`
were all at `sigma=128`.

So the feasibility picture from `25-` was incomplete rather than wrong. `batch_size=32`
fails outright (1-2 of 6 tasks). `batch_size=64` at `sigma=128` mostly works but loses
12% of its runs. `batch_size=64` at `sigma=512` loses none.

A mechanism consistent with this, **not established by it**: `sigma` multiplies the
score term in REINVENT's augmented likelihood, so a larger `sigma` weights the score
against the prior more heavily. The scores here are small (0.08-0.18), so at
`sigma=128` the augmented likelihood sits close to the prior's and the agent is pulled
toward the seed's immediate neighbourhood -- a narrow set it exhausts, after which it
resamples. This is a hypothesis that fits the duplication reading of s/call above. It
has not been tested and should not be reported as the cause.

## 3. The metric

Scored by `reinvent4/tools/analyze_lead_grid.py` (new, job 454584), which keys each run
by all five axes read from its own `config.json`. It computes nothing itself: the lead
score comes from `analyze_lead_screen.score_run`, i.e. the paper's rule -- top-1 docking
among molecules satisfying H, with the seed-score fallback -- and the thresholds come
from `benchmark/tasks.py` via `verify_phase0.constraints_for`.

**Why a new file rather than the existing tools.** `analyze_sweep.config_key` and
`anova_sweep.AXIS_NAMES` are the literal 3-tuple `(sigma, batch_size, bucket_size)`.
Pointed at this grid they would have pooled 24 configurations into 4 and averaged over
`distance_threshold` and `temperature` **without saying so**. Both existing tools are
correct for the hit and spec grids, which vary exactly those three axes, and were left
untouched: every hit and spec number already reported came from them, and a change there
would put those numbers in question to fix a problem they do not have. Consolidating the
two is an open item below, and the consolidation must not move a recorded number.

Short runs are excluded from every score. Their metric is computed over fewer oracle
calls than the benchmark specifies and is not comparable with a full run's.

## 4. What is significant: `temperature`, and nothing else

Blocked factorial ANOVA (`reinvent4/tools/anova_lead_grid.py`, jobs 454599/454601),
406 full-budget runs, blocked on the lead task -- a (target, start molecule) **pair**,
because the hit analysis put target and seed at 99.6% of total variance.

| Term | df | F | p |
|---|---|---|---|
| **task (block)** | 5 | **58.34** | **0.0000** |
| sigma | 1 | 0.04 | 0.8470 |
| distance_threshold | 1 | 0.05 | 0.8234 |
| **temperature** | 2 | **3.92** | **0.0206** |
| bucket_size | 1 | 0.92 | 0.3382 |
| all 11 interaction terms | 1-2 | 0.00 - 1.74 | 0.1777 - 0.9649 |
| residual | 377 | | |

Grand mean 8.534 over 406 runs; residual sd 1.673.

The same model at the seed floor (job 454600 -- **not** the benchmark metric; it asks
only whether the agent improved on its own starting molecule) agrees on every term:
task F=55.62 p<0.0001, temperature F=3.41 **p=0.0340**, everything else p>=0.0958.

### Marginal means

| Axis | Level | Runs | Short | Mean lead | sd | Fallback |
|---|---|---|---|---|---|---|
| sigma | 128 | 190 | 26 | 8.552 | 2.074 | 49% |
| sigma | 512 | 216 | **0** | 8.519 | 2.269 | 48% |
| distance_threshold | 100 | 202 | 14 | 8.516 | 2.141 | 49% |
| distance_threshold | 99999 | 204 | 12 | 8.553 | 2.218 | 48% |
| temperature | 0.8 | 125 | **19** | **8.227** | 2.228 | **57%** |
| temperature | **1.0** | 138 | 6 | **8.806** | 2.105 | **42%** |
| temperature | 1.2 | 143 | 1 | 8.541 | 2.181 | 47% |
| bucket_size | 25 | 202 | 14 | 8.454 | 2.215 | 50% |
| bucket_size | 1000 | 204 | 12 | 8.614 | 2.142 | 47% |

`temperature=1.0` is best on all three counts at once -- highest mean, lowest fallback,
and second-fewest short runs -- and `temperature=0.8` is worst on all three. That
coherence is worth more than the p-value, for the reason in the next section.

### Three reasons not to overclaim `temperature`

1. **Multiple comparisons.** 15 terms were tested. A Bonferroni threshold is
   0.05/15 = 0.0033, and p=0.0206 does not clear it. Taken as one test among fifteen,
   this is not significant.
2. **Effect size.** 8.806 - 8.227 = **0.58** against a residual sd of **1.673**, about
   0.35 sd. Next to the task block's F=58, it is small.
3. **Unbalanced cells.** Dropping 26 short runs leaves 12-18 runs per configuration, so
   the sums of squares are not orthogonal and the F statistics are approximate. The
   imbalance is itself caused by the budget failure, and it is not random with respect
   to the factor being tested -- `temperature=0.8` contributed 19 of the 26 short runs.
   The levels that look worse are the levels that lost the most runs.

Point 3 cuts both ways and is the honest reading: `temperature=0.8` may look bad partly
*because* its weakest runs were excluded, or the exclusions may be the same underlying
weakness showing up twice. This design cannot separate those.

## 5. Half the runs measured nothing

**48% of full-budget runs fell back to the seed's docking score** -- they found no
molecule satisfying every constraint in H that also beat the seed. Fallback is near 48%
at every level of every axis except `temperature`, so it is a property of the task, not
of the tuning.

This is much better than the RNN lead grid, where fallback was total (job 436591: 432 of
432) and the ANOVA was 0/0, which is why `anova_lead_sweep.slurm` analyses Tanimoto
instead. Here there is real within-block variance and the lead score is analysable. But
a reported mean of 8.534 is still a mixture: about half of it is the seeds' own scores,
unchanged by anything the agent did. **The grid's headline number is not a measure of
generation quality alone**, and any downstream comparison must carry the fallback share
beside it.

At the seed floor, fallback drops to 5-9%. The gap between 48% and 7% is the measured
restatement of a thing already known (job 437378): **no lead seed in this benchmark
clears its own target's hit floor**, so the benchmark rule asks a lead run to beat a bar
its own starting molecule fails.

## 6. What the grid selects

On this measurement:

| Axis | Value | Why |
|---|---|---|
| `batch_size` | **64** | Forced. 32 cannot spend the budget (`25-`, four probes). |
| `sigma` | **512** | Forced by feasibility, not by score: 0 of 216 runs short against 26 of 190. The score difference (8.519 vs 8.552) is null at p=0.85. |
| `temperature` | **1.0** | Best mean, lowest fallback, few short runs -- but see the three caveats above. |
| `distance_threshold` | **free** | p=0.82. |
| `bucket_size` | **free** | p=0.34. |

`sigma=512` is the result that matters most and the one that was least expected. It does
not make the agent find better molecules -- it makes it find *different* ones, so the
budget gets spent and the run is comparable at all. Those are different claims and only
the second is supported here.

For the two free axes, the measurement gives no reason to prefer either level. They
should be set by a stated rule rather than by picking the highest cell mean out of four
noise-separated values -- choosing on an insignificant difference is exactly how a
validation split leaks into a test result.

**This selection has not been run through `select_lead_config.py`.** That tool reads 3
axes, like the others, and has no rule for budget-short arms; it would compare arms whose
metrics cover different numbers of oracle calls. Fixing it is a prerequisite for the test
split, not for this file.

## Open items

- [ ] **`select_lead_config.py` cannot select from this grid.** 3-axis key, and no rule
      for budget-short arms. Must be fixed before the test split is touched.
- [ ] **The two free axes need a stated tie-break rule**, decided before looking at the
      test split rather than after.
- [ ] **The 24 `batch_size=32` combinations remain unrun and undecided** (see `25-`).
      Note that the grid weakens the case for running them: `sigma=512` was the axis that
      fixed budget spend, and it was never tested at `batch_size=32`. A single probe at
      sigma 512 / batch 32 would settle whether that half is feasible after all, at ~1 h.
- [ ] **`anova_sweep.py` / `analyze_sweep.py` still hardcode 3 axes**, and there are now
      two near-duplicate pairs of tools. Consolidate behind a config-derived key, with a
      test pinning that the hit and spec numbers do not move.
- [ ] **The `temperature` finding is not established** -- it fails Bonferroni, the effect
      is 0.35 sd, and the cells are unbalanced in a way correlated with the factor. If it
      matters to the final table, it needs its own run at fixed `sigma=512` where no run
      is dropped.
- [ ] **48% fallback at the benchmark floor** must travel with every number from this
      grid.
- [ ] `anova_lead_grid.py` and `analyze_lead_grid.py` are new and have **no tests**.
      `score_run` is covered where it lives; the keying and the ANOVA assembly are not.
