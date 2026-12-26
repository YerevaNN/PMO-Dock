# The complete 48-configuration lead grid

**Machine:** `yerevann-cluster` (see `reports/MACHINES.md`)
**Date:** 2026-12-19
**Jobs:** 453185 (24 arms), 461750 (21 arms), 461916 (3 arms); scored by 462971, ANOVA 462976
**Budget:** 1000 oracle calls per run; 6 validation tasks x 3 seeds = 18 runs per arm

## What this is

The first scoring of all 48 configurations of `reinvent4/lead/hparams.yaml` together.
864 runs, 48 arms, no run unreadable (462971 exit 0). The grid varies five axes:
`sigma` (128, 512), `batch_size` (32, 64), `distance_threshold` (100, 99999),
`temperature` (0.8, 1.0, 1.2), `bucket_size` (25, 1000).

Three jobs produced it because the work was split and then re-split:

| Job | Arms | Why separate |
|---|---|---|
| 453185 | 12-23, 36-47 (`batch_size=64`) | The original submission |
| 461750 | 0-8, 24-35 (`batch_size=32`) | Submitted 2026-12-17 after the user rejected narrowing the grid |
| 461916 | 9, 10, 11 | 461750's `_9`/`_10`/`_11`, cancelled at 7 m 33 s to free GPUs for the 18-worker throughput test (report `27-`) and rerun at 18 workers |

461750's cancelled `shard-9-9`, `shard-10-10` and `shard-11-11` hold 27 truncated runs
(126-312 of 1001 history rows). They were renamed to `cancelled-461750-shard-N-N` under
`/mnt/weka/gsimonyan/results/sweeps/lead-mol2mol-461750/` so the scorer's `shard-*` glob
skips them. Nothing was deleted; the rename is reversible. Without it those 27 runs
would have been pooled into the same configuration keys as 461916's complete ones and
inflated the `short` column for arms 9, 10 and 11.

`461750_0` and `_7` were flagged in report `27-` as timeout risks. **They did not time
out** -- 6 h 28 m and 6 h 55 m against a 10 h limit. Both exited 1 on the budget guard.

## The result the grid actually produced: feasibility, not score

The `batch_size=32` half is **not** uniformly infeasible. That was the assumption behind
narrowing the grid, and it is wrong. It splits cleanly on `sigma`:

| sigma | batch | short runs | % short | arms with 18/18 | H-passers / run |
|---|---|---|---|---|---|
| 128 | 32 | 129 / 216 | **59.7 %** | 0 of 12 | 0.62 |
| 128 | 64 | 26 / 216 | 12.0 % | 3 of 12 | 1.98 |
| 512 | 32 | 7 / 216 | **3.2 %** | 7 of 12 | 5.56 |
| 512 | 64 | 0 / 216 | **0.0 %** | 12 of 12 | 4.88 |

`sigma=512` at `batch_size=32` spends its budget in 209 of 216 runs and finishes in
1 h 37 m - 2 h 58 m per shard. It was never run before 461750 and it is feasible. Six of
its twelve arms lost no runs at all.

The bad corner is one cell, `sigma=128` x `batch_size=32`, where more than half of every
arm's runs stop before the budget. Within that cell `temperature=0.8` is the worst:
arms 0, 1, 6 and 7 lost 15, 14, 14 and 12 of 18, against 9-10 for every `temperature`
1.0 or 1.2 arm in the same cell.

**This is the probe `00-overview.md` proposed on 2026-12-17 and declined to run on its
own.** The user's instruction to run the full grid produced it. Had the grid stayed
narrowed, a feasible quarter of the configuration space would have been recorded as
infeasible.

## The lead score does not separate the arms

Over the 22 arms where all 18 runs spent the budget -- the only arms that are comparable
without caveat -- the lead score at the hit floor spans **7.911 to 8.978**, a spread of
1.067, against a within-arm standard deviation of about 2.1. Per-axis marginals over the
same subset:

| axis | level | lead | level | lead | level | lead |
|---|---|---|---|---|---|---|
| sigma | 128 | 8.417 | 512 | 8.505 | | |
| batch_size | 32 | 8.480 | 64 | 8.499 | | |
| distance_threshold | 100 | 8.563 | 99999 | 8.444 | | |
| temperature | 0.8 | 8.255 | 1.0 | 8.746 | 1.2 | 8.455 |
| bucket_size | 25 | 8.368 | 1000 | 8.597 | | |

The largest gap on any axis is 0.49 (`temperature` 0.8 vs 1.0). Every one of them is
well inside one within-arm sd. **No axis moves the lead score by a detectable amount.**

## Why the F table (job 462976) should not be read as a finding

The ANOVA reports `sigma` p=0.0191, `batch_size` p=0.0073, `sigma x batch_size`
p=0.0000 (F=18.86) and `batch_size x temperature` p=0.0399. None of these should be
reported as an effect on lead score, for four reasons, three of them measured.

1. **The cells are unbalanced, and the imbalance is the thing being tested.** Cell sizes
   run 3 to 18. The tool prints the warning itself. But it is worse than non-orthogonal
   sums of squares: 162 runs were excluded for not spending their budget, and 129 of
   them are in one cell. The runs that survive in `sigma=128`/`batch=32` are the ones
   that happened to finish, which correlates with task and seed. That is survivorship
   selection acting directly on the main effect, not missingness at random. The
   `sigma x batch_size x distance_threshold` row has **negative SS** (-0.324), which is
   an arithmetic signature of exactly this.
2. **`sigma x batch_size` is the feasibility effect leaking through the exclusion.** The
   cell with F=18.86 behind it is the same cell that loses 60 % of its runs.
3. **Residual variance is not equal across blocks.** Report `27-` measured `5ht1b`
   moving by more than 2 kcal/mol on 21.7 % of repeat dockings of the same molecule,
   against `parp1`'s 0.0 %. The blocked model assumes one residual variance across the
   six task blocks; that assumption is measurably false.
4. **53 % of the scored runs are fallback.** 371 of 702 full-budget runs report their
   starting molecule's docking score, not anything the agent found. More than half the
   points in the F table are not measurements of the optimizer.

The block term itself (`task`, F=118.98) is real and uninteresting: the six validation
tasks dock at different scales.

## Fallback, by cell

| sigma | batch | fallback / full |
|---|---|---|
| 128 | 32 | 69 / 87 (79 %) |
| 128 | 64 | 93 / 190 (49 %) |
| 512 | 32 | 106 / 209 (51 %) |
| 512 | 64 | 103 / 216 (48 %) |
| **all 48** | | **371 / 702 (53 %)** |

This number must travel with every lead figure from this grid. An arm at 48 % fallback
has measured the optimizer on roughly half its runs.

## H-passers is the one place `sigma` does something

Molecules clearing the hit docking floor, per run, over the 22 clean arms:
`sigma=128` 2.20, `sigma=512` 5.18. On the raw cell split the gap is 0.62 vs 5.56.
`sigma=512` finds roughly five times as many H-passers.

This is **not** the benchmark metric, and with 53 % fallback the metric cannot see it:
a run with 5 H-passers and a run with 1 both report a top-1 score, and the fallback rule
hides runs with 0. It is recorded because it is the only axis effect in the grid with a
margin larger than its noise, and because it is the quantity a larger budget would most
plausibly convert into score.

## What this means for choosing a configuration

The grid does not select a configuration on score. It selects one on feasibility:

- **`sigma=512` is required.** At `sigma=128` the budget fails outright at `batch_size=32`
  and partially at `batch_size=64`, and H-passers are 2.4x lower.
- **`batch_size` is free** once `sigma=512`: 32 loses 7 runs of 216, 64 loses none, and
  the score difference is 0.02.
- **`distance_threshold`, `temperature` and `bucket_size` are all free.** Nothing in this
  grid distinguishes their levels on the benchmark metric.

So four of the five axes have no evidence behind them and the tie-break is a decision,
not a measurement. `select_lead_config.py` cannot make it: it keys on three axes and has
no rule for budget-short arms (open item, unchanged).

## Open items

- [ ] **The tie-break across four free axes is undecided.** `sigma=512` is settled by
      feasibility. `batch_size`, `distance_threshold`, `temperature` and `bucket_size`
      are not separated by anything measured here. A rule has to be chosen and written
      down before the test split is touched -- cheapest (`batch_size=64` halves the
      shard wall), or most H-passers, or the paper's default.
- [ ] **`select_lead_config.py` is wrong for this grid.** Three-axis key, no rule for
      budget-short arms. Prerequisite for the test split.
- [ ] **Decide whether to report the F table at all.** On the evidence above it should
      be withdrawn or replaced by a per-block analysis on the 22 balanced arms. Report
      `26-`'s `temperature` claim (p=0.0206) is superseded: on the full grid
      `temperature` is p=0.0759 and its marginals move 0.49 against a 2.1 sd.
- [ ] **53 % fallback is the headline caveat and is not yet in any figure caption.**
- [ ] **`5ht1b` still undecided** (report `27-`): 21.7 % of its dockings move by more
      than 2 kcal/mol. Keep, repeat-dock, or report with its own error bar.
- [ ] **The oracle-noise floor on the lead metric itself has not been measured.** Report
      `27-` measured it per docking. The replicate arms (453185 vs 461819/461820 at
      indices 16 and 36) can be re-scored to give the spread of per-run *lead score*,
      which is the honest error bar for every number above. Not run.
- [ ] Neither `analyze_lead_grid.py` nor `anova_lead_grid.py` has a test.
