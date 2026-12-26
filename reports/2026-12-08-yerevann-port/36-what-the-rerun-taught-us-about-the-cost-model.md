# What the re-run taught us about the cost model

**Status:** done — 2026-12-22
**Machine:** `yerevann-cluster` (see `reports/MACHINES.md`)

## Goal

Job 479206 ran 33 cells that report `34-` had *predicted* the cost of. That turns 33
extrapolations into 33 held-out predictions with known answers — a free calibration of the
method that priced the other 156 cells as infeasible.

The question this answers is not "did the repair work" (it did, see `35-`). It is
**"should we believe the 10,523 GPU-hour figure that is keeping us from repairing the
`128/32` corner?"**

## Outcome

**No, not as stated.** The log model is refuted outright. The power-law and linear models
are unbiased at the median and indistinguishable from each other, but they scatter by a
factor of 6.6 at p90 — and the scatter has an identifiable cause that report `34-` did not
account for: **a re-run is a fresh trajectory, not a continuation of the old one, and
trajectory-to-trajectory variance at an identical seed reaches 14x.**

What survives from `34-`: the *ordering*. `128/32` is far more expensive than the cheap
tier, robustly, under every model. What does not survive: the specific figure, and the
claim that the corner's runs are **impossible to submit**.

## 1. The models against the truth (job 479665)

Each model was fitted on the original truncated run's tail and asked for the steps needed
to reach 1000 unique molecules. Job 479206 then ran that cell to 1000 and reported what it
actually took.

Ratio of predicted to actual, over all 33 cells — 1.0 is perfect, above 1 over-predicts:

| model | median | p10 | p90 | max | within 2x |
|---|---|---|---|---|---|
| linear (optimistic) | **1.16x** | 0.51x | 6.60x | 9.33x | 21 of 33 |
| power law | **1.14x** | 0.61x | 6.66x | 16.62x | 23 of 33 |
| log model | 1.76x | 0.86x | 9.55x | 39.53x | 17 of 33 |

And against wall clock, where `34-` made its headline claim:

| | predicted longest cheap cell | actual |
|---|---|---|
| linear | 5.2 h | **4.57 h** |
| power law | 11.9 h | 4.57 h |
| log model | 29.5 h | 4.57 h |

Median cell 1.81 h, p90 3.77 h. The whole job cost **15.5 GPU-hours** against the ~22
estimated in `34-`.

So the log model over-predicts by ~1.8x at the median and is worst on every single
statistic. It should not be used again. Linear and power are a coin flip between them:
1.16x vs 1.14x median, 21 vs 23 within 2x. **Report `34-` was right to price three ways
and right to call the magnitudes soft. It was wrong to let the power law's 10,523 carry
the infeasibility conclusion.**

## 2. Why the scatter is there (job 479668)

The extrapolation projects one trajectory forward. The re-run does not continue that
trajectory — it starts a new one. If saturation were a property of the (arm, task, seed)
cell, the two would agree. They do not.

Steps needed for the same first-N unique molecules, original run vs re-run, same cell,
same seed, same config but for the ceiling:

```
median 1.31x   min 0.49x   max 14.15x
the re-run was FASTER in 24 of 33 cells, slower in 9
more than 2x apart either way: 13 of 33
```

The extremes are all `512/32`: `512/32/100/1.0/25` 5ht1b m0 s2 needed 6,369 steps for its
first 793 molecules the first time and **450 steps** the second. `512/32/99999/0.8/25`
5ht1b m0 s0: 6,332 steps, then 613.

**This is not an artefact of raising the ceiling.** `max_steps` bounds the loop
(`learning.py:114`), triggers termination (`:162`) and is handed to the reporters as
metadata (`:344`). Nothing in REINVENT4's RL module schedules against it — there is no
learning-rate scheduler at all, and `learning_strategy` is `dap` at a fixed rate of
0.0001. So the comparability argument in `35-` stands, and the divergence is something
else.

It is residual non-determinism. The seed is live — REINVENT4 v4.5.11 cannot be seeded
through its own CLI, so `reinvent4/reinvent_launch.py:45` applies `set_seed()` before
handing over — but GPU float ordering and the shared oracle service leave enough
divergence for an RL loop that feeds its own samples back in to amplify into a different
trajectory. Once two runs diverge, they saturate differently.

## 3. The dated correction to report 34

> **2026-12-22.** `34-` concluded that the 156 `128/32` cells are "measured to be
> infeasible, not under-measured", on 10,523 GPU-hours (power law) with the worst runs
> exceeding `research`'s 121 h MaxTime. Job 479665 shows that conclusion rests on a
> prediction method whose per-cell error reaches 16x, and job 479668 shows why: it
> projects a single trajectory forward when the trajectory itself is not reproducible
> within a factor of 14. The bias is toward over-prediction — the re-run was faster in 24
> of 33 cells.
>
> What stands: `128/32` is much more expensive than the cheap tier. That ordering held
> across all three models and is unaffected.
>
> What falls: the figure, and "not submittable". Under the linear model — which performed
> exactly as well as the power law here — the corner is 342 GPU-hours with a longest run
> of 64.6 h, which `research` **will** accept.

## 4. What this costs the grid's other numbers

This is the fifth objection to the F table (job 462976) and the `28-` marginals, and it is
a different one from the other four. **Within-cell run-to-run variance is large** — 13 of
33 cells differ by more than 2x between replicates at the same seed. Any per-arm mean over
18 runs carries that noise, and the three "seeds" are not reproducible replicates but
three draws from a wide distribution. The seed-to-seed spread already reported is
therefore a floor on the true uncertainty, not an estimate of it.

## Jobs

| Job | What | Result |
|---|---|---|
| 479206 | the re-run itself | COMPLETED, 4 shards, 33/33 cells at budget — see `35-` |
| **479665** | three models scored against the actual outcome | COMPLETED in 43 s. Verbatim in `36-model-scorecard-479665.txt` |
| **479668** | replicate spread at an identical seed | COMPLETED in 1 m 12 s. Verbatim in `36-replicate-spread-479668.txt` |

## Open items

- [ ] **Decide the `128/32` corner again, on better evidence.** The 24 GPU-hour pilot
      proposed in `34-` is now better justified, not less: it measures the corner directly
      instead of extrapolating it. One run of `128/32/99999/0.8/25` with the ceiling at
      100,000, capped at 24 h, settles whether the corner is 342 GPU-hours or 10,523.
- [ ] **Re-state the grid's uncertainty.** Seed-to-seed spread understates it; within-cell
      replicate spread (median 1.31x, up to 14x in steps) belongs in any caption that
      reports a per-arm mean.
- [ ] **Nothing here used the `34-` recommendation's 2-shard shape.** 4 shards at the
      VRAM cap of 9 was faster for the same GPU-hours; `34-`'s shard arithmetic assumed 18
      per shard and should not be reused.
