# The lead metric without the docking floor, over all 48 combinations

**Machine:** `yerevann-cluster` (see `reports/MACHINES.md`)
**Date:** 2026-12-19
**Jobs:** 463926 (QED+SA only) and **463949 (QED+SA+similarity, the one adopted)** —
`score_lead_qedsa.slurm 453185 461750 461916`, 864 runs each, both exit 0
**Tool:** `reinvent4/tools/score_lead_qedsa.py` (new), launcher
`reinvent4/slurm/score_lead_qedsa.slurm` (new)

## The rule, as the user specified it on 2026-12-19

> among the molecules satisfying QED and SA constraints, report the top-1 docking score;
> if that is lower than the seed molecule's docking score, report the seed's score.
> Average over all task x seed runs, mean +- std per combination.

Implemented exactly, as job 463926. The user then read the result and **added
similarity >= 0.60 back into the filter**, which is job 463949 and the tool's default
from 2026-12-19; `--no-similarity` reproduces 463926. Both are reported below, because
the comparison is itself the finding.

QED `[0.60, 1.00]`, SA `[1.00, 4.00]` and similarity `[0.60, 1.00]` are selected from
`benchmark.tasks.lead_constraints`, so no threshold is restated here. The seed's score
comes from `benchmark.actives_loader.lead_seed_ds`. The per-target hit docking floor is
dropped in both variants -- that is the constraint causing the benchmark rule's 53 %
fallback.

**This is not the benchmark metric and must not be labelled as one.** The benchmark's
filter H is QED and SA and similarity >= 0.6 **and** the per-target hit docking floor
(`parp1` 10.00, `fa7` 8.50, `5ht1b` 8.7845). The adopted rule drops that floor only.
`analyze_lead_grid.py` remains the benchmark number; see `28-`.

A seeded Mol2Mol run keeps its lead in inception's replay memory and resamples it, so
the seed is normally in the passer set at its own score. A `best < seed` test would
therefore never fire. The test used is `best > seed_ds` to have improved, so
`no-improve` counts runs whose best QED+SA-valid molecule did not beat the molecule they
started from.

## What each filter does to the metric

| | benchmark rule (`28-`) | QED+SA only (463926) | **QED+SA+sim (463949)** |
|---|---|---|---|
| runs reporting the seed's score | 371 of 702 (**53 %**) | 2 of 864 | **86 of 864 (10 %)** |
| passers per run | 0.6 - 9.1 | 576 | **277** |
| grand mean score | 8.401 | 9.883 | **8.962** |
| spread of arm means | 1.07 (22 arms) | 0.91 | **1.52** |
| mean within-arm centred sd | - | 0.570 | **1.390** |

The hit docking floor was the entire cause of the fallback problem: removing it takes
53 % down to 10 % even with similarity still enforced. Similarity costs half the passers
and more than doubles the within-arm noise, which is the price of scoring the molecules
the task actually asks for.

## The adopted ranking (job 463949)

`centred` subtracts each task's own grid-wide mean before averaging. The raw sd is
mostly the spread between the six validation tasks, which dock on different scales
(task block F=118.98, job 462976); it is not the arm's reliability. The centred sd is.

| # | sigma | batch | dist | temp | bucket | mean +- sd | centred +- sd | full/18 |
|---|---|---|---|---|---|---|---|---|
| 1 | 512 | 32 | 99999 | 1.0 | 1000 | **9.511 +- 1.628** | **+0.550 +- 1.031** | 18 |
| 2 | 512 | 32 | 100 | 1.0 | 1000 | 9.478 +- 1.644 | +0.516 +- 1.082 | 18 |
| 3 | 128 | 64 | 100 | 1.0 | 1000 | 9.417 +- 1.542 | +0.455 +- 0.819 | 17 |
| 4 | 128 | 64 | 99999 | 1.0 | 1000 | 9.406 +- 1.708 | +0.444 +- 1.063 | 16 |
| 5 | 512 | 64 | 100 | 1.0 | 25 | 9.400 +- 1.812 | +0.438 +- 1.214 | 18 |
| ... | | | | | | | | |
| 48 | 128 | 32 | 99999 | 0.8 | 25 | 7.994 +- 1.950 | -0.967 +- 1.580 | 4 |

Full 48 rows in `29-full-table-463949-with-similarity.txt`; the QED+SA-only table is
`29-full-table-463926.txt`.

**Seventeen arms tie with the best** at one standard error of the difference. The
centred SE of an arm mean is about 0.243 here (against 0.126 without similarity),
because the noise doubled. The grid does not resolve a single winner.

## Adding similarity back changes which axis matters

Per-axis marginals on the centred score, both filters side by side:

| axis | QED+SA only (463926) | **QED+SA+sim (463949)** |
|---|---|---|
| `sigma` | 128 -0.129, 512 +0.129 (**gap 0.258**) | 128 -0.006, 512 +0.006 (**gap 0.012 — null**) |
| `temperature` | 0.8 -0.128, 1.0 +0.088, 1.2 +0.040 (gap 0.216) | 0.8 -0.231, **1.0 +0.268**, 1.2 -0.038 (**gap 0.499**) |
| `batch_size` | 32 -0.025, 64 +0.025 (gap 0.050) | 32 -0.110, 64 +0.110 (gap 0.220) |
| `bucket_size` | 25 -0.011, 1000 +0.011 (gap 0.022) | 25 -0.100, 1000 +0.100 (gap 0.200) |
| `distance_threshold` | +0.000 / -0.000 (**null**) | +0.022 / -0.022 (**null**) |

`sigma` goes from the strongest axis to nothing. `temperature` roughly doubles and
becomes the strongest. `bucket_size` and `batch_size` come up from the noise.

**The ranking is not robust to the filter choice.** Arms move a mean of **12.6 places
of 48** between the two tables, and the QED+SA-only winner
(`512`/`32`/`99999`/`1.0`/`25`) falls to **rank 27** once similarity is enforced. Any
single "best configuration" read off either table is a weaker claim than it looks.

## What survives both filters

`temperature=1.0` is best and `temperature=0.8` is worst under **both**, and it is the
only axis for which that holds. Among the 17 arms tied at the top of the adopted table,
11 are `temperature=1.0`. That is the one configuration claim this grid supports.

`sigma=512` is still the right choice, but on the **feasibility** grounds of `28-`, not
on score: at `sigma=128`/`batch=32` the budget fails in 59.7 % of runs. The top-ranked
arm here is `sigma=512`/`batch=32`, which has 18/18 full-budget runs and only 7 short
runs across its whole cell, so the best-scoring arm is also a feasible one.

## Open items

- [ ] **No single configuration is resolved.** 17 arms tie at 1 SE. If one must be
      frozen for Phase 2, the defensible reading is `temperature=1.0` (robust across
      both filters) and `sigma=512` (feasibility, `28-`), with `batch_size`,
      `distance_threshold` and `bucket_size` chosen on cost rather than evidence. The
      top arm, `sigma=512`/`batch=32`/`dist=99999`/`temp=1.0`/`bucket=1000`, satisfies
      both and is 18/18 full-budget.
- [ ] **Which metric goes in the paper is still open.** Three now exist: the benchmark
      rule (53 % fallback, `28-`), QED+SA+similarity (10 % fallback, this file), and
      QED+SA only (2 runs, this file). They disagree on the ranking.
- [ ] `score_lead_qedsa.py` has no test. It needs one pinning that `--no-similarity`
      reproduces 463926 and that the default filter carries all three constraints.
- [ ] Budget-short runs are **included**, as "all task x seed runs" specified. 162 of
      864 are short; `full`/`short` is printed per arm. Three of the top five arms have
      16-18 full runs, but rank 12 has only 9, so the tie set does lean on short runs.
- [ ] The oracle-noise floor (`27-`) is still unmeasured on this metric. With a centred
      sd of 1.39 and `5ht1b` dockings moving >2 kcal/mol 21.7 % of the time, some of the
      within-arm spread is the oracle, not the configuration.
