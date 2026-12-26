# The hit validation grid, cell by cell

**Machine:** `yerevann-cluster` (see `reports/MACHINES.md`). Partition `research_cpu`.

**Status:** done — 2026-12-11.

## Goal

`08-phase2-hit-and-spec.md` carries a per-task table for spec validation, spec test and
hit test. It has never carried one for hit validation. The 360-run sweep was analysed as
an ANOVA — "does any axis move the hit rate?" — and that question is answered with F
statistics, not with cells, so the per-(target, configuration) means reached
`figures.json` and never a table anyone reads.

The consequence is a number this project has been quoting without provenance. `08-`
says braf and jak2 "land inside the validation spread", and cites that spread as
"2 % (`fa7`) to 24 % (`5ht1b`)" — a prose range naming no configuration, no job and no
seed count. Under this project's own rule that is not a result.

This produces the missing table. **No new compute**: the 360 runs already exist, so this
re-scores histories on disk and spends zero oracle calls.

## Tool

`reinvent4/tools/hit_validation_cells.py` (new), launched by
`reinvent4/slurm/hit_validation_cells.slurm` (new, `research_cpu`, 4 CPU, 16 G, 30 min).

It computes nothing of its own. `render_hit_figures.collect` finds and keys the runs,
`analyze_sweep.score_history` scores them, so every number below is the same number the
sweep tools print, through `verify_phase0.constraints_for` and
`benchmark/metrics/task_metrics.py`. A presentation tool that re-derived its own hit rate
would be a second definition of the metric — the mistake `constraints_for`'s docstring
exists to warn about.

Three refusals, each for a failure already paid for in this project:

1. **A target outside the hit validation split.** Printing `braf` or `jak2` in the same
   table is how a test number gets quoted as a validation one later.
2. **A ragged grid.** Every cell must carry the same seed set. `render_hit_figures.py`
   already refuses a *missing* (combination, seed) cell; this refuses the weaker case it
   does not catch — cells that are each complete but averaged over different seeds, whose
   sds are then not comparable with each other.
3. **A partial validation set.** Two targets of three is not the validation grid, and a
   row mean over a subset would be quietly wrong rather than loudly absent.

The frozen row is read from `reinvent4/configs/hit.json` through the same `config_key`
that keys the runs, not hardcoded, so the marked row is by construction the one
`phase2_hit.slurm` would run. Six tests in `reinvent4/tests/test_hit_validation_cells.py`.

> **Generalised the same day, 2026-12-11.** Adding the spec grid (`19-`) turned
> `hit_validation_cells.py` into `reinvent4/tools/validation_cells.py` with a
> `--category {hit,spec}` switch, and `hit_validation_cells.slurm` into
> `validation_cells.slurm`, which takes the category as its first argument. The tests
> merged into `reinvent4/tests/test_validation_cells.py`. Scoring moved from
> `analyze_sweep.score_history` to `score_phase2.score_run`, which dispatches the metric
> per category and is the function the Phase 2 leaderboard numbers come from; for hit the
> two are the same computation. **Job `442517` below ran the pre-rename tool**, and job
> `442557` re-ran this grid through the generalised one as a regression check.

## Results

**Job `442517`**, `hit_validation_cells.slurm 426193 426194 426195`, budget 3000,
seeds 0–9, 12 configurations × 3 targets = **36 cells, 360 runs**, 12 shards per target.
Mean hit rate % ± sd over the 10 seeds.

| `sigma` | `batch` | `bucket` | `parp1` % | `fa7` % | `5ht1b` % | MEAN % |
|---|---|---|---|---|---|---|
| 128 | 32 | 25 | 6.457 ± 0.741 | 1.947 ± 0.263 | 24.300 ± 4.334 | 10.901 |
| **128** | **32** | **3000** | **6.350 ± 0.272** | **1.917 ± 0.154** | **24.617 ± 3.435** | **10.961** ← frozen |
| 128 | 64 | 25 | 6.193 ± 0.312 | 2.140 ± 0.232 | 24.367 ± 4.427 | 10.900 |
| 128 | 64 | 3000 | 6.397 ± 0.658 | 2.113 ± 0.196 | 23.757 ± 3.943 | 10.756 |
| 256 | 32 | 25 | 6.243 ± 0.652 | 1.893 ± 0.409 | 24.267 ± 3.665 | 10.801 |
| 256 | 32 | 3000 | 6.583 ± 0.540 | 1.977 ± 0.308 | 23.967 ± 4.312 | 10.842 |
| 256 | 64 | 25 | 6.330 ± 0.502 | 2.017 ± 0.312 | 23.713 ± 4.352 | 10.687 |
| 256 | 64 | 3000 | 6.503 ± 0.653 | 2.050 ± 0.211 | 24.027 ± 3.875 | 10.860 |
| 512 | 32 | 25 | 6.340 ± 0.624 | 1.893 ± 0.265 | 24.327 ± 4.181 | 10.853 |
| 512 | 32 | 3000 | 6.773 ± 0.785 | 1.837 ± 0.362 | 24.097 ± 4.024 | 10.902 |
| 512 | 64 | 25 | 6.210 ± 0.388 | 2.073 ± 0.273 | 24.140 ± 4.196 | 10.808 |
| 512 | 64 | 3000 | 6.413 ± 0.418 | 2.017 ± 0.239 | 24.153 ± 3.755 | 10.861 |

### Hit validation at the frozen configuration

The number that did not exist before today. `sigma=128, batch_size=32, bucket_size=3000`:

| Task | Seeds | Mean hit rate % | sd | min | max |
|---|---|---|---|---|---|
| `parp1` | 10 | **6.350** | 0.272 | 5.900 | 6.600 |
| `fa7` | 10 | **1.917** | 0.154 | 1.567 | 2.067 |
| `5ht1b` | 10 | **24.617** | 3.435 | 19.533 | 29.833 |
| mean over tasks | | **10.961** | | | |

`08-`'s prose spread is now exact: the validation targets run **1.917 % to 24.617 %** at
the frozen configuration. `braf` at 2.623 % and `jak2` at 10.260 % do sit inside it, so
that claim survives being made precise — but it is now a claim about a stated
configuration measured on a named job, which it was not before.

### The ANOVA result, visible without the ANOVA

| target | sd across the 12 configurations | mean sd across the 10 seeds | ratio |
|---|---|---|---|
| `parp1` | 0.166 | 0.545 | **3.3×** |
| `fa7` | 0.095 | 0.269 | **2.8×** |
| `5ht1b` | 0.257 | 4.042 | **15.7×** |

(The first column is printed by job `442517`; the second and third are arithmetic over
the twelve sds in the table above, not a separate measurement.)

**On every target the seed-to-seed noise inside one cell is larger than the entire spread
across all twelve configurations.** This is `07-`'s null result stated without a single
F statistic: the whole grid moves `parp1` by 0.580 points end to end, while one
configuration's ten seeds swing 0.7.

`5ht1b` makes it vivid. Twelve configurations span **0.904** points (23.713 to 24.617).
The frozen cell's own ten seeds span **10.300** points (19.533 to 29.833) — **11× the
entire configuration range**, within a single configuration.

### The frozen row is the argmax, and that means nothing

The MEAN column's maximum is the frozen row, 10.961. This is a coincidence and must not
be read as support for the configuration. The twelve row means span 10.687 to 10.961 —
**0.274 points** — against per-cell seed sds of 0.154 to 4.427. An argmax over twelve
means separated by a tenth of the noise is the index of a coin flip, which is exactly the
warning `select_hit_config.py`'s docstring ends on.

`BEST_HPARAMS.md` already records the hit row as frozen on *absence* of evidence on all
three axes, with the `batch_size` = 32 selection explicitly retracted (`07-`). Nothing
here changes that, and this table is not a reason to revisit it.

## Cross-check

Every cell was independently reproduced. `render_hit_figures.py` computed the same
per-(target, configuration) means and sds on **job `428505`** (2026-12-09) into
`figures.json`, by a different code path at a different time:

| cell | job `428505` `figures.json` | job `442517` |
|---|---|---|
| σ128 b32 k25, `parp1` | 6.456666666666666 | 6.457 |
| σ128 b32 k25, `fa7` | 1.9466666666666665 | 1.947 |
| σ128 b32 k25, `5ht1b` | 24.3 | 24.300 |
| σ128 b32 k3000, `parp1` | 6.35 | 6.350 |
| σ128 b32 k3000, `5ht1b` | 24.616666666666667 | 24.617 |
| σ128 b64 k25, `fa7` | 2.1399999999999997 | 2.140 |

Agreement is exact to the printed precision. The two tools share `score_history`, so this
checks the collection and aggregation layers rather than the metric itself; the metric is
checked by `test_the_cell_mean_is_the_same_number_analyze_sweep_prints`, which re-scores
a fixture through `analyze_sweep.score_history` directly.

## What this does not establish

- **It is not a selection.** The configuration was frozen on 2026-12-09 before these
  numbers were printed, and `07-` froze it on absence of evidence. This is reporting.
- **It does not change the leaderboard.** The hit row needs the *test* number, 6.442
  (job `428510`, scored `429048`), which was already complete.
- **The 10 seeds are the sweep's seeds**, 0–9, the paper's. No new seeds were run and no
  seed was re-run, so nothing here is independent of job `426193`/`426194`/`426195`.
- **`5ht1b`'s 15.7× ratio is not explained.** It has carried an outsized seed variance
  since the first sweep; this quantifies it per cell for the first time but says nothing
  about why.

## Open items

- [ ] `5ht1b`'s seed variance (sd 3.4–4.4 points on a mean of 24, ~16 % relative, against
      ~8 % for `parp1` and ~13 % for `fa7`) is unexplained and now measured in all 12
      cells. If any hit number is ever reported at fewer than 10 seeds, this is the task
      that will make it unreliable.
- [ ] The same table does not exist for the **spec** grid (jobs `429068`/`429069`, 72
      runs, 12 configurations × 2 tasks × 3 seeds). `09-` reports its ANOVA and argmax but
      no cells. The tool is hit-specific — it asserts the hit validation split and scores
      with `metric_hit_rate`, and spec needs `metric_spec_margin_topk_mean`.
