# The spec validation grid, cell by cell

**Machine:** `yerevann-cluster` (see `reports/MACHINES.md`). Partition `research_cpu`.

**Status:** done — 2026-12-11.

## Goal

`18-` did this for hit. `09-spec-hyperparameter-grid.md` reports the spec grid's ANOVA
and its argmax over jobs `429068`/`429069`, but never its 24 cells — so the same gap
existed on the spec side: a grid analysed only by the question "does any axis move the
margin?", with the per-cell numbers never printed.

**No new compute.** The 72 runs already exist; this re-scores histories on disk.

## Tool

`reinvent4/tools/validation_cells.py`, launched by `reinvent4/slurm/validation_cells.slurm`
(`research_cpu`, 4 CPU, 16 G, 30 min), both generalised today from `18-`'s hit-only pair:

```
sbatch reinvent4/slurm/validation_cells.slurm spec 429068 429069
```

**The two categories do not share a metric, and that is the point of the spec task.**
Hit is `metric_hit_rate`, a percent of the budget. Spec is `metric_spec_margin_topk_mean`
at k=10 — the mean over the top ten molecules of (docking − antitarget docking). A
molecule that docks superbly against both scores zero. Both come from
`score_phase2.score_run`, the function the Phase 2 leaderboard numbers are computed with,
so this tool defines no score of its own.

Four refusals: a task outside the validation split, a partial validation set, cells that
do not share one seed set, and **any run short of its budget** (new since `18-`;
`metric_hit_rate` divides by the budget, so a short run silently depresses its cell).
The split is read from the **antitarget** — `6nzp_7uyt` → `7uyt` — not the whole task
name, so the guard does not depend on the `6nzp` prefix.

Eleven tests in `reinvent4/tests/test_validation_cells.py`, covering both categories.
Two of them re-score a fixture through `score_phase2.score_run` and demand the cell mean
match; one pins that spec is scored by the margin and not by a hit rate, which is the
failure that would otherwise be silent — a percent and a margin are both just numbers in
a table.

## Results

**Job `442558`**, `validation_cells.slurm spec 429068 429069`, budget 3000, seeds 0–2,
12 configurations × 2 tasks = **24 cells, 72 runs**, 12 shards per task.
Mean top-10 margin (kcal/mol) ± sd over the 3 seeds.

| `sigma` | `batch` | `bucket` | `6nzp_7uyt` | `6nzp_5ut5` | MEAN |
|---|---|---|---|---|---|
| 128 | 32 | 25 | 1.860 ± 0.072 | 2.420 ± 0.207 | 2.140 |
| **128** | **32** | **3000** | **2.010 ± 0.306** | **2.657 ± 0.263** | **2.333** ← frozen |
| 128 | 64 | 25 | 1.943 ± 0.258 | 2.557 ± 0.074 | 2.250 |
| 128 | 64 | 3000 | 1.717 ± 0.064 | 2.837 ± 0.432 | 2.277 |
| 256 | 32 | 25 | 1.917 ± 0.155 | 2.590 ± 0.115 | 2.253 |
| 256 | 32 | 3000 | 1.797 ± 0.107 | 2.520 ± 0.151 | 2.158 |
| 256 | 64 | 25 | 1.820 ± 0.166 | 2.770 ± 0.336 | 2.295 |
| 256 | 64 | 3000 | 1.757 ± 0.177 | 2.543 ± 0.140 | 2.150 |
| 512 | 32 | 25 | 1.833 ± 0.185 | 2.593 ± 0.119 | 2.213 |
| 512 | 32 | 3000 | 1.843 ± 0.148 | 2.507 ± 0.095 | 2.175 |
| 512 | 64 | 25 | 1.933 ± 0.131 | 2.700 ± 0.356 | 2.317 |
| 512 | 64 | 3000 | 1.787 ± 0.081 | 2.647 ± 0.159 | 2.217 |

### The same shape as hit, much less extreme

| task | sd across the 12 configurations | mean sd across the 3 seeds | ratio |
|---|---|---|---|
| `6nzp_7uyt` | 0.085 | 0.154 | **1.8×** |
| `6nzp_5ut5` | 0.117 | 0.204 | **1.7×** |

Seed noise still exceeds the whole grid's spread, so `09-`'s null result holds in the
cells — but at 1.7–1.8× rather than hit's 2.8× to 15.7×. **Spec is a far more
reproducible task than hit**, which is what `08-` observed at Phase 2 and this confirms
across twelve configurations instead of one.

The between-task gap dominates both: `6nzp_7uyt` averages 1.851 and `6nzp_5ut5` 2.612, a
**0.761** separation against configuration spreads of 0.085 and 0.117. Antitarget
difficulty is ~7× anything the hyperparameters do, the same block dominance the hit grid
shows.

The frozen row is again the argmax of the MEAN column (2.333), and again that means
nothing: the gap to second-best (2.317) is **0.016** against `09-`'s 95 % LSD of
**0.2390**, which is the number that made `09-`'s bare-argmax switch rule fire no change.
This table reproduces that gap from the cells.

### Spec validation at the frozen configuration

| Task | Seeds | Mean top-10 margin | sd | min | max |
|---|---|---|---|---|---|
| `6nzp_7uyt` | 3 | **2.010** | 0.306 | 1.790 | 2.360 |
| `6nzp_5ut5` | 3 | **2.657** | 0.263 | 2.420 | 2.940 |
| mean over tasks | | **2.333** | | | |

## The finding I did not go looking for: this is a replicate

These are **not** the spec validation numbers already in `08-`. Job `428511`
(`validate_spec.slurm`, scored `429049`) measured the same two tasks at the same frozen
configuration, the same budget and **the same seeds 0–2**:

| task | job `428511` (`08-`) | the grid's frozen cell (`442558`) | difference |
|---|---|---|---|
| `6nzp_7uyt` | 1.793 ± 0.197 | 2.010 ± 0.306 | **+0.217** |
| `6nzp_5ut5` | 2.553 ± 0.059 | 2.657 ± 0.263 | **+0.104** |
| mean | 2.173 | 2.333 | **+0.160** |

Per seed they do not line up either: `428511`'s `7uyt` seeds gave 2.02, 1.70, 1.66, while
the grid's frozen cell spans 1.790 to 2.360 — its minimum is above `428511`'s two lowest
seeds.

**Same configuration, same seeds, same budget, same tasks, different numbers.** The
differences are inside one seed-sd, so nothing here contradicts anything already
reported, and no published number changes. But it says plainly that **the seed does not
reproduce a spec run**, and that is not something this project had measured.

**What this does not establish.** The two sets of runs came from *different launchers* —
`sweep_array.slurm` for the grid and `validate_spec.slurm` for `428511` — so the
difference is not cleanly attributable to run-to-run noise at fixed seed. It could be
oracle stochasticity, a launcher difference outside the three swept axes, or genuine
non-determinism in generation. Three seeds per arm cannot separate those. It is recorded
as an observation and an open item, not as a diagnosis.

## Cross-check

Generalising the tool could have moved the hit numbers, because scoring changed from
`analyze_sweep.score_history` to `score_phase2.score_run`. **Job `442557`** re-ran the hit
grid through the generalised tool and reproduced **job `442517`'s table cell for cell**,
all 36 cells identical to three decimals, including the frozen row's 6.350 / 1.917 /
24.617. The two functions apply the same `constraints_for` and the same
`metric_hit_rate(max_calls=budget)`, and this confirms it on real data rather than by
reading them side by side.

Suite: **318 passed, 1 skipped, 2 pre-existing `saturn` failures** (job `442556`) —
307 before this work, plus the 11 new tests.

## What this does not establish

- **It is not a selection.** `09-` already decided: no axis is significant, the argmax is
  the frozen row, and `phase2_spec.slurm` is not re-run. This is reporting.
- **It does not change the leaderboard.** The spec row needs the test number, 2.421
  (job `428512`, scored `429060`), which was already complete.
- **Three seeds is thin.** Every spec sd above is over 3 points, against hit's 10. The
  per-cell sds are the least reliable numbers in the table.
- **The 0.016 argmax gap is not evidence of anything**, and neither is the frozen row
  winning in both grids.

## Open items

- [ ] **The same configuration measured twice gives means 0.10–0.22 apart** (jobs
      `428511` vs `429068`/`429069`, same seeds). Cause unestablished — two launchers are
      involved, so it is not a clean replicate. The cheap experiment is to re-run
      `validate_spec.slurm` at the frozen configuration and compare it with itself; that
      isolates the launcher. Until then, no spec margin should be quoted to better than
      ~0.2 kcal/mol.
- [ ] **No per-cell table exists for the lead grid.** `16-`/`17-` cover it under its own
      metric, where every cell is the seed-fallback tie, so a cell table would be 144
      copies of the same number — but that is an argument for not building it, and it
      should be written down as such rather than left implicit.
