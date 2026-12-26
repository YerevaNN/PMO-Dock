# Redoing the 33 cheap truncated cells

**Status:** done — 2026-12-22
**Machine:** `yerevann-cluster` (see `reports/MACHINES.md`)

## Goal

Repair the affordable third of the truncated Mol2Mol lead validation grid: the 33 runs
in `128/64/*` and `512/32/*` that hit the step ceiling instead of spending their 1000-call
budget. Report `34-` priced this at ~22 GPU-hours against 342+ for the other 156; the user
chose to run it.

Success is 36 of 48 arms clean, up from 22, with every remaining dirty arm confined to
the `sigma=128` / `batch_size=32` corner.

## Outcome

**Done and verified.** Job **479206** (array 0-3) COMPLETED on all four shards,
exit 0, **33 of 33 cells at the full 1000-call budget** — 33,000 oracle calls, no shorts.

| shard | cells | wall | MaxRSS (of 24 G) |
|---|---|---|---|
| 479206_0 | 9 | 4:34:22 | 19.5 GiB |
| 479206_1 | 8 | 4:13:45 | 14.8 GiB |
| 479206_2 | 8 | 4:02:54 | 15.0 GiB |
| 479206_3 | 8 | 2:37:44 | 16.7 GiB |

**15.5 GPU-hours total, against the ~22 estimated in `34-`.** Peak memory came in at
19.5 GiB, which matches the 21 GiB worst case the `--mem=24G` reservation was sized from
almost exactly — that reservation is right, not generous.

**The grid reached exactly what the repair was for** (job 479706, over all four roots —
924 runs):

```
CLEAN (all 18 cells have a full-budget run): 36 of 48
dirty arms in the sigma=128 / batch=32 corner: 12
dirty arms ANYWHERE ELSE:                      0
total cells with a full-budget run: 735 of 864
```

Up from 22 clean arms, and every remaining dirty arm is confined to one corner of the
design — a limitation that now reads as one sentence instead of scattering across 26
arms. The 129 cells still without a full-budget run are all `128/32`.

The per-arm **ranking** has still not been recomputed over the new root; only coverage
has.

Calibrating the three cost models against this outcome turned up a correction to `34-`'s
infeasibility conclusion. That is `36-`.

## The ceiling was the cause, and the manifest shows it

`max_steps = ceil(budget / batch_size) * SEEDED_MAX_STEPS_SLACK` with the slack at 200:
**3200 steps at batch 64, 6400 at batch 32** (`reinvent4/runner_common.py:157`).

Job 479196 extracted each truncated cell's stopping point. The distribution is not
suggestive, it is flat against the wall:

| arm family | cells | `done_steps` range | ceiling |
|---|---|---|---|
| `128/64/*` | 26 | 1,937 – 3,199 (24 of 26 above 3,086) | **3,200** |
| `512/32/*` | 7 | 5,065 – 6,398 | **6,400** |

The one outlier, `128/64/100/0.8/25` parp1 m1 s0 at 1,937 steps, is the only cell in the
33 that stopped for any other reason.

This is why the originating array tasks read `FAILED` with `ExitCode 1:0` in `sacct`: the
runner's budget guard (`reinvent_lead_runner.py:415`) counted the rows, complained, and
exited 1. **The guard worked. The ceiling was the defect.**

## What was built

### `--max_steps_slack` (`reinvent4/reinvent_lead_runner.py`)

An opt-in override of the ceiling, defaulting to the existing per-generator choice. The
re-run uses **3000**, giving 96,000 steps at batch 32 and 48,000 at batch 64 — past the
worst extrapolated requirement in the manifest (23,786) by 2x even on the batch-64 side.
Walltime is then the binding guard, which is the arrangement `SEEDED_MAX_STEPS_SLACK`'s
own docstring describes as intended.

**Why this does not break comparability with the 702 runs that finished first time.** A
run that reaches 1000 oracle calls is budget-limited; a ceiling it never touched cannot
have changed its result. The ceiling only ever mattered to the runs it stopped. Pinned in
`test_max_steps_slack_override_lifts_the_ceiling_and_nothing_else`, which diffs the two
configs leaf by leaf and asserts that `stage[-1].max_steps` is the *only* non-path
difference — a key-level check would have had to wave `scoring`, `parameters` and `stage`
through wholesale, taking a changed budget or similarity threshold with them.

### `reinvent4/slurm/lead_rerun_truncated.slurm`

A manifest-driven launcher, not a range of grid indices. The 33 cells are sparse — they
sit in 14 of the 48 arms — so re-running whole arms through `lead_sweep_array.slurm` would
be **252 runs to repair 33**, almost all of them runs that already spent their budget.

| Decision | Why |
|---|---|
| One runner invocation per cell | `--search_range i i+1` plus a single target/mol/seed is the only way to address one cell; the existing launcher takes a cross product. |
| Each invocation gets its own `OUT_DIR` | `get_log_dir()` allocates `exp-N` by scanning for the first free name (`benchmark/experiment_utils.py:16`) — a check-then-create with no lock. Nine concurrent invocations sharing one `OUT_DIR` would race for the same directory. |
| 4 shards, 9 concurrent each | VRAM caps Mol2Mol at 9 per 40 GB A100 (1809 MiB measured, job 500292). 4x9 covers all 33 in **one wave**; the 2-shard plan in `34-` assumed 18 per shard and would have run two waves, doubling the wall clock for the same GPU-hours. |
| Strided assignment over a cost-sorted manifest | The four cells needing >13,000 steps land in four different shards instead of queueing behind each other. |
| `--time=36:00:00` | Job 475080 put the slowest cheap cell at 11.9 h (power law) and 29.5 h (log model). The two models fit the observed tails almost identically — median R² 0.9807 vs 0.9830 — so the larger figure is not dismissible. `research` MaxTime is 5-01:00:00. |

The shared split guard is sourced, not forked. It takes a cross product, so it is handed
the **union** of the shard's targets and molecules — a superset of the pairs actually run,
so a superset that passes proves the shard passes.

### `reinvent4/lead/rerun_truncated_cells.tsv`

The 33 cells, sorted by extrapolated cost descending. `grid_idx` indexes
`expand_hparams()`, which is what `--search_range` resolves against. It is **not** the
`exp-N` in the old run's path — that is a per-date counter — so the arm was recovered from
each old run's `config.json`.

### `reinvent4/tests/test_lead_rerun_manifest.py`

The manifest names arms by index, and nothing at run time checks that index 30 really is
`512/32/99999/0.8/25`. Get it wrong and the job runs happily, spends its budget, writes a
plausible tree — and repairs a cell nobody asked about while leaving the truncated one
truncated. Seven tests pin it: index-to-arm against the same expansion the runner uses,
every pair a lead validation task, no duplicates, the starved corner excluded, the new
ceiling clearing every cell's requirement, the shards partitioning the manifest (by running
the launcher's own `awk` pipeline, not a Python re-implementation), and the sort order the
stride depends on.

## Verification before submitting

| Job | What | Result |
|---|---|---|
| 479196 | Build the manifest; map 33 cells to grid indices | COMPLETED 36 s |
| 479201 | Test suite, first attempt | 3 failed — one mine, two pre-existing |
| 479203 | Test suite after fixing the leaf-diff assertion | **158 passed**, 2 pre-existing failures |
| 479204 | Smoke run: 3 cells, budget 20, 1 h | COMPLETED 44 s, all 3 spent budget |
| **479206** | **The re-run: 4 shards, 33 cells, budget 1000** | **RUNNING** |

The smoke run is the load-bearing check, because it tests the index mapping against the
*real runner* rather than against the test's own copy of `expand_hparams`:

```
cell idx13-parp1-m1-s2 (128/64/100/0.8/1000) exit=0
cell idx30-5ht1b-m0-s2 (512/32/99999/0.8/25) exit=0
cell idx13-5ht1b-m0-s0 (128/64/100/0.8/1000) exit=0
```

and the configs it wrote carry the arms the manifest claims, with `budget` 20/20 spent,
`sim_thr` 0.6, the `.m2m_high` prior and `reward_type` geam all unchanged.

The two remaining test failures are pre-existing and untouched by this work:
`test_no_launcher_hardcodes_a_non_paper_seed_list` (`genetic_chemllama/run_genetic_*.slurm`
and `reinvent4/slurm/lead_pilot_reinvent.slurm`) and
`test_no_slurm_script_comments_inside_a_line_continuation` (`saturn/run_saturn_hit.slurm:30`).
The new launcher triggers neither — it passes `--seeds "$seed"` from a variable.

## Job 479206

| | |
|---|---|
| Submitted | 2026-12-22 |
| Array | 0-3, 9/8/8/8 cells |
| Partition | `research`, nodes gpu03 / gpu05 (x2) / gpu06 — no queue |
| Per shard | 1 GPU, 32 CPUs, 24 G, 36 h |
| Budget | 1000 oracle calls per cell, 33,000 total |
| Ceiling | `--max_steps_slack 3000` |
| Output | `/mnt/weka/gsimonyan/results/sweeps/lead-mol2mol-rerun-479206/` |
| Logs | `/mnt/weka/gsimonyan/results/slurm_logs/rv4_lead_rerun/479206_*.{out,err}` |

A non-zero shard exit means at least one cell **still** did not spend its budget. That
would mean the discovery curves under-predicted, and the per-cell log names which.

## What this does not fix

- **The 156 `128/32/*` runs are untouched**, by design. They are reported as
  measured-infeasible at this budget, not as a gap (`34-`).
- **The grid's `sigma` and `batch_size` marginals stay confounded** until this lands and
  is re-scored. The F table (job 462976) and the `28-` marginals are affected.
- **Nothing is re-scored yet.** The arm ranking in `33-` — where the frozen
  `512/32/99999/1.0/1000` ranks 1st on all 891 runs and 3rd on full-budget runs only —
  must be recomputed once 479206 lands.

## Open items

- [x] ~~Verify 479206: 33 of 33 cells at 1000 calls, 0 short.~~ **Done** — all four
      shards exit 0, 33 of 33 at budget.
- [x] ~~Re-run the coverage audit over the new root; confirm 36 of 48 clean arms.~~
      **Done** (job 479706): 36 of 48 clean, 0 dirty outside the corner, 735 of 864 cells.
      Verbatim in `35-clean-arms-479706.txt`.
- [ ] **Re-rank the arms over the new root.** Coverage is confirmed; the per-arm means
      and the frozen-config check are not.
- [ ] Re-check whether the frozen config still stands once `512/32/*` is clean — the
      survivorship argument in `33-` was about `128/32`, but four `512/32` arms were dirty
      too.
- [ ] The coverage/manifest scripts still live in `/mnt/weka/gsimonyan/scratch/`, not in
      `reinvent4/tools/`.
