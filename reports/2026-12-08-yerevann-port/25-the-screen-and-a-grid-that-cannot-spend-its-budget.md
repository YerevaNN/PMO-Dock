# The Mol2Mol screen: a 3.2x cost spread, and arms that cannot spend their budget

**Machine:** `yerevann-cluster` (see `reports/MACHINES.md`)
**Date:** 2026-12-16
**Jobs:** 451748 (screen, both shards landed), 452258 (boundary probe, PENDING)

Sizing and queue background is in `24-sizing-the-mol2mol-grid-and-the-queue.md`. This
file is what the screen actually returned. It changes the grid, not just its walltime.

## The queue estimate was wrong by two orders of magnitude

| | |
|---|---|
| Submitted | 2026-12-16T13:01:39 |
| SLURM's priority-order estimate | 2026-12-29T04:45 |
| Actually started | 2026-12-16T15:24:15 — a **2 h 22 m** wait |

Backfill placed both shards on a cluster that was 71/71 GPUs allocated when `24-` was
written. The time limit had been cut 4 h -> 3 h shortly before the start; the two events
are close together but causation is **not** established — SLURM does not log why backfill
chose a job. What is established is that the 2026-12-29 figure is a priority-order
estimate and should not be quoted as a forecast. `24-`'s "first week of 2027" branch is
withdrawn.

## What the two arms cost

Both shards: 1 combination x 6 validation tasks x 1 seed = 6 runs, budget 1000,
**6 workers** on 32 CPUs and one H100.

| Shard | Combination | Wall | Calls on disk | Runs at full budget | s/call |
|---|---|---|---|---|---|
| `451748_23` | `sigma=128 batch=64 dist=99999 temp=1.2 bucket=1000` | 4,434 s (1 h 14 m) | 6,000 | **6 / 6** | **0.7390** |
| `451748_0` | `sigma=128 batch=32 dist=100 temp=0.8 bucket=25` | 10,820 s (3 h 00 m, TIMEOUT) | 4,624 | **2 / 6** | **2.3400** |

**3.2x between the two arms**, consistent in direction with the 3.0x seen in job 426164.
These rates are at 6 workers; the real grid runs 18 runs per shard and so 9 workers
(VRAM cap), which should be faster per call — treat both figures as upper bounds.

### The index -> configuration mapping is now verified

`24-` derived it from `extract_hparam_combinations` and `itertools.product` and flagged
it unverified. Both ends are now confirmed against the `config.json` the runner wrote:

```
index = 24*sigma + 12*batch + 6*dist + 2*temp + bucket    (each term a 0-based position)
  index 0  -> sigma 128, batch 32, dist 100,   temp 0.8, bucket 25     CONFIRMED
  index 23 -> sigma 128, batch 64, dist 99999, temp 1.2, bucket 1000   CONFIRMED
```

## The finding that matters: the tight arm cannot spend its budget

`451748_0` did not merely run slowly. Its runs, matched to their histories by write time:

| Task | Calls | Ended on |
|---|---|---|
| `parp1` mol 0 | 1000 | budget |
| `fa7` mol 1 | 1000 | budget |
| `5ht1b` mol 0 | 817 | **`max_steps` = 6400** |
| `parp1` mol 1 | 568 | **`max_steps` = 6400** |
| `5ht1b` mol 1 | 430 | **`max_steps` = 6400** |
| `fa7` mol 0 | 809 | killed by the 3 h wall at 18:24:35 |

**Three of six tasks terminated on `max_steps`, not on walltime.** More hours would not
help them; they had already stopped. A fourth was still short when the wall hit.

The step bound is `ceil(budget / batch_size) * SEEDED_MAX_STEPS_SLACK`
(`reinvent4/runner_common.py:36`), confirmed in both configs: **6400** at `batch=32`,
**3200** at `batch=64`. Note the product is constant — 204,800 molecules sampled either
way — so `batch_size` is *not* the discriminator. At index 0 those 204,800 samples
yielded 430–817 unique scored molecules, i.e. **0.2–0.4 % of what was sampled was new**.
At index 23 the same sample budget reached 1000 for all six tasks.

So the axes that narrow sampling — `temperature=0.8` and `distance_threshold=100` — can
make a configuration *infeasible at this benchmark's budget*, not just expensive. A run
that stops at 430 of 1000 calls is scored over fewer calls and `check_budget_spent`
rejects it, correctly: its metric is not comparable with a full run's.

This is the same failure as job 426164's two short runs and the `05-` warm-up defect's
cousin, and it is the reason a screen precedes the grid.

### What is not yet known

Index 0 holds `temp=0.8` **and** `dist=100` together, so the screen cannot say which one
is responsible, or whether `temp=1.0` is safe. Job **452258** probes exactly that, one
factor at a time against index 0:

| Array index | Combination | Isolates |
|---|---|---|
| 2 | `sigma=128 batch=32 dist=100 temp=1.0 bucket=25` | temperature (1.0 vs 0.8) |
| 6 | `sigma=128 batch=32 dist=99999 temp=0.8 bucket=25` | distance threshold (off vs 100) |

Submitted `COMBOS_PER_TASK=1 SEEDS=0 --array=2,6 --time=04:30:00`. 4.5 h so that
`max_steps` binds before the wall does — the point is to observe each run's natural end,
which the 3 h limit denied one run of `451748_0`.

### What it means for the 48-combination grid

16 of 48 arms carry `temperature=0.8`; 24 carry `distance_threshold=100`; 8 carry both,
as index 0 does. If low temperature is the driver, **up to a third of the grid would
produce runs that cannot be scored**, and 864k oracle calls would buy a third of nothing.
The boundary probe decides whether the grid runs as 48 combinations, or as 32 with
`temperature=0.8` dropped (576 runs), or something between. **The full grid has not been
submitted and should not be until 452258 lands.**

## The seed repair, verified against the real oracle

First real-oracle exercise of `reinvent4/m2m_seed.py` (see `23-`). Every run wrote its
`m2m_seed.json`, and `seed.smi` holds the repaired string:

| Task | Disposition | Missing token | Tanimoto to the real lead |
|---|---|---|---|
| `5ht1b` mol 0 | `neutralised` | `[N@H+]` | 0.8472 |
| `5ht1b` mol 1 | `neutralised` | `[NH2+]` | 0.6571 |
| `parp1` 0/1, `fa7` 0/1 | `as-is` | — | 1.0000 |

At index 23 **all six runs including both `5ht1b` tasks spent the full 1000 calls**. Those
two tasks have never before completed a Mol2Mol lead run on this benchmark; until
2026-12-16 their seeds were silently truncated. The repair works end to end.

That `5ht1b` mol 1's substitute sits at 0.6571 against the task's own 0.6 floor remains
an open item from `23-`; it is unchanged by this run.

## Corrections to earlier files

- `24-` gave a completion branch of "first week of 2027" from SLURM's estimate.
  **Withdrawn 2026-12-16**: the screen waited 2 h 22 m, not 13 days.
- `reinvent4/slurm/lead_sweep_array.slurm` header claimed `%4` was "FORCED ... against
  the QOS cap of 128" CPUs. **Corrected 2026-12-16**: the `researcher` QOS has no
  per-user CPU cap (`MaxTRESPU=gres/gpu=14`, `MaxTRESPJ=cpu=896,gres/gpu=32`). The
  binding limit is 14 GPUs, so up to 14 single-GPU shards may run abreast and `%7` is
  legal. The stale comment would have under-sized every future array.

## Open items

- [ ] 452258 has not started. Until it does, the grid's shape is undecided.
- [ ] `fa7` mol 0 at index 0 was killed at 809/1000 by the 3 h limit I set. Whether it
      would have reached 1000 is unknown; the cut cost exactly this one run.
- [ ] The 6-worker rates here are upper bounds for the 9-worker grid. No 9-worker
      Mol2Mol measurement exists on this machine after the seed repair.
- [ ] If arms that cannot spend their budget are kept in the grid, `select_lead_config.py`
      has no rule for them — it would compare incomparable metrics. Decide before scoring.

---

## Boundary probe 1 (job 452258): neither single factor was the cause

**Added 2026-12-16.** Both shards backfilled 3.5 minutes after submission and ran to
their natural end — 2 h 54 m and 3 h 04 m against a 4.5 h limit, so `max_steps` bound,
not the wall. That was the point of the longer limit, and it worked.

Four arms are now measured, all at 6 workers on 32 CPUs, 1 seed, budget 1000:

| Job / index | `batch` | `dist` | `temp` | `bucket` | Runs at full budget | Calls | s/call |
|---|---|---|---|---|---|---|---|
| `451748_0` (0) | 32 | 100 | 0.8 | 25 | 2 / 6 | 4,624 | 2.3400 |
| `452258_2` (2) | 32 | 100 | **1.0** | 25 | **2 / 6** | 5,068 | 1.7363 |
| `452258_6` (6) | 32 | **99999** | 0.8 | 25 | **1 / 6** | 4,189 | 1.8355 |
| `451748_23` (23) | **64** | **99999** | **1.2** | **1000** | **6 / 6** | 6,000 | 0.7390 |

Per-run calls, the two new arms:

| Task | index 2 (`temp=1.0`) | index 6 (threshold off) |
|---|---|---|
| `parp1` mol 0 | **1000** | **1000** |
| `parp1` mol 1 | 613 | 479 |
| `fa7` mol 0 | 957 | 904 |
| `fa7` mol 1 | **1000** | 879 |
| `5ht1b` mol 0 | 785 | 519 |
| `5ht1b` mol 1 | 713 | 408 |

**Neither relaxation rescued the arm.** Raising `temperature` 0.8 -> 1.0 left it at 2 of 6;
switching `distance_threshold` off left it at 1 of 6 — nominally *worse*, though with one
seed per task a one-run difference carries no weight and should not be read as an effect.
What does carry weight is the pattern: every arm with `batch_size=32` and
`bucket_size=25` completes only 1–2 of its 6 tasks, whatever `temperature` and
`distance_threshold` do.

So my reading in the section above — that `temperature=0.8` and `distance_threshold=100`
are the culprits — is **wrong, and withdrawn**. Those two axes are close to irrelevant
here.

### What the four arms actually separate on

Index 23, the only arm that completed, differs from index 0 in three ways at once. Two
have now been excluded. The remaining two are `batch_size` and `bucket_size`, and there
is a mechanism for each:

- **`bucket_size=25`.** The diversity filter is `IdenticalMurckoScaffold`, and Mol2Mol
  analogues overwhelmingly keep the seed's scaffold. Once 25 molecules in that scaffold
  are scored the bucket is full and their reward is zeroed, so the agent is trained on a
  flat signal and collapses onto duplicates. This is exactly the failure the
  `bucket_size` axis was put in the grid to test (`22-`); it may have answered itself.
- **`batch_size=32`.** `max_steps` is `ceil(budget/batch) * 200`, so batch 32 means
  **6400** gradient updates against batch 64's **3200** — twice as many chances to
  collapse — while `unique_sequences: true` dedupes within a batch, so a larger batch
  yields more distinct molecules per step.

Both failing factors would be confounded in any arm that varies them together, which is
why the next probe varies them one at a time against index 0.

### Boundary probe 2 (job 452799), submitted 2026-12-16

| Array index | Combination | Isolates |
|---|---|---|
| 1 | `batch=32 dist=100 temp=0.8 bucket=1000` | `bucket_size` (1000 vs 25) |
| 12 | `batch=64 dist=100 temp=0.8 bucket=25` | `batch_size` (64 vs 32) |

`COMBOS_PER_TASK=1 SEEDS=0 --array=1,12 --time=04:30:00`. Together with index 0 these
complete the single-factor decomposition of index 0 -> index 23.

What each outcome implies for the grid:

| Result | Reading | Grid |
|---|---|---|
| index 1 full, index 12 not | `bucket_size=25` is the lever | drop `bucket=25`: 24 combinations, 432 runs |
| index 12 full, index 1 not | `batch_size=32` is the lever | drop `batch=32`: 24 combinations, 432 runs |
| both full | either suffices | keep both axes, expect the `32`+`25` corner to fail |
| neither full | the factors must be relaxed together | the feasible region is small; the grid needs rethinking |

### A caveat that applies to all of this

Every arm here is **one seed per task**. These probes establish whether a configuration
can reach the budget at all, which is a coarse yes/no and robust to seed noise at the
observed magnitudes (1–2 of 6 against 6 of 6). They establish nothing about the
configurations' *scores*, and a one-run difference between arms is noise.

## Boundary probe 2 (job 452799): `batch_size` is the lever

**Date:** 2026-12-17 — **Jobs:** 452799 (`rv4_lead_m2m_bound2`, `--array=1,12`,
`COMBOS_PER_TASK=1 SEEDS=0`, 32 CPUs, 24 G, 4:30:00, partition `research`)

Two shards, each a single-factor change away from index 0:

- **index 1** = sigma 128 / batch **32** / dist 100 / temp 0.8 / bucket **1000** —
  isolates `bucket_size`.
- **index 12** = sigma 128 / batch **64** / dist 100 / temp 0.8 / bucket 25 —
  isolates `batch_size`.

Both mappings verified against the written `config.json` (`max_steps` 6400 at batch 32,
3200 at batch 64), as for indices 0 and 23.

Neither shard hit the wall: 452799_1 ran 02:38:10 and 452799_12 ran 01:15:46 against a
4:30 limit. Both exited 1 on the budget guard, which is the intended signal, not a crash.

### Per-run oracle calls (budget 1000 each)

| Task | index 1 (bucket 1000) | index 12 (batch 64) |
|---|---|---|
| parp1 mol 0 | **1000** | **1000** |
| parp1 mol 1 | 530 | 814 |
| fa7 mol 0 | 945 | **1000** |
| fa7 mol 1 | **1000** | **1000** |
| 5ht1b mol 0 | 539 | **1000** |
| 5ht1b mol 1 | 452 | **1000** |
| **full / 6** | **2 / 6** | **5 / 6** |
| total calls | 4,466 | 5,814 |
| wall | 9,488 s | 4,543 s |
| s/call (vs intended 6,000) | 1.5813 | 0.7572 |

### All six arms measured so far

Every arm: 6 validation tasks, 1 seed, budget 1000, 6 workers, 32 CPUs, sigma 128.

| Job | index | batch | dist | temp | bucket | full / 6 | calls | s/call |
|---|---|---|---|---|---|---|---|---|
| 451748_0 | 0 | 32 | 100 | 0.8 | 25 | 2 / 6 | 4,624 | 2.3400 |
| 452799_1 | 1 | 32 | 100 | 0.8 | **1000** | 2 / 6 | 4,466 | 1.5813 |
| 452258_2 | 2 | 32 | 100 | **1.0** | 25 | 2 / 6 | 5,068 | 1.7363 |
| 452258_6 | 6 | 32 | **99999** | 0.8 | 25 | 1 / 6 | 4,189 | 1.8355 |
| 452799_12 | 12 | **64** | 100 | 0.8 | 25 | **5 / 6** | 5,814 | 0.7572 |
| 451748_23 | 23 | **64** | 99999 | 1.2 | 1000 | **6 / 6** | 6,000 | 0.7390 |

The split is clean and falls on one axis. **Every `batch_size=32` arm completes 1–2 of
its 6 tasks; both `batch_size=64` arms complete 5–6.** `temperature`,
`distance_threshold` and `bucket_size` each moved the count by at most one run — noise at
one seed — while `batch_size` moved it from 2 to 5.

So `bucket_size` is **not** the lever either. The second hypothesis in the section above
is withdrawn alongside the first: it predicted index 1 would reach budget, and index 1
came in at 2 of 6, the same as index 0.

### Why `batch_size` and not the others

`max_steps = ceil(budget / batch_size) * SEEDED_MAX_STEPS_SLACK`
(`reinvent4/runner_common.py:36`, slack 200) gives 6400 steps at batch 32 and 3200 at
batch 64. The *sampling* budget is identical either way — 6400 x 32 = 3200 x 64 =
204,800 molecules — which is why I set `batch_size` aside in the first place. That was
the error: the product being constant says nothing about the number of **gradient
updates**, and batch 32 takes twice as many of them over the same molecules. Twice the
total parameter movement at a fixed sigma means the agent collapses onto a narrow region
roughly twice as fast, measured in molecules sampled; once collapsed it re-proposes
molecules the oracle has already scored, those are deduplicated, and the oracle-call
counter stops advancing while `max_steps` keeps counting down.

The wall figures support that reading directly. Time per gradient step is almost
identical across the two batch sizes — index 1: 9,488 s / 6400 steps = **1.48 s/step**;
index 12: 4,543 s / 3200 steps = **1.42 s/step**. The shards are step-bound, not
oracle-bound, and batch 32 simply has twice as many steps to get through.

### What this costs the grid

24 of the 48 combinations carry `batch_size=32`. On this evidence they cannot spend the
benchmark's budget, and a metric computed over 450–950 calls is not comparable with one
computed over 1000. Running them would also be the expensive half: a batch-32 shard
takes ~2.1x the wall of a batch-64 shard (9,488 s vs 4,543 s) to produce the numbers
that cannot be used.

## The grid as submitted (job 453185)

**Date:** 2026-12-17 — **Job:** 453185 (`rv4_lead_m2m_grid`), PENDING at the time of
writing.

```
COMBOS_PER_TASK=1 sbatch --array=12-23,36-47%7 --mem=48G \
  --job-name=rv4_lead_m2m_grid reinvent4/slurm/lead_sweep_array.slurm
```

- **`--array=12-23,36-47`** is exactly the 24 `batch_size=64` combinations, and they
  happen to form two contiguous blocks under `index = 24*sigma + 12*batch + 6*dist +
  2*temp + bucket`: 12–23 is sigma 128, 36–47 is sigma 512. The remaining axes are fully
  crossed — sigma (2) x distance_threshold (2) x temperature (3) x bucket_size (2) = 24.
- **`COMBOS_PER_TASK=1`** with the default `SEEDS="0 1 2"` puts 1 combination x 6
  validation tasks x 3 seeds = **18 runs** in each shard. 24 shards x 18 = **432 runs x
  1000 calls = 432,000 calls**.
- **`%7`** holds 7 concurrent GPUs against the `researcher` QOS cap of
  `gres/gpu=14`, leaving headroom for a second array and for other users.
- **`--mem=48G` overrides the script's 24 G**, which is sized for the 6 workers a
  1-seed shard uses. 18 runs raises `max_workers` to the VRAM cap of 9, and 9 workers
  measured **MaxRSS 36.2 G** on job 426164_1 (24.4 G on 426164_11). 24 G would have
  OOMed. This is the second time the 6-worker default has been carried into a 9-worker
  shape; it is worth making the script derive `--mem` from `WANT_WORKERS` instead.
- **`--time` left at the script's 7:00:00.** Worst case is a shard where all 18 runs
  exhaust `max_steps`: 18 x 3200 = 57,600 steps, and the measured aggregate step rate at
  6 workers is 4.05 steps/s (index 1: 6 runs x 6400 steps in 9,488 s), which at 9 workers
  will not be lower. That is 14,222 s = **3.95 h**, a 1.8x margin. The ordinary case is
  18,000 calls at the measured 1.28–1.35 calls/s = **3.7–3.9 h**.
- **Partition `research`**, from the script's `#SBATCH` line, not overridden.

### What is deliberately NOT in this submission

The 24 `batch_size=32` combinations. They are excluded on the measurement above, not on
a guess — but excluding them is a change to the grid as specified, and there are three
defensible answers rather than one:

1. **Drop them** (what 453185 does). The grid then tests 4 axes instead of 5, and
   "`batch_size=32` is infeasible for Mol2Mol at budget 1000" is reported as a result.
2. **Run them anyway**, at ~2.1x the per-shard wall, and report their metrics as
   not comparable. 216 extra runs for a number that cannot enter the selection.
3. **Raise `SEEDED_MAX_STEPS_SLACK`** so they can reach budget. This buys comparability
   by letting a run sample far beyond 204,800 molecules for its 1,000 unique ones, which
   changes what the benchmark's budget means. It would also invalidate comparison with
   every hit and spec number already produced at slack 200.

This is a scope question, not a technical one, and it is the user's call. 453185 covers
the half that is unambiguously worth running either way, so nothing is blocked on the
answer.

## Open items (updated 2026-12-16)

- [x] ~~452799 has not started~~ — landed 2026-12-17. `batch_size` is the lever;
      the grid's batch=64 half is submitted as job 453185.
- [x] ~~452258 has not started~~ — landed; neither `temperature` nor
      `distance_threshold` explains the budget failure.
- [x] ~~If the lever is `bucket_size`, it becomes a feasibility switch~~ — it is not
      the lever. `batch_size` is, and it is `batch_size` that has become a feasibility
      switch rather than a tuning axis. That is a result about Mol2Mol on this
      benchmark and is written up above.
- [ ] Raising `SEEDED_MAX_STEPS_SLACK` would let the failing arms reach budget, at the
      cost of runs sampling far more than 200,000 molecules for 1,000 unique ones. Not
      done, and not obviously right: the paper's budget is in oracle calls, and the slack
      exists to stop exactly this runaway. Decide explicitly rather than by default.
- [ ] **The `batch_size=32` half of the grid is unrun and its fate undecided** — drop,
      run as non-comparable, or raise the slack. See "What is deliberately NOT in this
      submission" above. 453185 does not depend on the answer.
- [ ] 453185 has not started. No grid numbers exist yet.
- [ ] `sigma=512` has never been measured at any batch size. Shards 36–47 of 453185 are
      the first. If they cannot spend their budget either, the feasible region is 12
      combinations, not 24, and that is worth knowing before the test split is touched.
- [ ] `lead_sweep_array.slurm` hardcodes `--mem=24G`, sized for 6 workers, while
      `MAX_WORKERS` scales to 9. Two submissions have now needed a manual override.
      Derive the memory request from `WANT_WORKERS`, with a test.
- [ ] The 3-axis `config_key` / `arm_of` / `AXIS_NAMES` limitation is now load-bearing:
      453185 varies 4 axes, and `analyze_lead_screen.py:52` / `select_lead_config.py:62`
      read only (sigma, batch_size, bucket_size). With `batch_size` constant at 64 the key
      has 2 x 1 x 2 = **4** distinct values, so the 24 combinations pool into 4 arms of 6,
      each silently averaging over `distance_threshold` x `temperature`. This must be
      fixed before 453185 is analysed.
