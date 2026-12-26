# What re-running the truncated Mol2Mol cells would cost

**Machine:** `yerevann-cluster` (see `reports/MACHINES.md`)
**Date:** 2026-12-21
**Asked:** before committing GPU time to the 162 truncated validation cells found in
`33-`, measure whether a higher step ceiling could reach budget at all, and what it
would cost.


> **Correction, 2026-12-22.** The conclusion below that the `128/32` corner is "measured
> to be infeasible" does not survive calibration. Job 479206 ran the 33 cheap cells this
> report priced, and jobs 479665 / 479668 scored the predictions against what happened:
> the log model is refuted, the power law's per-cell error reaches 16x, and the
> extrapolation's premise — that a truncated run's saturation is a property of the cell —
> is wrong, because replicates at an identical seed differ by up to 14x. The ORDERING in
> this report stands; the 10,523 GPU-hour figure and "not submittable" do not. See `36-`.

## Short answer

**Split the problem in two. One half is cheap and worth doing; the other half cannot be
bought at any sane price, and its failure is itself a result.**

| tier | runs | GPU-hours | verdict |
|---|---|---|---|
| `128/64/*` and `512/32/*` | 33 | **10–52** | **Affordable under every model.** Worth running. |
| `128/32/*` | 156 | **342 – 10,523 – astronomical** | **Not affordable.** The spread between models is itself the finding. |

## How it was measured

Each run leaves a `summary_1.csv` with a `step` column. Its count of unique
`SMILES_state == 1` rows equals the run's oracle calls **exactly** — verified on a
truncated run at 469 = 469 — so that file gives each run's *discovery curve*: distinct
scored molecules as a function of step. All 189 truncated runs had a usable curve; none
was missing or too short to fit.

| job | what | elapsed |
|---|---|---|
| 475075 | discovery curves for all 189 truncated runs, three extrapolations each | 1 m 42 s |
| 475080 | hours per run, and shard wall clock as the *slowest run in the shard* | 39 s |
| 475083 | both tiers priced under all three models | 38 s |

Verbatim: `34-discovery-curves-475075.txt`, `34-shard-costing-475080.txt`,
`34-three-models-475083.txt`. Read-only; nothing was re-run.

## Discovery saturates hard

Fitting the tail half of each curve:

```
  power law  n = a*t^b : median R^2 0.9807
  log model  n = a*ln t: median R^2 0.9830
  median power-law exponent b = 0.283
```

**b = 0.283 is the number that matters.** Discovery goes as step^0.283, so **doubling the
molecules found needs about 11.6× the steps**. Over each run's final quarter of steps the
marginal rate is a median of **48.8 new molecules per 1000 steps** — a run sitting at 600
calls needs 400 more, and at that rate alone that is 8,200 further steps, with the rate
still decaying underneath.

**The two models fit almost identically and extrapolate nowhere near each other.** R²
0.9807 against 0.9830 in-sample; at the median, 16,653 steps against 82,296. That gap is
not noise to be averaged away — it is the honest statement that *these curves do not
determine where they end*. Everything below is therefore priced under all three.

## The cost, priced three ways

A shard is 18 runs sharing one GPU, so **a shard's wall clock is its slowest run**, not
its median. The median-based figure understates this badly given the tail.

### `128/64/*` and `512/32/*` — 33 runs, 2 shards

| model | median run | longest run | GPU-hours | shards ≤ 10 h |
|---|---|---|---|---|
| linear (optimistic) | 3.0 h | 5.2 h | **10** | 2 of 2 |
| power law | 3.0 h | 11.9 h | **22** | 1 of 2 |
| log model | 3.8 h | 29.5 h | **52** | 0 of 2 |

Affordable under all three. The longest run is 29.5 h in the worst case, well inside
`research`'s 5-day limit. **A 36 h walltime covers every model.**

### `128/32/*` — 156 runs, 9 shards

| model | median run | longest run | GPU-hours | shards ≤ 10 h |
|---|---|---|---|---|
| linear (optimistic) | 9.8 h | 64.6 h | **342** | 0 of 9 |
| power law | 18.6 h | 4,687 h | **10,523** | 0 of 9 |
| log model | 129.6 h | 2.2 × 10^16 h | — | 0 of 9 |

**Not one shard fits a 10 h walltime under any model**, and the optimistic median run is
already 9.8 h. `research`'s `MaxTime` is 5 d 1 h (121 h), so the power law's longest runs
are not merely expensive, they are **impossible to submit**.

The ordering is robust even though the magnitudes are not:

| model | `128/32` median | everything else | ratio |
|---|---|---|---|
| linear (optimistic) | 9.8 h | 3.0 h | ×3 |
| power law | 18.6 h | 3.0 h | ×6 |
| log model | 129.6 h | 3.8 h | ×34 |

## The reframe: this is a result, not a gap

`128/32` is not under-measured. It is **measured to be infeasible at this budget**. At
`sigma=128` with `batch_size=32`, Mol2Mol exhausts the reachable neighbourhood of the
seed before finding 1000 distinct molecules: ~205,000 generated for a few hundred new
ones, a duplicate rate above 99.5 %, discovery going as step^0.283.

That is a finding about the method under the benchmark's budget, and it should be
reported as one rather than left as an empty cell. It also means the arms were never
competing on equal terms, and no amount of compute makes them.

## Recommendation

1. **Run the 33 cheap ones.** 2 shards, 36 h walltime, ~22 GPU-hours expected. This
   takes the grid from 22 clean arms to **36 of 48**, and leaves every remaining dirty
   arm inside one corner of the design — a limitation that can be stated in one line
   instead of scattered across 26 arms.
2. **Do not re-run `128/32`.** Report it as infeasible, with the curve exponent as the
   evidence.
3. **If the corner must be settled empirically, pilot it first.** One cell of the worst
   arm (`128/32/99999/0.8/25`), ceiling raised to 100,000, capped at 24 h, is **24
   GPU-hours** and discriminates the three models outright — the linear model predicts it
   finishes, the power law predicts it reaches roughly 700 calls, the log model predicts
   far less. Cheaper than being wrong about 342 GPU-hours, let alone 10,523.

## Caveats

- The hour figures scale each run's measured steps/hour, taken from file mtimes
  (`config.json` → `summary_1.csv`) under 18 workers sharing a GPU. That is the right
  basis for a re-run under the same packing, but it is **wall clock under contention**,
  not isolated throughput.
- The extrapolations are fitted to the tail half of each curve. They are **not
  predictions with error bars**; the model spread above is the uncertainty, and it is
  large.
- **Nothing here has been run.** Every number is an extrapolation from existing runs.
  The pilot in recommendation 3 is the only thing that would turn it into a measurement.
