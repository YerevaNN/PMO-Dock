# Phase 1 hit sweep — the results

**Machine:** `arubani` (see `../MACHINES.md`). 2026-12-05.

**Status: verified on jobs `500294` (combinations 0–2) and `500310` (combinations 3–11).**
36 runs, 12 grid combinations × 3 seeds, parp1, budget 3000 oracle calls each — 108,000
calls in total. Every run completed; none was partial, and nothing is extrapolated.

## The answer

**No configuration in the grid is distinguishable from any other.**

One-way ANOVA across the 12 combinations: **F = 0.81, p = 0.63**. The best-worst range of
1.22 points is barely above the 1.05 points that twelve group means would spread by
through noise alone.

Neither is any individual axis:

| axis | levels | F | p |
|---|---|---|---|
| `learning_strategy.sigma` | 128: 6.44% · 256: 6.30% · 512: 6.44% | 0.24 | 0.789 |
| `parameters.batch_size` | 32: 6.54% · 64: 6.25% | 2.61 | 0.115 |
| `diversity_filter.bucket_size` | 25: 6.46% · 3000: 6.33% | 0.43 | 0.515 |

Overall hit rate **6.40% ± 0.56**. `batch_size` is the only axis that even gestures at an
effect (32 ahead of 64 by 0.29 points) and it does not reach significance.

## Every combination

Hit rate is `benchmark/metrics/task_metrics.py` applied through the same column mapping
and the same `constraints_for()` that `verify_phase0.py` uses — `hit.parp1` means
QED ≥ 0.50, SA ≤ 5.0, docking ≥ 10.0, scored over the 3000-call budget. Nothing here
picks its own thresholds.

| sigma | batch | bucket | hit rate % (mean of 3 seeds) | sd | per seed |
|---|---|---|---|---|---|
| 128 | 32 | 25 | **6.98** | 0.87 | 7.83 · 7.00 · 6.10 |
| 128 | 32 | 3000 | 6.37 | 0.06 | 6.40 · 6.40 · 6.30 |
| 128 | 64 | 25 | 6.28 | 0.72 | 6.83 · 6.53 · 5.47 |
| 128 | 64 | 3000 | 6.16 | 0.52 | 6.73 · 6.00 · 5.73 |
| 256 | 32 | 25 | 6.64 | 0.45 | 7.17 · 6.40 · 6.37 |
| 256 | 32 | 3000 | 6.30 | 0.55 | 6.93 · 6.07 · 5.90 |
| 256 | 64 | 25 | 5.76 | 0.15 | 5.93 · 5.67 · 5.67 |
| 256 | 64 | 3000 | 6.51 | 0.30 | 6.73 · 6.63 · 6.17 |
| 512 | 32 | 25 | 6.52 | 0.64 | 7.23 · 6.33 · 6.00 |
| 512 | 32 | 3000 | 6.44 | 0.74 | 7.00 · 6.73 · 5.60 |
| 512 | 64 | 25 | 6.57 | 0.12 | 6.70 · 6.53 · 6.47 |
| 512 | 64 | 3000 | 6.23 | 0.90 | 6.97 · 6.50 · 5.23 |

The first three rows are the combinations that survived the cancellation of job `500294`
and were not re-run (`03-phase1-hit-sweep-submitted.md`); the other nine are array
`500310`. They were produced under different worker counts, which changes walltime and
not chemistry.

## Reading it honestly

**Seed-to-seed noise is 0.50 points on average within a combination**, against a
between-combination spread of 1.22. The sweep is measuring its own noise floor.

**Part of that noise is the oracle, not the method.** The docking oracle does not
reproduce at a fixed seed (`../2026-12-05-oracle-determinism/`): identical re-runs
disagree on 38–69% of molecules by up to 1.5 kcal/mol. So the 0.50-point within-
combination sd is method variance *and* oracle variance together, and the method's own
contribution is smaller than it looks. This was not known when 3 seeds was chosen.

**A null is not "the parameters do not matter".** It is "at budget 3000, on parp1, with
3 seeds, these three axes move the hit rate less than this setup can see". Each of those
qualifiers is a way the result could change.

**Inception was on in all 36 runs** (`memory_size: 100`, `sample_size: 10`, verified in
each run's `config.json`, in the upstream guard at `run_staged_learning.py:290`, and in
the job logs) and was never varied. The paper's SI measures inception as worth ~3.7
kcal/mol — far larger than anything this grid moved — so the untested axis is plausibly
the one that matters. Note also that `memory_size: 100` is double the SI's 50, which was
never a measured choice, and that the logs show the memory starting empty and seeding
itself from the model's first batch.

**But these runs barely learn at all, which bounds how much inception could have done.**
Hit rate by position in the run, averaged over all 36:

| calls | 0–500 | 500–1000 | 1000–1500 | 1500–2000 | 2000–2500 | 2500–3000 |
|---|---|---|---|---|---|---|
| hit rate % | 5.96 | 6.48 | 6.23 | 6.56 | 6.72 | 6.44 |

**+0.48 points from the first window to the last**, against a 0.98–1.52 sd across runs
within each window. The curve is flat. At budget 3000 with batch 32–64 these are only
~50–90 RL steps, against the SI's 300, and the main paper puts the replay memory's
dominance of the loss in *longer* runs. A mechanism that works by replaying past high
scorers has little to replay and few steps to replay it over. The sweep's null and this
flat trajectory are the same fact seen twice: at this budget the optimiser has not moved
far enough from the prior for its hyperparameters to matter.

## What follows

1. **Do not run the spec grid in this shape.** It is the same three axes and spec costs
   14.7× hit per oracle call (`02-sizing-pilots.md`), so it would buy a more expensive
   null. If a sweep is worth running there, it should be over axes this one did not test.
2. **Pick any configuration and say so.** On this evidence the choice is arbitrary.
   σ=128, batch=32, bucket=25 is the nominal best at 6.98% and nothing distinguishes it;
   the honest form is "chosen arbitrarily from an undifferentiated grid", not "the sweep
   selected it".
3. **If Phase 1 is repeated, change what is varied, not how finely.** Inception on/off
   and `diversity_filter.minscore` are the untested candidates. More seeds would narrow
   the error bars but the axes themselves are flat.
   **Test inception as a 2-arm ablation, not a 13th grid axis.** Crossing it with the
   three flat axes would double a null. Two arms at one fixed configuration with 8–10
   seeds costs 16–20 runs against the grid's 36 and, at the measured within-combination
   sd of 0.50, resolves a difference of ~0.65 points — where 3 seeds resolves only ~1.3
   and could not have seen the effect at all. **Budget is the confound**: if the ablation
   is run at 3000 calls it tests inception in a regime where nothing learns (the flat
   trajectory above), so a null there is a null about the budget, not about inception.
   Either pair it with a longer-budget arm or state that limit as the result.
4. **More seeds are needed before any ranking claim.** 3 seeds at sd 0.50 gives a
   standard error of 0.29 points per combination; separating configurations a point apart
   needs roughly 4× that many.

## Reproducing

```bash
python reinvent4/tools/analyze_sweep.py \
  --roots /nfs/dgx/raid/chem/gor/results/reinvent4/hit/2026-12-04-hparam \
  --target parp1 --budget 3000
```

All twelve combinations now sit under that one root as `exp-0` … `exp-11`, numbered by
their position in the canonical grid order of `reinvent4/hit/hparams.yaml`. Two moves got
them there on 2026-12-05, both verified by md5 and both pure directory renames:

- the layout fix (commit `1412afb`), `<date>/<exp-N>/-hparam/` → `<date>-hparam/<exp-N>/`,
  over all 288 files then present;
- the consolidation, `sweeps/hit-500310/shard-K/…/exp-0` → `…/2026-12-04-hparam/exp-K`,
  over all 216 files of array `500310`. Each shard's target index was read from its own
  `config.json` rather than its name. `sweeps/hit-500310/` is gone, along with 207 empty
  `tmp/` scratch directories left by `DockingOracle._make_temp_dir`.

Re-scoring after the move returns the same 36 runs and the same table above.
`results/abandoned/500294-partial/` was deliberately left in the old layout.
`.../2026-12-04-hparam/README.md` carries the per-combination provenance.

`analyze_sweep.py` reads each run's configuration from the `config.json` the runner wrote
beside its `history.csv`, so a combination is identified by what it actually ran rather
than by its directory name.
