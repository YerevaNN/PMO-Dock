# The spec hyperparameter grid, and the switch rule chosen for it

**Machine:** `yerevann-cluster`. **Status:** in-progress — 2026-12-09.

## Goal

Measure whether any of REINVENT4's three swept axes moves the spec top-10 margin, and if
the grid's best combination differs from the frozen row, re-run the spec test with it.
This closes the caveat that has sat in `BEST_HPARAMS.md`'s ‡ footnote since 2026-12-05:
**spec's optimum is unmeasured.**

## Why this is being run now, when it was declined on 2026-12-05

The original decision rejected a spec grid at an estimated 27–60 full-machine hours, more
than the whole test programme, to sweep axes of which only one measured at all on hit.
Two things changed.

**The cost is now measured rather than extrapolated.** The estimate predated any
completed full-budget spec run. Jobs `428511` and `428512` measured 1.71–2.01 s/call on
64 cores, against the 2.3075 s/call that had been extrapolated from job `500291` by core
count. A 3-seed task is ~5 h, so 24 tasks is ~120 task-hours — but the `researcher` QOS
allows 14 concurrent GPUs, so it is **two waves, roughly 10 h of wall-clock.** That is an
overnight run, not the multi-day commitment the original figure implied.

**Spec's seed variance turned out to be very low.** Across the five measured spec tasks
the within-task sd is 0.052–0.197 on means near 2.2 — a pooled sd of 0.117, 5.0 % of the
grand mean. Hit's `5ht1b` carried an sd of 3.4–4.4 points on a mean of 24. Three seeds buy
much more on spec than they did on hit.

## Design, and the two alternatives rejected

| Option | Runs | Calls | Task-h | Wall | MDE (relative) |
|---|---|---|---|---|---|
| 1 antitarget (`7uyt`), 3 seeds | 36 | 108,000 | 60 | ~5 h | 8.2 % |
| **2 antitargets, 3 seeds — chosen** | **72** | **216,000** | **120** | **~10 h** | **5.8 %** |
| 2 antitargets, 10 seeds | 240 | 720,000 | 400 | ~30 h | 3.2 % |

MDE is the smallest pairwise difference detectable at 0.05, from the pooled within-cell
sd of 0.117 and `n` runs per combination.

**One antitarget was rejected** because with a single task there is no way to separate a
real axis effect from something specific to `7uyt`, and the blocked design the hit
analysis used would have nothing to block on but seed.

**Ten seeds was rejected** on cost — 30 h of wall-clock and 3.3× the calls for a 1.8×
improvement in MDE — and because `SPEC_SEEDS = (0, 1, 2)` is the paper's own protocol for
spec (arXiv:2610.19011 section 2.3). The counter-argument is real and is recorded here:
three seeds is exactly what produced the retracted `batch_size = 32` selection on hit. It
is weaker on spec because spec's seed variance is a fifth of hit's.

## The switch rule: bare argmax

**Decided 2026-12-09 by the user, over a stated objection.** If the grid's argmax
combination differs from the frozen row, the spec test is re-run with it.

The objection, recorded so the record is complete: with 12 comparisons at `n` = 6 the
grid can only resolve differences above ~5.8 % relative, while every effect hit showed
across 360 runs was 1.9–4.1 % and none reached significance. If spec behaves like hit,
the argmax will be noise with high probability — which is how `batch_size = 32` was
selected and then retracted. The alternative offered was to switch only on a significant
ANOVA effect exceeding the MDE; that rule, applied to hit, correctly said *do not switch*,
where a bare argmax would have switched twice in opposite directions.

The rule chosen is argmax. `anova_sweep.py` therefore prints the argmax **and** the F
table, the gap to the second-best combination, and the 95 % least-significant difference,
so that whatever is decided, the record shows whether the winner was distinguishable.

## Two defects found before anything was submitted

**1. The sweep's split guard checked nothing for spec.** `sweep_array.slurm` read

```bash
if [[ -n "${ORACLE_NAME_OVERRIDE:-}" && "$TASK" == "hit" ]]; then
```

Two independent failures in one condition. The category gate meant a spec sweep was never
checked at all, so `ORACLE_NAME_OVERRIDE=6nzp_5khw sbatch ... spec` would have tuned on a
**held-out test antitarget** in silence and invalidated the spec leaderboard row, with no
symptom in any log. And because it fired only when an override was present, the built-in
defaults went unchecked too. This plan requires an override to reach the second
antitarget, so it would have run with no guard at all.

Fixed: the check now runs unconditionally for both categories, testing positive
membership in the validation tuple — the same reasoning as `p2_assert_validation_task`,
because a negated check returns False for a name it has never heard of.

**Why no test caught it.** There were no tests on this launcher's guard at all. There are
now 16, in `reinvent4/tests/test_sweep_split_guard.py`, which execute the guard's own
Python extracted from the launcher rather than matching its wording. **One of them failed
against the first fix and was right to:** `name.split("_", 1)[-1]` returns the whole
string when there is no underscore, so a bare `7uyt` was read as its own antitarget and
approved. The `<target>_<antitarget>` form is now required.

**2. Two concurrent arrays would have collided on oracle ports.** Both number their
shards from 0, so both computed `5100 + SHARD`. The existing scan recovers in most cases,
but two tasks on one node can each see a port free before either binds, and the loser dies
after queueing for hours. `PORT_BASE` is now overridable; the two arrays use 5100 and 5300.

## Submitted

| Job | Shape | Oracle | Runs × budget |
|---|---|---|---|
| `429068` | `sweep_array.slurm spec --array=0-11%7` | `6nzp_7uyt` | 36 × 3000 |
| `429069` | `sweep_array.slurm spec --array=0-11%7` | `6nzp_5ut5` | 36 × 3000 |

`COMBOS_PER_TASK=1`, `SEEDS="0 1 2"`, 64 CPUs, 24 G, 7 h per task. One combination per
task, because the oracle saturates at ~0.5 calls/s on 64 cores: three runs per task is
9,000 calls ≈ 5 h, and packing nine runs into a task would have made it 15 h rather than
making it faster. `%7` on each array holds the pair at 14 concurrent GPUs, the QOS cap.

Both split checks passed: `6nzp_7uyt -> 7uyt` and `6nzp_5ut5 -> 5ut5`, both validation.

## Analysis path

`reinvent4/tools/anova_sweep.py` generalizes `anova_hit_sweep.py` to both categories.
`anova_hit_sweep.py` is left frozen because it produced the published numbers in `07-`
(job `428498`).

**Spec is analysed on the raw margin, not its log.** The top-10 margin is already a
*difference* of binding free energies in kcal/mol, so it is additive by construction;
logging it would impose a multiplicative model on a quantity that has none, and is
undefined the moment a combination fails to separate and scores ≤ 0. Hit's log scale
exists because its targets span an order of magnitude (2 % to 24 %); spec's five measured
tasks span 1.79–2.98, a factor of 1.7, so that reason does not arise.

Two ANOVA implementations are only safe while something fails when they disagree.
`test_anova_sweep_matches_the_hit_tool.py` runs both over the real 360-run hit tree and
compares their F tables value by value. It reads 720 history files, so it is gated behind
`PMO_RUN_SLOW_TESTS=1` and run by `anova_spec_sweep.slurm` — at the moment a sweep is
being analysed, which is when a divergence would matter.

## Expectations, recorded in advance so they can be wrong

- **The most likely outcome is that no axis is significant**, as on hit. The grid would
  then have converted "spec's optimum is unmeasured" into "spec's optimum is measured and
  flat", which is the result worth having even though it changes nothing.
- The argmax will differ from the frozen row with high probability whether or not any
  effect is real — with 12 combinations, the frozen row wins by chance 1 time in 12.
- If the argmax does differ, the spec test is re-run under it, and the current spec test
  numbers (job `428512`, mean margin 2.421) become superseded rather than wrong.

## Open items

- [ ] **Nothing here has produced a number yet.** 429068/429069 are running.
- [ ] Analyse with `anova_spec_sweep.slurm 429068 429069` once they land.
- [ ] If the argmax differs from the frozen row: update `BEST_HPARAMS.md`'s spec row and
      its ‡ footnote, re-run `phase2_spec.slurm`, and supersede the `08-` spec test table.
- [ ] If it does not differ: the ‡ footnote still needs rewriting — "unmeasured" becomes
      "measured and flat", which is a materially different claim.
- [ ] `anova_sweep.py` has no test of its own beyond the differential one against the hit
      tool. The spec path — raw scale, the argmax block — is exercised by nothing yet.

---

## Results — 2026-12-10

**Status: done.** All 24 array tasks of `429068`/`429069` COMPLETED, 4:51–6:01 each,
inside the 7 h request. All 72 `history.csv` files carry exactly 3000 scored molecules,
so no run was truncated and the budget was spent in full on every one.

Analysed by job **`435095`** (`anova_spec_sweep.slurm 429068 429069`, `research_cpu`,
4 CPU, 16 G, elapsed 24 s). The differential test against the frozen hit tool
(`test_anova_sweep_matches_the_hit_tool.py` over the real 360-run hit tree) passed first,
in the same job, so the two ANOVA implementations still agree value by value.

Randomized complete block design on the top-10 margin, budget 3000.
Blocks: 6 (`6nzp_7uyt` x `6nzp_5ut5` x seeds 0,1,2). Treatments: 12. Runs: 72.

| source | df | SS | MS | F | p |
|---|---|---|---|---|---|
| block (task x seed) | 5 | 10.4449 | 2.0890 | | |
| `sigma` | 2 | 0.0155 | 0.0077 | 0.18 | 0.8348 |
| `batch_size` | 1 | 0.0268 | 0.0268 | 0.63 | 0.4311 |
| `bucket_size` | 1 | 0.0125 | 0.0125 | 0.29 | 0.5900 |
| `sigma` x `batch_size` | 2 | 0.0106 | 0.0053 | 0.12 | 0.8831 |
| `sigma` x `bucket_size` | 2 | 0.1752 | 0.0876 | 2.05 | 0.1381 |
| `batch_size` x `bucket_size` | 1 | 0.0387 | 0.0387 | 0.91 | 0.3448 |
| three-way | 2 | 0.0124 | 0.0062 | 0.15 | 0.8652 |
| residual | 55 | 2.3465 | 0.0427 | | |

**No axis is significant at 0.05, and no interaction comes close.** The block term is
the whole story: 10.4449 of the 13.0 total SS is task-and-seed, against 0.29 for all
seven treatment terms combined.

Effect sizes (mean top-10 margin, blocks removed):

| axis | levels |
|---|---|
| `sigma` | 128: 2.2500 · 256: 2.2142 · 512: 2.2304 |
| `batch_size` | 32: 2.2122 · 64: 2.2508 |
| `bucket_size` | 25: 2.2447 · 3000: 2.2183 |

The largest spread on any axis is 0.0386 kcal/mol, 1.7 % of the grand mean — the same
order as hit's 1.9–4.1 %, and likewise inside the noise.

### The argmax, and what it does and does not mean

```
best:   sigma=128  batch_size=32  bucket_size=3000
second: sigma=512  batch_size=64  bucket_size=25
gap to second: 0.0167 kcal/mol
95% LSD for a pairwise difference: 0.2390 kcal/mol
the best and second-best are NOT distinguishable at 0.05
```

**The argmax is the frozen row.** Under the bare-argmax switch rule decided 2026-12-09,
that means **no switch**: `BEST_HPARAMS.md`'s spec row is unchanged, `phase2_spec.slurm`
is not re-run, and `08-`'s spec test numbers (job `428512`, mean margin 2.421) stand.

This is the one outcome where the switch rule and the significance rule agree, so the
2026-12-09 objection was never put to the test. It should not be read as the rule being
vindicated. The gap to second is 0.0167 against an LSD of 0.2390 — a factor of 14 — so
the ranking inside this grid is noise, and the frozen row winning it is the 1-in-12
coincidence predicted in writing above, not evidence that it is best.

### Scoring the predictions made in advance

| Prediction (2026-12-09) | Outcome |
|---|---|
| "The most likely outcome is that no axis is significant" | **Correct.** None is, at 0.05 or anywhere near it. |
| "The argmax will differ from the frozen row with high probability — 1 time in 12 it wins by chance" | **Wrong.** The 1-in-12 came up. |
| "If the argmax does differ, the spec test is re-run" | Did not arise. |

### What changed

The ‡ footnote in `BEST_HPARAMS.md` has been rewritten. Its claim moves from **"spec's
optimum is unmeasured"** to **"spec's optimum is measured and flat"** — the values are
identical, the epistemic status is not. The exp-index column for the REINVENT4 spec row
changes from `—` to `1`, since the row is now a grid result.

## Open items

- [x] Analyse with `anova_spec_sweep.slurm 429068 429069` — job `435095`.
- [x] Argmax equals the frozen row; the ‡ footnote rewritten to "measured and flat".
- [ ] `anova_sweep.py`'s spec path — raw scale, the argmax block — is still exercised by
      no test of its own; the differential test only covers the hit path.
