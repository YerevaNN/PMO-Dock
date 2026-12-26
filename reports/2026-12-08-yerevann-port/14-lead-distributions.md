# Where the lead molecules actually are: the four scored distributions

**Machine:** `yerevann-cluster`. **Status:** done — 2026-12-10. Figures computed by job
`437378`, final page rendered by job `437408`; tests on job `437377`.

## Goal

`13-` establishes that the lead validation grid is a measured null: 432 of 432 runs fell
back to the seed's own docking score. That is a statement about the *metric*. It does not
say where the generated molecules actually sit relative to each of the four constraints
the lead task scores on — docking score, similarity to the lead, QED and SA — and
"nothing passed" is consistent with several very different pictures:

- the agent is close on every axis and misses narrowly on each (a budget problem);
- the agent satisfies three constraints easily and is nowhere near the fourth (a
  *reachability* problem);
- the agent is nowhere near any of them (a configuration or plumbing problem).

These are not the same finding and they do not have the same next step. This file is the
measurement that distinguishes them.

## What was built

| Path | What |
|---|---|
| `reinvent4/tools/lead_distributions.py` | Reads every validation history, emits the figure JSON |
| `reinvent4/tools/render_lead_distributions.py` | Renders the page from that JSON, nothing else |
| `reinvent4/slurm/lead_distributions.slurm` | `research_cpu`, 4 CPU, 16 G, 30 min — runs both steps |
| `reinvent4/tests/test_lead_distributions.py` | 6 tests, below |

### Three design decisions worth recording

**The thresholds are not in this code.** H comes from
`verify_phase0.constraints_for("lead.sim_06", target)` and the history columns are renamed
through the same `HISTORY_TO_METRIC` map the scorer uses. A figure with a hand-typed 0.6
on it keeps saying 0.6 after the benchmark changes, and `verify_phase0.constraints_for`
exists precisely because the tier-only constraint dict silently omits the docking floor —
which once scored a lead pilot at 89.67 % instead of 0 %.

**The cascade is computed on the joint, not on the marginals.** Four marginal pass rates
invite the reader to multiply them, and multiplying them is wrong here: the constraints
are correlated, and the entire question on lead is whether one molecule can satisfy them
*together*. So the page reports a conditional cascade — of the molecules passing QED, how
many also pass SA, then the docking floor, then similarity.

**Rendering is split from computing, and the page embeds its own provenance.** The
renderer computes no statistics and reads one file. This is a direct response to the
failure `report.html` had: its figures were hand-transcribed from an analysis covering 12
of 36 shards, and nothing on the page recorded which jobs it had read, so it stayed
confidently wrong for a day. A `-provenance.json` is written beside the page.

### The fast path for excluding the lead, and why it is pinned

The lead molecule must be excluded — an inception-seeded run holds it in replay memory and
resamples it, where it scores similarity 1.0 by construction. Counted, it puts a spike at
the right-hand edge of the similarity histogram *only in the runs that have inception*,
which reads as an effect of inception seeding rather than the artefact it is. That is the
job-436060 artefact of `13-`, in figure form.

`select_lead_config.similarity_of` canonicalises every row to do this. This tool
canonicalises only rows at similarity ≥ 0.999, since a molecule identical to the lead has
Tanimoto exactly 1.0 — about 300 rows instead of 432,000. The shortcut is sound, but
"sound because" is an argument, so `test_the_fast_lead_exclusion_matches_the_exhaustive_one`
runs both implementations over the same tree and compares the surviving molecule count.
If `select_lead_config` ever changes what counts as the lead — it already grew the
stereo-stripped form once — that test fails instead of the two tools quietly reporting
different totals for the same data.

### Tests

`reinvent4/tests/test_lead_distributions.py`:

| Test | What it would catch |
|---|---|
| fast exclusion matches the exhaustive one | The two tools disagreeing about what the lead is |
| the lead is excluded however it is spelled | The job-436060 artefact, in the histogram |
| thresholds drawn are the benchmark's own | A hand-typed threshold surviving a benchmark change |
| the cascade is the joint, not the product of marginals | Reporting ~32 % reachable when the truth is 0 |
| the docking floor is applied per target | Pooling `parp1` (10.00) and `fa7` (8.50) under one floor |
| a held-out lead task is refused | Plotting the test split, which is how it stops being held out |

## Results

**Job `437378`** (figures) and **job `437408`** (final page; `437399` was an intermediate
render, superseded), over jobs `435534` + `436257`: **432 runs, 24 arms, 6 validation
tasks, 431,712 molecules**, 288 lead rows excluded, 0 runs short of budget. Page:
`reports/2026-12-08-yerevann-port/14-lead-distributions.html`.

### The four distributions

| Measure | mean | median | p95 | max | inside H | pass rate |
|---|---|---|---|---|---|---|
| Docking score | 7.868 | 7.800 | 10.400 | 14.200 | 83,465 | **19.333 %** |
| Similarity to the lead | 0.113 | 0.109 | 0.176 | **0.657** | **1** | **0.000 %** |
| QED | 0.598 | 0.625 | 0.879 | 0.948 | 233,046 | 53.982 % |
| SA score | 2.849 | 2.706 | 4.370 | 8.572 | 395,876 | 91.699 % |

This answers the question `13-` left open. Of the three pictures consistent with a null,
it is the **second**: the agent satisfies three constraints routinely and is nowhere near
the fourth. Similarity is not a near miss — the distribution's 95th percentile is 0.176 and its
99th is 0.221, against a floor of 0.6, and its single best molecule out of 431,712 is
0.657.

### The cascade — the finding worth keeping

| Step | Surviving | Share |
|---|---|---|
| all molecules | 431,712 | 100 % |
| + QED in [0.60, 1.00] | 233,046 | 53.98 % |
| + SA in [1.00, 4.00] | 220,183 | 51.00 % |
| + docking over the target floor | **28,609** | **6.627 %** |
| + similarity ≥ 0.6 | **0** | 0 % |

**28,609 molecules are drug-like, synthesisable and dock above their target's floor. None
of them looks like the seed.** The generator is not failing to produce good molecules; it
is failing to produce good molecules *in the neighbourhood of the lead*. That is a
sharper statement than "the lead family is a null", and it is the one the distributions
support.

The cascade is also why the marginals must not be multiplied: QED × SA × docking as
independent rates gives 9.570 %, against a measured joint of 6.627 %. The constraints are
correlated, in the unfavourable direction.

### Per task

| Task | molecules | median similarity | p99 | best |
|---|---|---|---|---|
| `5ht1b`-0 | 72,000 | 0.103 | 0.186 | 0.304 |
| `5ht1b`-1 | 72,000 | 0.088 | 0.226 | **0.657** |
| `fa7`-0 | 71,928 | 0.122 | 0.234 | 0.419 |
| `fa7`-1 | 71,928 | 0.122 | 0.247 | 0.557 |
| `parp1`-0 | 71,928 | 0.114 | 0.197 | 0.379 |
| `parp1`-1 | 71,928 | 0.107 | 0.209 | 0.405 |

No task is close. The best single molecule on the easiest task (`5ht1b`-1, the one whose
0.657 is the grid's only sub-threshold passer) still failed H on the other constraints.
The two `5ht1b` tasks carry 72,000 molecules against the others' 71,928 because they are
the inception-**omitted** runs: with no inception there is no lead row to exclude.

### The seeds: not one of them satisfies H

| Task | seed DS | target floor | shortfall | seed QED | seed SA |
|---|---|---|---|---|---|
| `5ht1b`-0 | 4.50 | 8.7845 | **+4.28** | 0.438 ✗ | 3.93 ✓ |
| `5ht1b`-1 | 7.60 | 8.7845 | +1.18 | 0.767 ✓ | 3.29 ✓ |
| `fa7`-0 | 6.40 | 8.50 | +2.10 | 0.284 ✗ | 2.29 ✓ |
| `fa7`-1 | 6.70 | 8.50 | +1.80 | 0.186 ✗ | 3.39 ✓ |
| `parp1`-0 | 7.30 | 10.00 | +2.70 | 0.888 ✓ | 2.61 ✓ |
| `parp1`-1 | 7.80 | 10.00 | +2.20 | 0.758 ✓ | 2.74 ✓ |

**Not one of the six seeds clears its own target's docking floor, and three of six fall
below the QED window.** This is the task as the benchmark designs it, not a defect — lead
optimisation asks for a molecule that *improves* on the seed while still resembling it.
Two consequences are worth stating because neither is visible in the leaderboard number:

1. The constraints pull against each other **by construction**. The agent must gain
   1.18–4.28 of docking, and on three tasks fix QED as well, while staying within
   Tanimoto 0.6 of a molecule that fails both.
2. The fallback score the leaderboard reports — 6.717 on validation, 8.811 on test — is
   the docking score of a molecule that **does not satisfy H**. It is a reference point,
   not an achievement, and it should never be set beside a method's constrained score as
   though the two measured the same thing.

### Drift during a run, by `batch_size`

Mean similarity in the first and last of twenty 50-call bins, pooled over `sigma`,
`bucket_size`, tasks and seeds:

| `batch_size` | first bin | last bin | drift |
|---|---|---|---|
| 8 | 0.1063 | 0.1230 | **+0.0168** |
| 16 | 0.1099 | 0.1161 | +0.0062 |
| 32 | 0.1085 | 0.1132 | +0.0046 |
| 64 | 0.1102 | 0.1117 | +0.0014 |

Same monotone ordering as `13-`'s table and the ANOVA (job `436625`, `batch_size`
F = 132.83), now shown as a trajectory rather than two endpoints. The slope is real and
it is tiny: extrapolated flat, batch 8 would need roughly 30 further budgets to reach
0.6, and nothing here says the rate holds.

## Open items

- [ ] The ~30× extrapolation is a linear read of a 1000-call trend. The trend curves
      within the run and nothing measures what it does past the budget.
- [ ] The page pools all 24 arms in panels 1–4. Arms differ by far less than the distance
      to any threshold, which is why pooling is safe here — but that is an argument from
      this grid's result, not a general licence.
- [ ] No Mol2Mol lead run has ever been put through this tool. The comparison that would
      actually settle `06-`'s naming question is the same four distributions for Mol2Mol,
      which would show whether a seed-conditioned generator clears the similarity floor
      where the RNN cannot.
- [ ] Nothing in this report is committed.
