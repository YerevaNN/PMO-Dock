# Scoring the lead grid against the seed's own docking score

**Machine:** `yerevann-cluster`. **Status:** done — 2026-12-10. Jobs `437532`, `437605`,
`437615`, `437616`, `437770`; tests on `437606`.

## Goal

`14-` measured something that makes the benchmark's docking rule worth a second look:
**not one of the six lead validation seeds clears its own target's hit docking floor.**
They fall short by between 1.18 and 4.28. The lead metric therefore asks a run to beat a
bar its own starting molecule fails, *while* staying within Tanimoto 0.6 of that molecule.

So: what do the validation metrics look like if the docking floor is the seed's own
recorded docking score instead — i.e. if the task is scored as "did the agent improve on
the molecule it was handed, while staying similar to it"?

This is a **diagnostic, not an alternative leaderboard.** Its purpose is attribution. If
the null survives the seed floor, the docking bar was never the binding constraint and
the lead family's failure is entirely a similarity failure. If the null breaks, then part
of what `13-` reported as "the generator cannot do lead" is really "the benchmark's
docking floor is above the seed".

## What was built

| Path | What |
|---|---|
| `reinvent4/tools/analyze_lead_screen.py` | `score_run` gained `floor="hit" \| "seed"`; the default is unchanged |
| `reinvent4/tools/score_lead_floors.py` | Reports both floors side by side, with the cascade under each |
| `reinvent4/slurm/score_lead_floors.slurm` | `research_cpu`, 4 CPU, 16 G, 30 min |
| `reinvent4/tests/test_lead_seed_floor.py` | 6 tests |

**One code path, two floors.** The alternative floor is an argument to the existing
`score_run`, not a second scorer. A copy would be free to drift from the benchmark rule,
and the two numbers are going to be printed next to each other in a report — which is
exactly the situation in which a silent divergence does damage.

**The substitution touches the docking constraint only.** QED, SA and the 0.6 similarity
floor are untouched, and a test pins that. A diagnostic that quietly relaxed similarity
as well would report the lead family as solved, since similarity is the constraint that
actually fails.

### Tests

| Test | What it would catch |
|---|---|
| the default floor is still the benchmark's | The leaderboard numbers moving when the argument was added |
| a molecule between the two floors separates them | A second rule that measures nothing new |
| the seed floor is per task, not one number | Pooling `fa7`'s 6.40 seed with `parp1`'s 7.30 |
| the seed floor relaxes docking only | A diagnostic that silently relaxed similarity too |
| an unknown floor is refused | A typo falling through to the benchmark rule |
| the tool refuses a held-out task | Scoring the test split |

## Results

### The seed floor answers the attribution question: the docking bar was never binding

**Job `437605`**, 432 validation runs, 431,712 molecules, four variants.

| docking floor | lead excluded | runs | fallback | lead score |
|---|---|---|---|---|
| hit (the metric) | no | 432 | **432 / 432** | 6.717 |
| hit | yes | 432 | **432 / 432** | 6.717 |
| seed | no | 432 | 323 / 432 | 6.728 |
| seed | yes | 432 | **432 / 432** | 6.717 |

Replacing the hit floor with the seed's own docking score multiplies the molecules that
are drug-like, synthesisable *and* over the floor by **5.77×** — 28,609 becomes 165,027.
It changes the end of the cascade by nothing: **0 molecules satisfy all of H under either
floor.** Similarity is the binding constraint under both rules, and the hit-derived
docking floor was never what the lead family was failing on.

### The trap the seed floor exposed, and why the fourth row is the honest one

The `seed`/not-excluded row reports **109 non-fallback runs** and a score of 6.728, all of
it on `parp1`-0 and `parp1`-1. None of it is real. `score_run` did not exclude the lead
molecule from its own passer set, and under the seed floor the lead passes by
construction: its docking score *is* the floor, its similarity to itself is 1.0, and on
the two `parp1` tasks its QED and SA are inside their windows too. The 109 runs are the
seed being resampled out of inception's replay memory and re-docked; the sd of 0.028 is
oracle noise around 7.30, not optimisation. Excluding it restores 432/432.

This is the job-436060 artefact in a second place. There it inflated a similarity table;
here it would have turned a null into "the agent improved on the seed in a quarter of its
runs". The fourth row is the one to quote.

### Does any of this touch the numbers already recorded? No — measured, not assumed

| What | Before | Re-run now | Job |
|---|---|---|---|
| Validation lead score, all 24 arms | 6.717 ± 1.136, 18/18 fallback | **identical** | `437615` |
| Validation H-passers per arm | 0.00 | **identical** | `437615` |
| Test leaderboard score | 8.811, 27/27 fallback | **identical** | `437616` |
| Hit floor, lead excluded vs not | — | 6.716667 vs 6.716667 | `437605` |

Two separate changes were checked, because they carry different risks:

1. **`score_run` gained `floor=` and `exclude_lead=` arguments.** Both default to the
   previous behaviour, and every caller passes its arguments positionally, so the default
   path is the old path. `test_the_default_floor_is_still_the_benchmarks` pins it.
2. **`lead_forms`/`canonical` moved out of `select_lead_config` into
   `reinvent4/inception_seed.py`**, which now owns the "what counts as the lead" rule for
   the three tools that need it. This is a refactor of code that produces recorded
   numbers, so the recorded numbers were recomputed rather than argued about: jobs
   `437615` and `437616` reproduce 6.717 and 8.811 exactly.

Suite on job `437606`: 296 passed, 1 skipped, the 2 pre-existing `saturn` failures of
`02-`.

### Why `exclude_lead` changes nothing today — and why that is luck, not design

**Job `437770`** checked every lead task in the benchmark, both splits, from `actives.csv`
and RDKit alone (no run data, so the held-out split is examined without looking at any
held-out result):

| Task | split | seed DS | hit floor | seed QED | seed SA | seed satisfies H |
|---|---|---|---|---|---|---|
| `parp1`-0 | validation | 7.30 | 10.0000 | 0.888 | 2.61 | no |
| `parp1`-1 | validation | 7.80 | 10.0000 | 0.758 | 2.74 | no |
| `fa7`-0 | validation | 6.40 | 8.5000 | 0.284 | 2.29 | no |
| `fa7`-1 | validation | 6.70 | 8.5000 | 0.186 | 3.39 | no |
| `5ht1b`-0 | validation | 4.50 | 8.7845 | 0.438 | 3.93 | no |
| `5ht1b`-1 | validation | 7.60 | 8.7845 | 0.767 | 3.29 | no |
| `parp1`-2 | TEST | 8.20 | 10.0000 | 0.438 | 2.91 | no |
| **`fa7`-2** | TEST | **8.50** | **8.5000** | **0.156** | 2.66 | no — *on QED alone* |
| **`5ht1b`-2** | TEST | **9.80** | **8.7845** | 0.716 | **4.69** | no — *on SA alone* |
| `braf`-0/1/2 | TEST | 9.30 / 9.40 / 9.80 | 10.3000 | 0.235 / 0.346 / 0.255 | 2.69 / 2.49 / 2.38 | no |
| `jak2`-0/1/2 | TEST | 7.70 / 8.00 / 8.60 | 9.1000 | 0.725 / 0.712 / 0.482 | 2.89 / 3.09 / 3.10 | no |

**No lead seed anywhere satisfies H**, which is exactly why the exclusion changes nothing.
But the margin on the test split is one constraint wide:

- `fa7`-2's seed **clears its docking floor** (8.50 ≥ 8.50, on the boundary). Only its QED
  of 0.156 keeps it out.
- `5ht1b`-2's seed **clears its docking floor** by more than a point. Only its SA of 4.69
  keeps it out — and that task is also the one where inception was omitted, so the lead
  was not in the history to be counted in the first place. Two independent accidents.

So the recorded numbers are safe, and they are safe by coincidence. Anything that moves
one constraint — scoring at the `lead.sim_04` tier, a different QED or SA window, a prior
that can spell `5ht1b`-2 so inception is no longer omitted — makes the lead an H-passer
on a held-out task and inflates the leaderboard number with the seed itself.

## Recommendation

Flip `exclude_lead` to default `True`. It is measured to change no recorded number
(`437605`, `437615`, `437616`), it removes a trap that is one constraint away on two
held-out tasks, and it restores the paper's fallback rule to meaning what it says: the
rule exists to specify what to report when the generator found nothing, and counting the
seed as a find makes it circular. **Not done** — it is a change to what the benchmark
metric means, so it is the user's call, not mine.

## Open items

- [ ] **Decide whether `exclude_lead` becomes the default.** Recommended above; currently
      `False`, i.e. the behaviour every recorded number was computed with.
- [ ] `score_lead_phase2.py` and `select_lead_config.py` do not pass `exclude_lead`. If
      the default flips they inherit it; if it does not, they should pass it explicitly
      rather than relying on the seed never passing H.
- [ ] The seed floor is implemented for `lead.sim_06` only, via `constraints_for`. The
      `sim_04` tier is where the lead-as-passer trap is widest and has never been run.
- [ ] Nothing in this report is committed.
