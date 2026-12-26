# Dropping the docking floor from the lead task

**Machine:** `yerevann-cluster` (see `reports/MACHINES.md`)
**Date:** 2026-12-21
**Jobs:** 471571 + **471622** (seeds vs the filter), **471656** (all three lead Phase 2
roots rescored), **471684** (differential), 471697 (tests)

## The decision

On 2026-12-21 the user removed the per-target hit docking floor from the lead filter:

> we should not have this condition. We should just have the remaining ones and
> optimize the docking score as much as we can

So the lead task is now: **maximise docking score, subject to QED [0.60, 1.00], SA
[1.00, 4.00] and similarity >= 0.60**, with the seed's own docking score as a floor on
what is reported. The constraint table in `benchmark/tasks.py` is unchanged -- it still
carries `docking_score` -- and the scorers select the three keys they apply. Nothing
about the hit or spec tasks changes.

This is the rule `28-` through `31-` called "the selection rule", so the Mol2Mol
configuration frozen in `30-` was already chosen under it. Selection and reporting now
agree, which they did not on 2026-12-19.

## Why it was the right call, in one measurement

Jobs 464229/464241/464244 had already found that 13 of the 15 lead tasks have a seed
below their own target's docking floor. The floor was asking every run to beat a bar its
own starting molecule failed, and reporting the starting molecule when it could not --
which is why 53 % of validation runs and 48 % of test runs were fallbacks.

**The deciding fact, found after the change and not before it:** the reward the lead
runs actually optimised never contained a docking floor at all.
`reinvent4/plugins/reinvent_plugins/components/comp_pmodock.py:401` defines the `geam`
reward as

```
rewards = dock_norm * qed * sa_reward * similarity        # dock_norm = clip(dock,0,20)/20
```

a smooth product with no per-target threshold anywhere in it. Every lead config in the
repo sets `reward_type: "geam"`, and every executed run's `config.json` confirms it
(checked on `lead_m2m-463967` and `lead_reinvent-436089`).

So the floor lived **only in the scoring layer**. The agents were already optimising
exactly what the new metric measures, and the mismatch was between the objective and the
yardstick, not inside the objective. **No run needs repeating.** All 864 validation runs
and all 81 Phase 2 runs stay valid.

## What it costs

**Lead numbers are no longer comparable with `benchmark/paper_figure_rows.json`.** Those
published rows were produced with the floor in. Any comparison against the paper has to
use the superseded rule, which `analyze_lead_screen.score_run(floor="hit")` still
computes and `score_lead_phase2.slurm` still prints as its second table. Hit and spec are
unaffected.

## The seeds against the filter as it now stands (job 471622)

| | seeds failing | of |
|---|---|---|
| `docking_score` | 13 | 15 |
| `qed_score` | **9** | 15 |
| `sa_score` | **1** | 15 |
| `similarity_score` | 0 | 15 |

**Dropping the floor improves the fallback's coherence but does not fix it.** Under the
old filter all 15 seeds failed something. Under the new one **10 of 15 still do** -- nine
on QED, one (`5ht1b` [2], raw SA 4.69 against a 4.00 ceiling) on SA. For those ten tasks
the fallback still reports a molecule the filter would reject, for the same structural
reason, at lower severity. `fa7` [2] is the sharpest: its seed's QED is 0.156 against a
0.60 minimum.

Whether QED and SA should also come out is the user's call and is **not** assumed here.
The seeds are literature actives, and QED penalises exactly the large molecules that
real leads often are.

### A measurement error, corrected within the hour

The first version of this check (job 471571) reported **all 15** seeds failing SA. That
was wrong. `actives.csv`'s `SA` column is the *reward* `(10 - raw_sa) / 9`, not raw SA,
and the constraint is on raw SA in [1.00, 4.00]; comparing a 0.73 reward against a
[1,4] window fails every row by construction. The rewrite computes QED and raw SA from
the seed SMILES with `QED.qed` and `sascorer.calculateScore` -- the same two functions
`comp_pmodock.py:370-372` calls to fill the columns every run is scored on -- and prints
the CSV's own columns beside them as a cross-check. That cross-check passes on all 15
seeds, so the stored columns and the runtime computation agree.

The tool is `benchmark/lead_seed_vs_constraints.py` (renamed from `lead_seed_vs_floor.py`,
whose name no longer described what it asks).

## The numbers under the new metric (job 471656)

All three lead Phase 2 roots, same 9 held-out tasks, budget 1000, 27 runs each.

| root | generator | score | no-improve | passers/run |
|---|---|---|---|---|
| `lead_m2m-463967` | **Mol2Mol** | **9.770** | 6/27 | 261.4 |
| `lead_reinvent-436089` | Reinvent RNN | 8.848 | 24/27 | 0.3 |
| `lead_reinvent_s128b32-442598` | Reinvent RNN | 8.833 | 25/27 | 0.2 |

**The RNN is still a null.** On 7 of its 9 tasks it produces zero molecules that clear
the filter, so its score is the seed molecules' docking scores. Dropping the floor did
not rescue it, because the RNN never failed on the floor -- it failed on similarity, and
that constraint is untouched.

One detail worth recording rather than smoothing over: on `jak2` [1] the RNN shows
`pass/run 1.0` at `sim(top1) 1.000` and a mean of 8.333 against a seed at 8.000. The only
molecule clearing the filter is the **seed itself, resampled**, and it scored 0.33
kcal/mol higher than its recorded value. That is oracle noise being counted as an
improvement -- consistent with `reports/2026-12-05-oracle-determinism/`, and a reminder
that differences of a few tenths on this metric are not signal.

**This settles the leaderboard lead row:** Mol2Mol, 9.770. `BEST_HPARAMS.md` no longer
says the choice is undecided.

## The metric has two independent implementations (job 471684)

`analyze_lead_screen.score_run(floor="seed")` filters on QED, SA, similarity **and**
`docking >= seed_ds`, then takes the max. `score_lead_qedsa.score_run_qedsa` filters on
the first three, takes the max, and falls back to the seed when that does not beat it.
Both equal `max(seed_ds, best passer)`, so they should agree exactly.

Compared on all **81** lead Phase 2 runs across the three roots: **largest absolute
disagreement 0.000e+00.** The now-primary number is computed the same way by two code
paths written months apart.

## Changes made

- `benchmark/lead_seed_vs_constraints.py` (+ `.slurm`), renamed and rewritten: checks
  every lead seed against every constraint, computing QED and raw SA from SMILES and
  cross-checking `actives.csv`.
- `reinvent4/tools/score_lead_qedsa.py`: the "NOT the benchmark metric" header is now
  the opposite, with the date and reason; new `--allow-partial-axes` so RNN configs
  (which have no `distance_threshold` or `temperature`) can be scored instead of
  silently dropped as unreadable.
- `reinvent4/slurm/score_lead_phase2.slurm`: the two rules swapped order. The new metric
  is table 1; the superseded rule is table 2, labelled as the one to use against the
  paper.
- `analyze_lead_grid.py`, `anova_lead_grid.py`, `select_lead_config.py` and two launchers:
  every "`floor=seed` is NOT the benchmark metric" note corrected. There is no stale
  claim of that form left in the tree.
- `BEST_HPARAMS.md`: the Mol2Mol row is now stated as the leaderboard lead row, and
  caveat 1 rewritten -- selection and reporting agree, the reward never had a floor, and
  the number has a second implementation.

Job **471697**: **405 passed, 1 skipped, 2 failed** in 60.14 s. The two failures are the
long-standing `test_paper_conformance.py` pair pointing at `saturn/` and
`genetic_chemllama/`, untouched here. Note that
`test_lead_constraints_include_the_docking_floor` still passes and **should**: the
constraint table is unchanged, and it is the scorers that select which constraints to
apply.

## Does this need reruns, or only rescorings? (audit, 2026-12-21)

Asked directly by the user. The question splits in two: does the floor change what a
**run does**, and does it change **which configuration validation picks**?

### Part 1 -- the floor never touched a run. Five checks, all negative.

| # | check | result |
|---|---|---|
| 1 | `reward_type` across every lead run ever executed | **`geam` on all 1,431 configs** (918 Mol2Mol validation, 432 RNN validation, 81 Phase 2). Not a sample -- every `config.json` was read |
| 2 | what `geam` is | `dock_norm * qed * sa_reward * similarity` (`comp_pmodock.py:401`). A smooth product, no per-target threshold |
| 3 | where the constraint dict (which holds the floor) is read | `comp_pmodock.py:424-428` **only**, inside `_hit_rewards`. Lead runs use `geam`, so that function is never called |
| 4 | runtime callers of `lead_constraints` / `constraints_for` / `HIT_DOCKING_THRESHOLDS` outside `tools/` and `tests/` | **none** |
| 5 | anything that could stop a run on score | every lead run is **single-stage** with `termination: simple`, `max_score: 1.0`. `geam` is a product of four factors each <= 1, so 1.0 is unreachable and runs are budget-bound. No warm-up stage anywhere (`_warmup` is `enabled: False` by default and scores similarity alone). `dock_gate` unset in all three lead configs |

So the floor lived entirely in the scoring layer. **Every existing lead run is bit-for-bit
the run it would have been had the floor never existed.** Nothing to rerun on these
grounds, for either generator, in either phase.

### Part 2 -- does validation now pick a different configuration?

This is the part that *could* force a rerun: if the new metric selects a config other
than the one Phase 2 was run at, the Phase 2 number is for the wrong config.

**Mol2Mol: no change.** Rescoring the full 48-combination grid under the new rule
(job 471713) puts `sigma=512, batch=32, dist=99999, temp=1.0, bucket=1000` at **rank 1,
9.511** -- exactly the configuration frozen in `30-` and run as job 463967. Selection and
reporting already agreed, and they still do.

**RNN: the grid cannot select anything, under either rule.** Under the new rule all 24
arms land between **6.717 and 6.750** -- a spread of **0.033 kcal/mol** against a
within-arm sd of ~1.15, so the entire grid spans **2.9 % of one standard deviation**. The
`pass/run` column is 0.3-0.4 at `sim(top1) = 1.000`: the only molecule clearing the filter
is the **seed itself, resampled**, and the arm-to-arm differences are that seed being
re-docked with oracle noise. Report 27 measured `5ht1b` moving more than 2 kcal/mol on
21.7 % of repeat dockings; 0.033 is far inside that.

Under the old rule the 24 arms tied at exactly 6.717 (100 % fallback). Dropping the floor
has moved the nominal argmax to `sigma=512, batch=64, bucket=1000`, and the two configs
actually taken to Phase 2 -- `436089` at `512/8/1000` and `442598` at `128/32/1000` --
now sit at 6.739 and 6.717, i.e. 0.011 and 0.033 below it.

**That nominal argmax is not a selection and should not be acted on.** Running it on the
test split would cost 27 runs to chase 0.033 kcal/mol, and would still return a null: at
0.3 passers per run the RNN produces essentially nothing that clears the similarity
floor, which is what it always failed on and which this change does not touch.

### Verdict

**Rescoring only. No reruns, for either generator, in either phase.**

| | validation | test |
|---|---|---|
| Mol2Mol | rescore (done, job 471713) -- same winner | rescore (done, job 471656) -- **9.770** |
| Reinvent RNN | rescore (done, job 471713) -- null under both rules | rescore (done, job 471656) -- **8.848** / **8.833**, both null |

The one judgement call in the above is the RNN's nominal argmax, which is recorded as an
open item rather than acted on, so that the choice is visible rather than silent.

## QED and SA stay in (decided 2026-12-21)

Asked whether QED and SA should follow the docking floor out of the filter, the user
said to leave them in. So the lead filter is final: **QED [0.60, 1.00], SA [1.00, 4.00],
similarity >= 0.60, and docking as the free objective.**

The consequence is accepted rather than fixed: **10 of the 15 lead tasks still have a
seed that fails the filter** (9 on QED, 1 on SA), so on those the fallback reports a
molecule the filter would reject. That is now a permanent property of the metric, not an
open question.

Because it is permanent, it should not depend on someone remembering to write it in a
caption. `score_lead_qedsa.py --by-task` now computes it and prints it:

```
  target  mol | runs full short |    mean      sd | no-improve | pass/run sim(top1) | seed ok?
   5ht1b    2 |    3    3     0 |  10.767   0.153 |    0/3     |    208.0     0.627 |       NO
    braf    0 |    3    3     0 |   9.500   0.346 |    2/3     |      2.0     0.608 |       NO
   ...
    jak2    0 |    3    3     0 |   9.200   0.200 |    0/3     |    571.3     0.671 |      yes

CAVEAT -- 7 of 9 task(s) have a SEED THAT FAILS THE FILTER, so on those the fallback
reports a molecule the filter would reject.
```

**7 of the 9 held-out tasks are marked.** The one that matters most is `fa7` [2]: it is
the only task that is *both* 3/3 no-improve *and* seed-fails-filter, so its reported
8.500 is entirely a value the filter rejects. It contributes a ninth of the headline
9.770 and measures nothing.

The marking comes from `benchmark.lead_seed_vs_constraints.seed_qualifies`, which reads
the same constraint dict the scorer filters on; a test pins that the two cannot drift,
and another pins that `fa7` [2] specifically is still flagged.

## Open items

- [x] **Decide whether QED and SA should also come out of the lead filter.** Decided
      2026-12-21: **leave them in.** The filter is final. The 10-of-15 consequence is
      accepted, and `--by-task` now prints it per task so it cannot be lost.
- [ ] **No test yet pins the two implementations' equivalence.** Job 471684 is a one-off
      script under `/mnt/weka`; it should be a unit test on synthetic histories so the
      two cannot silently diverge.
- [ ] **Rescore the validation grid under the new metric as the primary table.** Job
      463949 already has the numbers; what is missing is that `28-` and `29-` still
      present the superseded rule as the benchmark one.
- [ ] **Every lead caption needs its no-improve rate**, now 22 % for Mol2Mol on test
      rather than the old 48 % fallback, **and the seed-fails-filter count** (7 of 9 on
      the test split). The scorer prints both; what is missing is them reaching the
      figures and tables in `21-` and `28-`.
- [ ] **`fa7` [2] measures nothing and still counts for a ninth of the lead score.**
      3/3 no-improve and its seed fails the filter, so its 8.500 is a rejected molecule.
      Decide whether to report it, exclude it, or carry it with a mark.
- [ ] **9.770 still has no baseline.** No other method is scored on the lead test split.
- [ ] **The RNN's nominal argmax under the new rule is `sigma=512, batch=64,
      bucket=1000`, which has never been run on the test split.** Deliberately not run:
      the whole 24-arm grid spans 0.033 kcal/mol, 2.9 % of one within-arm sd, and the
      arm differences are the resampled seed re-docked under oracle noise. Recorded so
      the decision is visible. Revisit only if the RNN stops being a null.
