# Phase 2: the Reinvent RNN on hit and spec, validation and test

**Machine:** `yerevann-cluster` (see `reports/MACHINES.md`). Partition `research`.

**Status:** submitted 2026-12-09, running. **No results yet.** Everything below the
"Submitted" section is a plan and a set of expectations, not a measurement.

## Goal

Produce the numbers an updated version of arXiv:2610.19011 would need for a REINVENT4
(Reinvent RNN) row on the **hit** and **spec** families: validation numbers on the
held-in tasks and test numbers on the held-out ones, all at one frozen configuration.

Lead is deliberately not part of this. `06-reinvent-rnn-lead-pilot.md` established that
the RNN cannot do the lead task at this budget — three of six validation leads are
unrepresentable in its 34-token vocabulary, and on the three that run the best Tanimoto
to the lead across 2997 molecules was 0.300 against a 0.6 threshold. A REINVENT4 lead row
needs the Mol2Mol transformer, which is a different model; see that report and the
leaderboard-naming item in `00-overview.md`.

## What already existed, and what was missing

| Piece | Before today | Now |
|---|---|---|
| Hit validation | **done** — 360 runs, 12 combinations × 3 targets × seeds 0–9, jobs `426193`/`426194`/`426195`, analysed as `428498` | unchanged; see `07-hit-sweep-at-ten-seeds.md` |
| Hit test | never submitted | **job `428510`**, array 3–4 |
| Spec validation | **never run in any form** | **job `428511`**, array 0–1 |
| Spec test | never submitted | **job `428512`**, array 2–4, gated on `428511` |

Spec is the gap worth naming plainly. Its row in `BEST_HPARAMS.md` was inherited from hit
rather than swept, which was a cost decision — but the consequence was that **no spec run
at full budget has ever completed on any machine**. The only spec run in the repo's
history is job `500291` on `arubani`, at budget 300, on one of the five pairs. Every
sizing number for spec descends from that one run.

## Two defects found before anything was submitted

**1. Both Phase 2 launchers would have died at second one.** `phase2_hit.slurm` and
`phase2_spec.slurm` each asserted the frozen configuration as
`p2_assert_frozen_config "$CONFIG" 128 32 25` — `bucket_size` **25**, while `hit.json`
and `spec.json` have held **3000** since the 2026-12-05 selection moved from `exp-0` to
`exp-1`. The guard was doing its job; the value written into it was the stale one. Fixed
in both files with a dated comment.

This is the same class of drift the guard was built for, and it is worth noting *which
direction* it failed in: loudly, before any docking, rather than by quietly producing
leaderboard rows at a configuration nobody chose. `test_frozen_hit_config.py` pins the
configs against `BEST_HPARAMS.md` but has never checked the launchers' assertion
arguments, which is why this sat undetected. **Not fixed** — see Open items.

**2. The spec throttle was sized for the wrong machine.** `phase2_spec.slurm` said
`--array=2-4%2` is "REQUIRED", because three 64-CPU tasks would be 192 against a QOS cap
of `cpu=128`. That cap is `arubani`'s. Here `sacctmgr show qos` gives the `researcher`
QOS no CPU limit at all — the binding constraint is `gres/gpu=14` — and `sinfo -p
research` shows 8 nodes of 224 cores with roughly 1100 idle. All three tasks fit in one
wave. The usage line now carries both machines and says to re-check rather than trust it.

## What was added

`reinvent4/slurm/validate_spec.slurm` — spec validation at the frozen configuration, two
array tasks (`6nzp_7uyt`, `6nzp_5ut5`), 3 seeds each, budget 3000. It is **not** a
hyperparameter sweep: spec's grid is still deliberately unrun, and the 360-run hit result
makes it less attractive than ever, since no axis of that grid moves the hit rate at all.
Six runs at the frozen configuration cost about an eighth of a sweep and answer a
different, currently-unanswered question — what REINVENT4 scores on spec's held-in tasks.

`reinvent4/tools/score_phase2.py` + `reinvent4/slurm/score_phase2.slurm` — there was no
tool anywhere in the repo that turned a Phase 2 tree into reportable numbers. It applies
the right metric per category (`metric_hit_rate` for hit, dividing by the **budget**;
`metric_spec_margin_topk_mean` at k=10 for spec — there is no hit rate for spec), asserts
the split by positive membership before scoring anything, and refuses to average in a
history that is not exactly `--budget` rows. Smoke-tested as job `428521` against the
still-running `428511` tree: it correctly reported every run as short and exited 1.

**The tests caught a real bug in it before any real data reached it.**
`compute_binary_hits` writes its per-row result to a column named `hit`, while
`metric_hit_rate` reads one named `score`; relying on either default raises
`KeyError: "Missing required columns: ['score']"`. The spec path was unaffected, so the
smoke test above passed while the hit path was broken — it would have crashed on
`428510`'s output after the job had spent 60,000 oracle calls. Both names are now passed
explicitly, as `analyze_sweep.py:70-76` already did.

`reinvent4/tests/test_score_phase2.py` — five tests on the two things that could go wrong
invisibly: scoring the wrong side of the split (four parametrised cases), accepting an
unrecognised name, and averaging in a truncated run. The arithmetic is not re-tested,
because duplicating those thresholds in a test is the mistake `constraints_for`'s
docstring warns about.

`reinvent4/tests/test_frozen_hit_config.py` — three more tests, greping each launcher's
`p2_assert_frozen_config` arguments against `FROZEN`. This is the check whose absence let
defect 1 survive.

`_phase2_common.sh` gained `p2_assert_validation_task`, the mirror of the Phase 2 guard.
It checks **positive membership** in the validation tuple rather than negating
`is_test_task`, because `is_test_task` returns `False` for an antitarget it has never
heard of — so a typo would pass a negated check and be reported as a validation number.

## Submitted

| Job | Script | Shape | Runs × budget | Reservation |
|---|---|---|---|---|
| `428510` | `phase2_hit.slurm --array=3-4` | braf, jak2 — 1 task per target, 10 seeds inside | 20 × 3000 = 60,000 | 24 CPU, 32G, 1 GPU, 5 h |
| `428511` | `validate_spec.slurm --array=0-1` | 6nzp_7uyt, 6nzp_5ut5 — 3 seeds each | 6 × 3000 = 18,000 | 64 CPU, 24G, 1 GPU, 9 h |
| `428512` | `phase2_spec.slurm --array=2-4` | 6nzp_7uyw, 6nzp_4l00, 6nzp_5khw — 3 seeds each | 9 × 3000 = 27,000 | 64 CPU, 24G, 1 GPU, 9 h |

**105,000 oracle calls in all**, 7 GPUs at peak against the cap of 14.

**Why `428512` is gated on `afterok:428511`.** The spec test runs are the single most
expensive thing in the benchmark — 27,000 calls at roughly 14.7× hit's per-call cost —
and no spec run at full budget has ever finished. If the frozen configuration turns out
to score nothing on spec, or if a full-budget spec run has a failure mode that a
budget-300 run never showed, it is much better to discover that on the 18,000-call
validation job than on the leaderboard job. The dependency costs one wave of wall-clock
and protects 27,000 calls. It is not a protocol requirement: the configuration is already
frozen, so validation here is reporting, not selection.

## Expectations, recorded in advance so they can be wrong

- Hit test, braf and jak2, should land in the same order as the validation targets'
  spread — single-digit percent. **Neither has ever been run**, which is why
  `phase2_hit.slurm` reserves 5 h rather than the measured 2.8.
- Spec per-call cost should be near 2.3075 s at 64 cores, giving ~5.8 h per task. That
  figure descends from job `500291` and a core-count extrapolation, not from a completed
  spec run. The `p2_verify` block prints measured s/call; **re-size from it.**
- The spec score may well be near zero. `comp_pmodock.py` scores spec on a joint
  constraint that includes an antitarget penalty, and nothing in this repo has ever
  measured REINVENT4 against it at full budget.

## Results: the first PMO-Dock numbers for the Reinvent RNN

All runs below passed `p2_verify` — exactly the expected number of `history.csv` files,
every one with exactly 3000 rows and a `config.json` beside it — and were scored by
`reinvent4/tools/score_phase2.py` under SLURM.

### Hit, test split (job `428510`, scored as job `429048`)

Budget 3000, seeds 0-9, frozen configuration `sigma=128 batch_size=32 bucket_size=3000`.
Metric: `metric_hit_rate`, percent of the **budget** that satisfies
`constraints_for("hit", target)`.

| Task | Seeds | Mean hit rate % | sd |
|---|---|---|---|
| `braf` | 10 | **2.623** | 0.348 |
| `jak2` | 10 | **10.260** | 0.528 |
| mean over tasks | | **6.442** | |

Per seed, `braf`: 2.47 3.57 2.60 2.40 2.43 2.77 2.50 2.43 2.53 2.53.
Per seed, `jak2`: 10.30 9.87 11.53 10.33 10.47 10.03 9.97 9.53 10.20 10.37.

**This lands inside the validation spread and is not a surprise.** The three validation
targets ran 2 % (`fa7`) to 24 % (`5ht1b`); `braf` at 2.6 % and `jak2` at 10.3 % sit
within it.

> **Made precise, 2026-12-11.** "2 % to 24 %" named no configuration and no job, which by
> this project's own rule makes it not a result. Job `442517` prints the hit validation
> grid cell by cell: at the frozen configuration the three targets run **1.917 %**
> (`fa7`) to **24.617 %** (`5ht1b`), mean 10.961 %. `braf` 2.623 % and `jak2` 10.260 % do
> sit inside that range, so the sentence above survives being made exact. See `18-`. The seed-to-seed sd is small relative to the between-target gap — 0.35 and
0.53 points against a 7.6-point difference between the two test targets — which is the
same pattern the 360-run validation sweep showed and the reason that sweep was blocked on
target x seed.

### Spec, validation split (job `428511`, scored as job `429049`)

Budget 3000, seeds 0-2. Metric: `metric_spec_margin_topk_mean` at k=10 — the mean over
the top 10 molecules of (docking - antitarget_docking). **There is no hit rate for
spec**; a molecule that docks superbly against both 6nzp and the antitarget scores zero
margin, which is the entire point of the task.

| Task | Seeds | Mean top-10 margin | sd |
|---|---|---|---|
| `6nzp_5ut5` | 3 | **2.553** | 0.059 |
| `6nzp_7uyt` | 3 | **1.793** | 0.197 |
| mean over tasks | | **2.173** | |

Per seed, `5ut5`: 2.53 2.62 2.51. Per seed, `7uyt`: 2.02 1.70 1.66.

**The advance expectation that "the spec score may well be near zero" was wrong.** It was
written because nothing in this repo had measured REINVENT4 against the joint spec
constraint at full budget, and the only prior spec run anywhere was job `500291` at
budget 300. A mean margin of 2.17 kcal/mol is a real separation, not noise: the smallest
per-seed value, 1.66, is more than eight sds above zero on its own task. Recording the
expectation was still right; it is how a guess gets caught.

These are validation numbers and **do not go on the leaderboard**. The configuration was
already frozen before they were produced, so they are reporting, not selection — which is
also why `spec-validation-428511` is deliberately not named `spec-428511`.

### Spec, test split (job `428512`, scored as job `429060`)

Budget 3000, seeds 0-2, same frozen configuration. All three array tasks COMPLETED; all
9 histories verified at exactly 3000 rows.

| Task | Seeds | Mean top-10 margin | sd | Per seed |
|---|---|---|---|---|
| `6nzp_4l00` | 3 | **2.980** | 0.128 | 2.84 3.01 3.09 |
| `6nzp_5khw` | 3 | **2.140** | 0.052 | 2.11 2.11 2.20 |
| `6nzp_7uyw` | 3 | **2.143** | 0.085 | 2.08 2.11 2.24 |
| mean over tasks | | **2.421** | | |

**The test split scores slightly higher than validation** — 2.421 against 2.173 — which is
the opposite of the usual direction and worth stating plainly rather than passing over.
Nothing was selected on the validation antitargets, so there is no overfitting for the
test split to expose; the two sets are simply different antitargets of differing
difficulty. `6nzp_4l00` at 2.980 is the easiest task in either split and `6nzp_7uyt` at
1.793 the hardest. With three seeds per task and two or three tasks per split, the
difference between the split means is not something this design can call significant.

Seed variability is strikingly low across all five spec tasks — sds of 0.052 to 0.197
against means near 2. Spec is a far more reproducible task than hit, where `5ht1b` alone
carried an sd of 3.4 to 4.4 points.

### Measured cost, and the walltime re-size this calls for

The `p2_verify` sizing block, which is why it prints these:

| Job | Array task | CPUs | Wall | s/call | calls/s | CPU util | MaxRSS | Reserved |
|---|---|---|---|---|---|---|---|---|
| `428510_3` | `braf` | 24 | 4284 s | 0.1428 | 7.00 | 79.5 % | 17.7 G | 5 h, 32 G |
| `428510_4` | `jak2` | 24 | 5313 s | 0.1771 | 5.65 | 78.7 % | 15.5 G | 5 h, 32 G |
| `428511_0` | `6nzp_7uyt` | 64 | 17939 s | 1.9932 | 0.50 | 82.3 % | 7.9 G | 9 h, 24 G |
| `428511_1` | `6nzp_5ut5` | 64 | 18048 s | 2.0053 | 0.50 | 84.5 % | 7.3 G | 9 h, 24 G |
| `428512_2` | `6nzp_7uyw` | 64 | 18009 s | 2.0010 | 0.50 | 81.1 % | 7.4 G | 9 h, 24 G |
| `428512_3` | `6nzp_4l00` | 64 | 17809 s | 1.9788 | 0.51 | 85.1 % | 7.3 G | 9 h, 24 G |
| `428512_4` | `6nzp_5khw` | 64 | 15410 s | 1.7122 | 0.58 | 83.8 % | 10.2 G | 9 h, 24 G |

**Utilisation is good.** 79-85 % against the 54.5 % that array `500310` managed on the
same benchmark; cores are not being held idle.

**The advance spec estimate was close.** 2.3075 s/call was extrapolated from job `500291`
by core count; measured is 1.71-2.01 s/call, so the extrapolation was 15-35 %
conservative. That is the right direction to be wrong in, but it is now measured and
should be replaced.

Re-size, at roughly 1.7x the longest measured run:

- `phase2_hit.slurm`: **5 h -> 2 h 30 m**, and 32 G -> 24 G (peak 17.7 G).
- `phase2_spec.slurm`, `validate_spec.slurm`: **9 h -> 6 h 30 m**; memory stays at 24 G
  (peak 10.2 G leaves less headroom in relative terms than it looks, and 428512_2/3 have
  not reported MaxRSS yet).

These are **not yet applied** to the scripts.


## Open items

- [x] **Hit test and spec validation are collected, verified and scored** (2026-12-09,
      jobs `429048` / `429049`). See the Results section above.
- [x] **Spec test `428512` is finished, verified and scored** (2026-12-09, job `429060`).
      Mean top-10 margin 2.421 over the three test antitargets.
- [x] **Launcher assertions are now pinned by a test** (2026-12-09), greping each
      launcher's `p2_assert_frozen_config` arguments against `FROZEN`.
- [ ] Apply the re-sized `--time` and `--mem` worked out in Results above. The numbers
      are measured; the `#SBATCH` lines still carry the pre-measurement guesses.
- [ ] Decide the leaderboard naming policy (`06-`) — these jobs produce
      `REINVENT4-Reinvent` rows for hit and spec; lead would be `REINVENT4-Mol2Mol`.
