# From validation to the leaderboard — the plan and what it cost to decide

**Machine:** `arubani` (see `../MACHINES.md`). 2026-12-05.

**Status: in progress.** Decisions below are made; the runs they authorise are not all
submitted. Job ids appear beside anything that has actually run.

The goal: finish the validation (Phase 1) far enough to freeze a configuration per task,
run the test tasks (Phase 2) at those configurations, and put REINVENT4 rows into
`BEST_HPARAMS.md`, which is the leaderboard's source of truth. REINVENT4 had no row in
that table before this work.

## What the whole programme costs

From the measured aggregate ceiling of **16.18 oracle calls/s** on ~128 cores
(`05-oracle-saturation.md`) and the measured per-call costs of `02-sizing-pilots.md`
(hit 0.350 s, lead 1.38× hit, spec 14.7× hit):

| | runs | calls | ≈ full-machine hours |
|---|---|---|---|
| **Validation** hit | 36 | 108,000 | **done** — jobs `500294` + `500310` |
| **Validation** spec | 36 | 108,000 | **27–60** |
| **Validation** lead | 144 | 144,000 | 3.4 |
| **Test** hit | 50 | 150,000 | 2.6 |
| **Test** spec | 15 | 45,000 | 11–25 |
| **Test** lead Mol2Mol | 90 | 90,000 | 2.1 |
| **Test** lead LibInvent | 84 | 84,000 | 2.0 |

The spec ranges are wide and the wide end is not measured. The 14.7× came from a
single-worker pilot at `MAX_CONCURRENT_DOCKING=16`; spec's raw docking work is ~32× hit's
(4 docks per molecule, both receptors at exhaustiveness 8 against hit's 1), and on a
saturated machine contention may absorb less of that than it did in the pilot. Treat 27 h
as optimistic and 60 h as the planning number.

**The headline is the first and second rows together: the spec validation grid alone
costs more than the entire test programme.**

Budget is fixed at 3000 oracle calls by the benchmark (`task_metrics.py:76` — "Paper /
leaderboard reporting uses k=10 ... with oracle budget B=3000"). It is not a free
parameter here, so the "run it longer" response to the flat hit trajectory in
`06-phase1-hit-sweep-results.md` is an ablation, not something this programme can adopt.

## Decision 1 — spec's configuration is inherited from hit, not validated

**Taken by the user on 2026-12-05 with the costs above in hand.**

The spec grid is the *same three axes* as the hit grid — σ, `batch_size`,
`bucket_size` — and the hit sweep measured all three flat: ANOVA F = 0.81, p = 0.63, no
axis individually significant. Spending 27–60 full-machine hours to sweep axes that have
just failed to move anything, on the most expensive task in the benchmark, buys a more
expensive null at the price of the whole test programme.

So `BEST_HPARAMS.md` carries a REINVENT4 spec row of σ=128, `batch_size`=32,
`bucket_size`=25 — the hit pick — with an explicit marker that it was inherited.

**What this costs us, stated plainly: spec's optimum is unmeasured.** If spec's response
surface differs from hit's, this programme will not find out, and a reviewer is entitled
to ask. The defence is the measured cost ratio, not an argument that spec must behave
like hit. That is a different and weaker claim, and it is not being made.

## Decision 2 — the lead grid gains a diversity-filter axis, and it is not a cross product

**Taken by the user on 2026-12-05**: test `PenalizeSameSmiles` rather than assume either
way. Upstream documents it as the recommended filter for Mol2Mol, which is the generator
the lead task uses, while both lead configs ship `IdenticalMurckoScaffold`
(`10-hyperparameter-reference.md` §3, logged Open there).

**Reading the source first changed the design.**
`memories/penalize_same_smiles.py` is twenty lines, and its `update_score` touches only
`smiles_memory` and `penalty_multiplier`:

```python
for i in np.nonzero(mask)[0]:
    if smilies[i] in self.smiles_memory:
        scores[i] *= self.penalty_multiplier
    self.smiles_memory.add(smilies[i])
```

It never reads `bucket_size`, `minscore` or `scaffold_memory`. Upstream's own schema says
so in comments: `validation.py:33-34`, *"not needed for PenalizeSameSmiles"*.

Two consequences, and they point in opposite directions:

1. **Crossing `type` × `bucket_size` would have produced 24 duplicate runs.**
   `PenalizeSameSmiles` at `bucket_size` 25 is identical to it at 1000. A naive 96-combo
   grid wastes ~1.7 full-machine hours generating the same runs twice, and
   `reinvent4/tests/test_hparam_grids.py::test_filter_type_is_not_an_axis_beside_a_non_filling_bucket`
   exists precisely to catch this.
2. **`PenalizeSameSmiles` ignores `minscore`, so it is always active.** That is the
   opposite of what job `500292` measured for the Murcko filter, which was *completely
   inert* because not one of 300 molecules reached `minscore` 0.4. The two filters are
   not variants of each other; one is latent and one is not. This is the reason the arm
   is worth measuring at all.

So the lead sweep is **two grids, not one crossed grid**: the existing 48-combination
Murcko grid with its `bucket_size` axis live, plus a 24-combination `PenalizeSameSmiles`
grid with no `bucket_size` axis (σ × `batch_size` × `distance_threshold` × `temperature`).
72 combinations, no duplicates.

Worth noting that the existing test's stated rationale — *"the filter types differ only
in how a scaffold is computed before it is bucketed"* — is true of the scaffold filters
and **false of `PenalizeSameSmiles`**, which does not bucket. The split grid sidesteps
this without needing the test relaxed: neither grid has `type` and a non-filling
`bucket_size` as axes simultaneously, so both pass the test as written.

## WITHDRAWN — the oracle *does* run the paper's docking protocol

**An earlier version of this file claimed hit and lead were docked at the wrong
exhaustiveness. That claim was wrong and is withdrawn in full.**

It came from a subagent's text extraction of the paper's HTML. The HTML renders every
number twice — once as MathML presentation markup, once as a TeX `<annotation>` — so
plain tag-stripping turns "exhaustiveness 1" into "11" and "exhaustiveness 8" into "88".
The subagent noticed the "88" artifact and corrected for it, did not notice the same
artifact in "11", and I repeated the conclusion without checking the raw bytes.

The raw markup, read directly:

- `with low exhaustiveness ( 1</mn` — hit and lead
- `score computed at exhaustiveness 1`
- `scores from three independent runs at exhaustiveness 8` — spec
- Appendix H.1's title: *"Limited scoring-function precision at exhaustiveness 1"*

| task | paper | this oracle | |
|---|---|---|---|
| hit | exhaustiveness **1** | 1 (`DEFAULT_HIT_EXHAUSTIVENESS`) | ✓ |
| lead | exhaustiveness **1** | 1 | ✓ |
| spec | 3 runs at **8** | 3 repeats at 8 | ✓ |

**So the oracle matches the benchmark on all three, the hit sweep's 6.40 % is
leaderboard-comparable, and the cost model in the table above stands.** The lesson is
cheap to state and was nearly expensive: a claim that invalidates existing results
deserves primary-source verification before it is reported, not after.

## What the paper actually changes — the validation/test split

PMO-Dock holds out **14 of its 25 tasks**. Nothing in this repo encoded that, and
`04-experiment-plan.md`'s Phase 2 would have evaluated on validation tasks and reported
them as test numbers. The split is read off the leaderboard figure, whose columns name
every test task:

| category | test (held out) | validation (tuning) |
|---|---|---|
| hit (5) | `braf`, `jak2` | `parp1`, `fa7`, `5ht1b` |
| lead (15) | seed mol 2 of `parp1`/`fa7`/`5ht1b`; **all three** of `braf`, `jak2` | seed mols 0,1 of `parp1`/`fa7`/`5ht1b` |
| spec (5) | `4l00`, `5khw`, `7uyw` | `7uyt`, `5ut5` |

The lead split is by **(target, seed molecule)**, not by target. It now lives in
`benchmark/splits.py`, pinned by eleven tests in `benchmark/tests/test_splits.py`
(**job `500366`, 59 passed**).

**Two consequences for work already done:**

1. **Phase 2 shrinks from 239 runs to 56** — hit 2 targets × 10 seeds, lead 9 held-out
   pairs × 3 seeds at δ=0.6 only, spec 3 pairs × 3 seeds. δ=0.4 is a transfer study
   (Appendix F.3, which finds settings tuned at 0.4 do *not* transfer to 0.6), not a
   leaderboard column.
2. **The hit sweep is not yet a valid selection.** The protocol selects by *"mean
   performance on the other validation tasks in the same category"* — for hit that is
   parp1 **and** fa7 **and** 5ht1b. We swept parp1 alone, because
   `sweep_array.slurm` hard-coded it. The target is now overridable and refuses any
   non-validation target (verified: it refuses `braf`). **Job `500367`** is the fa7
   sweep, 12 combinations × 3 seeds; 5ht1b follows.

## The question that gates the lead sweep — job `500362`

Job `500292` scored **0 of 300** molecules against the lead constraints: `raw_vina`
maxed at 9.90 against parp1's floor of 10.00, so nothing cleared it. That pilot ran at
budget 300; the real lead budget is 1000.

**If the lead metric is still degenerate at 1000 calls, no grid design matters** — 72
combinations × 3 seeds would all score zero and the sweep would measure nothing. A
7-machine-hour sweep is not worth running on an unchecked assumption that the metric
moves, so it was checked first.

Job `500362` is that check: one Mol2Mol run, parp1, start molecule 0, sim threshold 0.6,
seed 0, **budget 1000** — the real one. Submitted 2026-12-05 via `smoke.slurm`, which was
parameterised with a `CONFIG` variable for the purpose (it already took `RUNNER`,
`TARGET`, `TASK_NAME` and `BUDGET`; only the config path was hardcoded to `hit.json`).

**Result: PASS — the lead metric is not degenerate.** Job `500362`, COMPLETED, 13:30
elapsed, 1000/1000 rows.

| | at 519 calls | **final, 1000 calls** |
|---|---|---|
| tier constraints (QED ≥ 0.6, SA ≤ 4, sim ≥ 0.6) | 467 / 519 (90 %) | **847 / 1000 (85 %)** |
| passing the paper's full H (tier **+** docking ≥ 10.0) | 0 | **3** |
| best `raw_vina` | 9.600 | **10.100** |
| within 0.5 of the floor (≥ 9.5) | — | 11 |

**The budget's second half is what crossed the floor.** At 519 calls nothing had cleared
10.00 and the honest reading was "degenerate"; by 1000 the run had produced three
qualifying molecules and a reported lead score of **10.100**. A mid-run read of this
pilot would have killed the lead sweep for the wrong reason — the Phase 0 lead pilot's
"0 of 300" was a budget artefact, not a ceiling.

So the lead sweep can discriminate: the metric is a real top-1 docking score rather than
the seed fallback. The margin is thin — 3 qualifying molecules out of 1000 — so arms will
separate on few molecules and the seed-fallback floor will catch weak configurations.

### What the paper says the lead metric is

Checked against [arXiv:2610.19011](https://arxiv.org/abs/2610.19011) §2.2 rather than
guessed from the code, because `benchmark/tasks.py` and
`genetic_chemllama/utils/compute_metrics.py` disagree and
`metric_lead_topk_mean` has **no callers and no tests anywhere in the repo**.

The paper's indicator is

> H(x) = 1 if QED ∈ [0.6, 1.0] **and** SA ∈ [1.0, 4.0] **and** s⁽ᵗ⁾(x) ≥ s_min(t) **and**
> sim(x, x₀) ≥ 0.6

— so **the docking floor IS one of four hard constraints**, and the reported score is
*"the highest docking score among generated molecules that satisfy every constraint in
H"*, i.e. top-1, not a top-k mean and not a hit rate. Budget 1000, three seeds.

Two consequences:

- **`benchmark/tasks.py:lead_constraints()` is right and `verify_phase0.py`'s change to
  use it was right.** The tier-only reading — which
  `genetic_chemllama/utils/compute_metrics.py` encodes, and which I had thought was the
  incumbents' convention — is **not** what the paper defines. `compute_metrics.py`'s lead
  entries omit the docking floor and do not match the paper.
- **Lead is not degenerate even at zero passers**, because the paper specifies a
  fallback: *"If no generated molecule satisfies the constraints, or if the best
  constrained score is worse than the seed's docking score, we report the seed's score."*
  But a sweep in which **no** configuration ever clears the floor reports the seed's
  score for every arm, and *that* is degenerate — it would measure nothing.

So the lead sweep is gated not on "is the metric continuous" but on **whether any
configuration can clear the docking floor at all** — which is precisely the question the
exhaustiveness discrepancy above puts in doubt.

## Hit validation sweep — the other two targets

The sweep had covered only `parp1`, because `sweep_array.slurm` hardcoded
`ORACLE_NAME=parp1`. It is now `ORACLE_NAME_OVERRIDE`-able, with a guard that refuses a
held-out test target outright (`benchmark/splits.py`), so a sweep cannot be pointed at
`braf` or `jak2` by accident. The guard fired correctly on both jobs:
`split check: fa7 is a hit validation target -- OK`.

| Target | Job | Shape | State |
|---|---|---|---|
| `parp1` | `500294` + `500310` | 12 combos x 3 seeds x 3000 | COMPLETED (F=0.81, p=0.627 — a null) |
| `fa7` | `500367` | `--array=0-3`, 32 CPUs each | RUNNING; shard 1 exit=0 at 01:22:14 |
| `5ht1b` | `500382` | `--array=0-3%3`, 32 CPUs each | RUNNING |

`500382` is throttled to three concurrent array tasks on purpose. The QOS `normal` cap is
`cpu=128`, and submitting `500367` as a full four-task array took the whole of it — which
left the conformance-test job `500371` queued behind a 2.5-hour sweep for want of 2 CPUs.
`%3` keeps 32 CPUs free for short jobs, at no cost to total throughput.

**Measured, not assumed:** shard 1 of `500367` ran 9 runs x 3000 calls in 4931 s —
**0.1826 s per oracle call** at 9 workers on 32 CPUs, against 0.43 s/call measured on
array `500310` at 16 CPUs / 3 workers. That is the number the lead and spec job shapes
should be sized from, not the older one.

### Conformance tests — VERIFIED

`benchmark/tests/test_paper_conformance.py` was committed (`fdd9410`) marked *not yet
run*. It has now run: **job `500371`, COMPLETED, 00:00:11, 81 passed.** Every constant
the paper fixes — exhaustiveness 1 for hit and lead, 3x8 for spec, the five `s_min`
values, `s_ref = 10.67`, the three constraint windows, the budgets — matches the code.
The exhaustiveness alarm is closed: the oracle was never off-protocol.

One tension is pinned rather than resolved: the spec metric defaults to `k=10`, which
`task_metrics.py` declares the leaderboard convention and Figure 19 plots, while S2.3's
formal objective is a max over the budget (top-1). The test fixes current behaviour so a
change has to be deliberate; it does not assert which is right.

## Hit configuration — frozen

All three hit validation sweeps are in. Every array task COMPLETED, every shard exited 0,
and all **108 runs have exactly 3000 history rows** — the budget invariant holds
end-to-end across the whole sweep, not just in unit tests.

| Target | Jobs | Elapsed | Runs |
|---|---|---|---|
| `parp1` | `500294` + `500310` | — | 36 |
| `fa7` | `500367` (array 0–3) | 01:22–01:24 per task | 36 |
| `5ht1b` | `500382` (array 0–3, `%3`) | 01:22–01:32 per task | 36 |

Scored and selected by job **`500398`** (`reinvent4/slurm/select_hit.slurm`), 8 seconds.

### Per-target hit rate, mean over 3 seeds, budget 3000

The three targets differ by an order of magnitude — `fa7` ~2 %, `parp1` ~6.5 %, `5ht1b`
~23 % — which is why the selection averages on a log scale and why a per-target winner is
meaningless. The per-target best is a different configuration each time (`parp1`
σ128/b32/bk25, `fa7` σ256/b32/bk3000, `5ht1b` σ256/b32/bk25); only `batch_size=32` is
common to all three.

### The selection

Mean over the three targets, as the protocol requires: best 10.79 %, worst 9.89 %, spread
0.90 points against a 1.38-point seed sd — **no selection justified** on that test. That
test is unpaired, though, and this design is paired: seed 0 of one combination and seed 0
of another on the same target share an RNG seed, and the seed effect is enormous. A
randomized complete block ANOVA on log hit rate (9 blocks = target × seed, 12 treatments,
`reinvent4/tools/anova_hit_sweep.py`) confirms it — block SS **105.35** against a residual
of **0.79**.

```
source                      df        SS        MS        F         p
sigma                        2    0.0054    0.0027     0.30    0.7411
batch_size                   1    0.0427    0.0427     4.73    0.0323  <-- significant
bucket_size                  1    0.0062    0.0062     0.68    0.4111
(no interaction significant; residual df 88, MS 0.0090)

batch_size   32: 6.777%   64: 6.513%   (1.041x)
```

**Frozen: `sigma=128`, `batch_size=32`, `bucket_size=3000`, reward `geam`** — in
`reinvent4/configs/hit.json` and `spec.json`, pinned by
`reinvent4/tests/test_frozen_hit_config.py` (job `500399`, 63 passed).

Two honest caveats, both recorded in `BEST_HPARAMS.md` rather than buried here:

1. **`batch_size` is weak.** p = 0.032 is nominal across seven effects and does not
   survive Bonferroni (0.0071). It is acted on because the direction was predicted in
   advance in `reinvent4/hit/hparams.yaml` — smaller batch buys more gradient steps per
   oracle call at a fixed budget — and because choosing 32 costs nothing. A 4 % relative
   gain is not itself a reportable finding.
2. **`sigma` and `bucket_size` are frozen on absence of evidence**, at the shipped
   config's values. `bucket_size=3000` equals the budget, so the Murcko bucket can never
   fill and the filter is inert by construction; that is what makes a null on it safe to
   act on rather than merely unmeasured.

## Phase 2 would have leaked the validation set — closed

Found while designing the lead sweep, not by looking for it. All three Phase 2 scripts
documented `--array=0-4`, one array index per target or antitarget pair, and in every
category that range spans the tasks the configuration is tuned on:

| | documented | actually held out |
|---|---|---|
| hit | `--array=0-4` (all five targets) | `3-4` — `braf`, `jak2` |
| spec | `--array=0-4` (all five pairs) | `2-4` — `4l00`, `5khw`, `7uyw` |
| lead | 5 targets x 3 mols x 2 thresholds = 90 runs | the 9 held-out pairs x δ=0.6 = 27 runs |

The experiment *plan* was corrected on 2026-12-05 (`04-experiment-plan.md` Phase 2); the
scripts that actually run were not. Submitted as documented, each would have reported
tuning tasks as leaderboard numbers, and **nothing in the output would have shown it** —
the results table would simply have had more columns than the leaderboard has.

`_phase2_common.sh` now carries `p2_assert_test_task`, the exact mirror of the guard the
sweep scripts carry, and all three Phase 2 scripts call it. Between them a run cannot land
on the wrong side of the split without a job exiting non-zero.

`phase2_lead_m2m.slurm` needed two further fixes: δ=0.4 is gone (appendix F.3's transfer
study, no leaderboard column), and its start molecules are read from `benchmark/splits.py`
rather than a hand-written list. **The lead split is by (target, molecule)**: `parp1` is a
validation *target* whose molecule 2 is a *test task*, so a guard keyed on the target
alone gets both of those wrong. `test_lead_guard_is_keyed_on_the_pair_not_the_target`
pins exactly that.

**VERIFIED: job `500402`, COMPLETED, 78 passed** (63 before these 15 guard tests).
Committed as `e96c7e0`, which was deliberately marked *not yet run* at the time.

## Lead validation sweep — screening first

`reinvent4/slurm/lead_sweep_array.slurm` is written and committed. The full grid was
**not** submitted, and the reason is a cost/feasibility argument rather than caution:

- 72 combinations x 6 validation tasks x 3 seeds x 1000 calls = **1.296M oracle calls**,
  ~22 full-machine hours at lead's measured 1.38x per-call cost.
- Job `500362` reached `raw_vina` 10.100 with **3 constraint-passers in 1000 calls** on
  `parp1`. If most arms produce zero passers, the lead metric — best docking among
  passers — is degenerate, and no grid size rescues a metric that is undefined.

So job **`500401`** screens first: one configuration, all six lead validation tasks, one
seed, 6000 calls. The grid is sized from what it finds. Walltime on the sweep script is
from job `500367`'s measured 0.1826 s/call at this same 32-CPU/9-worker shape scaled by
1.38x, not extrapolated from the 300-call pilot; `MAX_WORKERS` is capped at 9 by
Mol2Mol's 1809 MiB VRAM against the 40 GB card.

**`500401` is PENDING `(Priority)` and is being waited out, not routed around.** The node
filled immediately after the hit sweeps finished: `gauss` holds 100 CPUs on job `500204`,
3d20h into a 5-day limit, and `hrant` has 48 more across array `500388` (1-day limit, 18
minutes in). No `--partition` override, no `priority_a100` — the user has not asked for
premium, and the standing rule is that a long queue is reported and waited out.

## The lead screen does not reach its oracle budget — and raising the ceiling did not fix it

**Machine:** arubani. **Status: open.** The cause is identified and the detection is
verified; whether the task can reach budget at all is pending job `500428`.

Job `500401` reported `6 successful, 0 failed`, exit 0, no errors — and **every one of its
six runs stopped short of the 1000-call budget**: 164, 194, 320, 409, 517, 543 calls, 16%
to 54%, varying 3.3x between tasks. Nothing said so. The files simply had fewer rows than
they should.

The immediate cause is `max_steps`, which `set_budget` sets to
`ceil(budget / batch_size) * slack`. At slack 20 that is 640 steps, and 640 steps was the
binding constraint, not the budget. The de-novo hit sweep never noticed because its 108
runs all reached 3000 calls well inside the same net. Mol2Mol is different in kind: it
samples analogues of ONE start molecule, so it revisits molecules constantly, and a
**duplicate costs a step without costing budget** — the budget counts distinct canonical
SMILES, which is the benchmark's own convention, pinned to `saturn/oracles/oracle.py` and
tested in `test_budget_accounting.py`. So this is not an accounting bug. The accounting is
correct; the generator genuinely ran out of new molecules.

**Why this was worse than a short run.** `temperature` and `distance_threshold` are two of
the lead grid's five axes, and both change how often the generator repeats itself. The
effective budget would therefore have varied *with the hyperparameters under comparison*.
The lead metric is best docking among constraint-passers, which rises monotonically with
calls, so the sweep would have crowned whichever arm duplicated least and reported it as
optimization quality. The confound would have tracked the independent variable.

### The fix caught it; it did not cure it

`SEEDED_MAX_STEPS_SLACK = 200` (6400 steps, 10x) plus a post-run row-count check that
exits non-zero. Job **`500416`** re-ran the identical six runs under it:

| task | calls @ 640 steps (`500401`) | calls @ 6400 steps (`500416`) | ratio |
|---|---|---|---|
| parp1 mol 0 | 543 | **1000** | 1.84 |
| parp1 mol 1 | 194 | 446 | 2.30 |
| fa7 mol 0 | 409 | 875 | 2.14 |
| fa7 mol 1 | 517 | **1000** | 1.93 |
| 5ht1b mol 0 | 320 | 516 | 1.61 |
| 5ht1b mol 1 | 164 | 438 | 2.67 |

Ten times the steps bought between 1.6x and 2.7x the molecules. Two tasks reached budget;
four did not, and job `500416` **exited 1 and named all four** — the detection half works,
verified, not assumed.

Fitting `unique = a * steps^b` on these two points (crude: two points, one seed, and the
exponent is assumed constant, which the data do not establish) gives the steps each task
would need to reach 1000, and the wall time at `500416`'s observed rate:

| task | exponent b | steps to 1000 | est. wall per run |
|---|---|---|---|
| fa7 mol 0 | 0.330 | 9,600 | 5 h |
| parp1 mol 1 | 0.362 | 59,700 | 32 h |
| 5ht1b mol 1 | 0.427 | 44,300 | 24 h |
| 5ht1b mol 0 | 0.207 | 155,200 | 84 h |

Against a grid of 48 combinations x 6 tasks x 3 seeds, raising the ceiling further is not
a route. Note also that apparent per-call cost rose from 0.3347 s to **2.0762 s** between
the two jobs — not because docking slowed, but because most steps produced molecules
already scored. Per-call cost is not a constant for Mol2Mol; it is a function of the
duplication rate, and therefore of three of the grid's own axes.

### The screened corner is the worst corner in the grid, by construction

`exp-0` is `sigma=128, batch_size=32, distance_threshold=100, temperature=0.8,
bucket_size=25` — simultaneously the most restrictive setting of all three axes that
govern duplication. `lead/hparams.yaml` predicted this in writing before anything ran:
both lead configs declare a top-level `IdenticalMurckoScaffold` filter, Mol2Mol analogues
largely share the seed's Murcko scaffold, so at `bucket_size: 25` the run can receive
**zero training reward after ~25 of its 1000 molecules**. An agent with no gradient signal
never learns its way out of the start molecule's neighbourhood — which is precisely the
saturation observed.

So the screen measured the one combination the grid was built to expose as degenerate, and
the saturation may be an artifact of it rather than a property of the lead task. That is
cheaply testable and is what job **`500428`** (`--array=1,11%2`, 1 seed, 6 tasks each)
does:

- **`exp-1`** — `exp-0` with `bucket_size: 1000` and nothing else changed. Isolates the
  diversity filter as a single factor.
- **`exp-11`** — `sigma=128, batch=32, distance_threshold=99999, temperature=1.2,
  bucket_size=1000`: the most diverse corner reachable without changing sigma or batch.

If `exp-11` reaches 1000 on all six tasks, the metric is feasible somewhere in the grid and
the sweep is sized from that corner. If even `exp-11` saturates, the lead task at
delta=0.6 is structurally capped below its own benchmark budget on some start molecules,
and that is a finding about the benchmark that has to go to the user before any lead
leaderboard row is written. **Not yet known — `500428` is PENDING `(Priority)`.**

### The queue is GPU-bound, and the wait is days not hours

**Checked 2026-12-06, 6 h after submission.** `500428` is still `PENDING (Priority)`, and
the reason is not CPUs — `dgx` has **108 of 256 CPUs idle**. It is GPUs:

```
AllocTRES=cpu=148,mem=297.50G,gres/gpu=8      of  Gres=gpu:a100:8
```

**All 8 A100s are allocated.** `hrant` holds 8 of them across array `500417` (6 CPUs each,
5-day limits, 6-9 h elapsed) and `gauss` holds 100 CPUs on `500204` (9.5 h left of 5 days).
Mol2Mol needs a GPU, so there is no CPU-only shape that routes around this.

Worse, the pending queue is ahead of us on priority and will take the GPUs as they free:

| job | user | cpus | limit | priority | reason |
|---|---|---|---|---|---|
| `500231` | gauss | 100 | 12d12h | 517 | QOSMaxCpuPerUser |
| `500417_[8-15]` | hrant | 6 | 5d | 191 | Resources |
| `500418_[0-15]` | hrant | 6 | 7d | 191 | Priority |
| `500421` | undergrad | 4 | 20 min | 179 | Priority |
| **`500428_[1,11]`** | **gor** | **32** | **7 h** | **173** | **Priority** |

`squeue --start` estimates **2026-12-10T20:55** — four days out. That estimate is if
anything optimistic: 24 more `hrant` array tasks at priority 191 are queued for the same
8 GPUs, and `gauss` `500231` wants 100 CPUs for 12.5 days.

Reported and waited out, per the standing rule. No `--partition` override and no
`priority_a100` — the user has not authorised premium in advance. **This is the decision
to put to the user:** four days of queue is material to the programme's schedule, and
premium is the only lever, which only they can pull.

### Right-sized from measured usage, which does not help the queue

Auditing `500416` against its reservation:

| | reserved | used | efficiency |
|---|---|---|---|
| memory | 56 G | 10.67 GiB (MaxRSS 11189112K) | **19%** |
| CPU | 32 x 3.46 h = 110.8 CPU-h | 26.0 CPU-h | **23%** |

`--mem` is now **24G**, sized as 9 workers (the VRAM cap) x 1.78 GiB measured per run x
1.3. CPUs stay at 32: at the full sweep's 9 workers that is 18 CPUs docking plus
overhead, and 23% efficiency on a 6-worker *saturating* screen is weak evidence for
cutting them — a non-saturating run does far more docking per unit wall time.

This is correct practice, not a fix for the wait. The binding resource is the GPU, and no
reduction in CPU or memory obtains one sooner. `500428` was **not** resubmitted to pick up
the smaller reservation: SLURM priority includes job age, so cancelling and resubmitting
would reset the little queue position it has earned for no gain.

## Spec needs a different job shape, and the reason is GPU-hours not walltime

**Machine:** arubani. **Status: sized** — measured on jobs `500365` (24 cores) and `500431` (64 cores).

Job `500365` measured per-call cost by task category at 24 cores, `clients=2`, `batch=32`,
against a fixed molecule set so the numbers are a ratio rather than four unrelated
measurements:

| call type | s/call | vs hit |
|---|---|---|
| hit (parp1, exhaustiveness 1) | 0.3314 | 1x |
| spec on-target (6nzp, exh 8) | 1.7734 | 5.4x |
| antitarget (7uyt, exh 8 x3 repeats) | 4.0417 | 12.2x |
| antitarget (4l00, exh 8 x3 repeats) | 3.8715 | 11.7x |
| **one spec call** (6nzp + antitarget) | **5.65-5.82** | **~17x** |

An antitarget call is expensive twice over: exhaustiveness 8 against hit's 1, and three
repeats aggregated by `max`. The probe's own header warns the absolute s/call must not be
quoted as a throughput, because it was deliberately run at 24 cores to backfill. The ratio
is the deliverable.

Carried through to Phase 2:

| | runs | calls | wall at the 24-core shape |
|---|---|---|---|
| hit | 20 (2 targets x 10 seeds) | 60,000 | **5.5 h** |
| spec | 9 (3 antitargets x 3 seeds) | 27,000 | **42.3 h** |

**Spec is 7.7x hit in wall time while having 0.45x the runs.** That is the thing worth
designing around, and it is worse than it looks on this machine specifically: spec is
almost entirely CPU-bound on docking, yet the current shape (`--array=2-4`, each task 24
CPUs + 1 GPU, 3 seeds concurrent, 26 h limit) **holds a GPU for all 42.3 of those hours**.
The GPU is doing nothing but occasional sampling while 24 cores dock.

On a node whose eight A100s are the scarce resource — demonstrated directly by job
`500428` waiting days for one while 108 CPUs sat idle — that is the wrong shape. Spec
should buy its wall time with cores, which are available, instead of GPU-hours, which are
not. If docking scales with core count from 24 to 64, Phase 2 spec drops from ~42 to ~16
GPU-hours for the same work.

**It scales. Measured on job `500431`** — the same probe at 64 cores with the load scaled
to match (`CLIENTS=6`, 192 in flight against ~48 docking slots):

| call type | 24 cores | 64 cores | speedup | efficiency vs 2.67x cores |
|---|---|---|---|---|
| hit (parp1, exh 1) | 0.3314 | 0.1129 | 2.94x | 110% |
| spec on-target (6nzp) | 1.7734 | 0.6547 | 2.71x | 102% |
| antitarget (7uyt, x3) | 4.0417 | 1.5663 | 2.58x | 97% |
| antitarget (4l00, x3) | 3.8715 | 1.6528 | 2.34x | 88% |
| **one spec call** | **5.6449** | **2.3075** | **2.45x** | **92%** |

| shape | per array task | concurrent (128-CPU cap) | wall | GPU-hours |
|---|---|---|---|---|
| 24 cores | 14.11 h | 5 | 14.1 h | **42.3** |
| 64 cores | 5.77 h | 2 | 11.5 h | **17.3** |

2.4x fewer GPU-hours *and* less wall-clock. `phase2_spec.slurm` now asks
`--cpus-per-task=64` and `--time=9:00:00` (a 1.56x margin on the measurement, where the
old 26 h carried 1.84x on an estimate), and its usage line requires `--array=2-4%2`
because three 64-core tasks would be 192 against the cap of 128.

**Caveat, recorded because it weakens the number.** Core count and load shape were raised
together, so this measures a *shape*, not core count in isolation. The hit leg came out
super-linear at 110%, which means the 24-core point was somewhat under-fed and the true
core-only scaling is below these figures. The shape comparison is the one that governs the
choice of job size; 92% is not a scaling law and is not quoted as one.

**It also resolved an OUTSTANDING item in the script.** That note asked whether the
antitarget's 3-repeat leg costs much more than 3x the 6nzp leg, which would have required
*raising* the walltime. It is **2.28x**, below the 3x assumed — so the old 7.0 s/call was
24% high, and the correction went downward.

Tests after the change: **168 passed, 3 skipped, job `500435`.**

A useful incidental: `500431` is CPU-only (no `--gres`) and **started within 90 seconds**,
while `sbatch --test-only` projected `2026-12-30` for the same job at 24, 32, 48 and 64
cores. `--test-only` and `squeue --start` model priority order, not backfill. The
`2026-12-10` estimate recorded above for `500428` is therefore a pessimistic projection,
not a forecast; what is certain is the hard constraint (all 8 GPUs allocated), not the
date.

## Audit: is the hit validation sweep actually a valid selection?

**Machine:** arubani. Asked directly by the user on 2026-12-06. Audited on disk rather
than from the earlier write-ups.

### Verified, by reading the runs

| check | result |
|---|---|
| run count | **108** — 36 per target (12 combinations x 3 seeds) |
| targets present | `parp1`, `fa7`, `5ht1b` **only**; no `braf`/`jak2` anywhere |
| budget spent | **all 108 at exactly 3000 oracle calls**, no short run |
| `max_steps` binding? | no — 1880 steps at batch 32, 940 at batch 64, never reached |
| configurations | exactly the 12 distinct grid points, 9 runs each, read from `config.json` |
| budget recorded in config | 3000 in every run |

The earlier "120 history files" was this audit's own glob catching the 12 lead screens;
the hit sweep is 108. The configuration check reads `config.json`, not directory names,
which matters because sharded sweeps number `exp-N` within the shard.

**So the runs themselves are clean, and the split was not leaked.** Selection aggregates
by mean over all three validation targets, and both `select_hit_config.py` and
`anova_hit_sweep.py` exit 2 on a held-out target.

### Verified against the paper — and v2, not v1

Everything above was checked against **arXiv:2610.19011v2** (revised 2026-11-09), not the
v1 the earlier notes were written from. v2 changes two things:

| | v1 | v2 | our code |
|---|---|---|---|
| lead QED / SA | [0.5, 1.0] / [1.0, 5.0] | **[0.6, 1.0] / [1.0, 4.0]** | **[0.6, 1.0] / [1.0, 4.0]** — already v2 |
| specificity budget | not stated | **B = 3000** | 3000 — already matches |

`benchmark/tasks.py` was already on the v2 values, so neither change invalidates anything.
Unchanged in v2 and matching our code: hit `B=3000`, lead `B=1000`, hit QED [0.5,1.0] /
SA [1.0,5.0] with per-target docking floors, spec QED [0.4,1.0] / SA [1.0,4.0], the lead
similarity floor 0.6, seed counts 10/3/3, and the 11/14 validation/test split counts.

### What is NOT established — the honest answer

1. **The paper defines no REINVENT4 search space, because REINVENT4 is not one of its
   methods.** v2 names Saturn, GenMol, Genetic-guided GFlowNet and ChemLlama. Our 12-point
   grid over `sigma` x `batch_size` x `bucket_size` is therefore our own design, not
   conformance to a published one. That is legitimate — we are adding a method — but
   "matches the benchmark setup" can only mean the *protocol* here, never the grid. For
   scale, the paper's own methods swept 16 to 120 combinations; 12 is at the small end.

2. **The number of tuning seeds is NOT STATED in the paper.** We chose 3. The hit
   leaderboard will be 10-seed means, so the configuration is selected on a noisier
   statistic than the one it will be judged by. Nothing in the paper forbids this; nothing
   endorses it either.

3. **The leave-one-out question is NOT STATED.** Section 3.2 reads, in both v1 and v2
   verbatim: *"For a validation task, each configuration is scored by its mean performance
   on the other validation tasks in the same category, and the configuration with the
   highest mean is selected. That configuration is then used for every test task in the
   category."* The exclusion rule is defined for scoring **a validation task**. Which mean
   produces the single configuration used on the **test** tasks — all three validation
   targets, or leave-one-out — the paper does not say. We used all three, which is the
   natural reading, since a test task has no "other validation tasks" to exclude. **This
   is a question the paper's own authors can settle; the repo should not keep guessing.**

4. **The tuning oracle budget is NOT STATED.** We used 3000, the same as test.

### How much any of this actually matters

Less than items 1-4 make it sound. The blocked ANOVA found `batch_size` the only axis with
support, worth **1.041x**, at p=0.032 against a Bonferroni threshold of 0.0071 — and
`sigma` and `bucket_size` were null. So the twelve configurations are nearly
indistinguishable, and picking the wrong one costs about 4% of hit rate at the very worst.
A thin selection over a flat landscape is a weak result, not a wrong number. The caveats
belong in the write-up, which is where they are; they are not a reason to re-run.

The one change that would materially strengthen it is **more seeds, not more grid**, since
the limiting quantity is the seed noise (sd 1.38 against a 0.90 spread of means), not
coverage of the space.

## Also found, not yet acted on

- **`tests.slurm` ran only half the suite.** **Closed 2026-12-06.** It invoked
  `pytest reinvent4/tests` and nothing else, so `benchmark/tests` had never run under
  SLURM — including `test_paper_conformance.py` (budgets, seed counts and metrics against
  arXiv:2610.19011) and `test_splits.py` (the validation/test split itself). Every "tests
  pass" claimed from a SLURM job in this report therefore covered the REINVENT4 side only.
  Found by noticing that job `500429` reported 90 passed where the same suites report 168
  passed + 3 skipped. Now runs both: **168 passed, 3 skipped, verified on job `500430`**.

- ~~**The shipped configs do not hold the frozen hyper-parameters.**~~ **Closed
  2026-12-05.** `hit.json` and `spec.json` now carry `batch_size: 32` beside their
  existing `sigma: 128` / `bucket_size: 3000`, which is exactly what `BEST_HPARAMS.md`
  names, and `reinvent4/tests/test_frozen_hit_config.py` fails if they drift again. The
  original note read:
- **The shipped configs do not hold the frozen hyper-parameters.**
  `reinvent4/configs/hit.json` and `spec.json` both carry `batch_size: 64`,
  `bucket_size: 3000`, while the `BEST_HPARAMS.md` rows written today say 32 and 25
  (`exp-0`, the nominal best). Verified directly, not taken on report. A Phase 2 run
  launched today would have produced leaderboard rows at a configuration the table does
  not name. Worth noting that since the grid is a measured null, freezing the config's
  own shipped values would be at least as defensible as the nominal best, and avoids
  picking the maximum of twelve noisy means — that is a choice to make deliberately, not
  by letting the two drift apart.
- **The runner CLI cannot express σ / batch_size / bucket_size.** The only routes are the
  config JSON or an `--hparam_config` grid, and a grid file also flips the output path to
  the `-hparam` suffix. So freezing a configuration means editing the config files.

## Open

- [x] **The hit sweep covers all three validation targets, and the config is frozen.**
      parp1 (`500294`+`500310`), fa7 (`500367`), 5ht1b (`500382`); selected by job
      `500398`. See "Hit configuration — frozen" above.
- [ ] **Spec's validation tasks are `7uyt` and `5ut5`, not the test pairs.** The decision
      to inherit spec's config from hit stands, but if it is ever revisited, the sweep
      must run on those two and no others.
- [x] **Spec needs its own job shape.** **Done 2026-12-06.** 64 CPUs and 9 h, submitted
      `--array=2-4%2`; 42.3 GPU-hours down to 17.3. See "Spec needs a different job shape"
      above.
- [ ] **Should Phase 2 hit move to 64 cores too?** The same measurement covers it — a hit
      call is 0.3314 s at 24 cores and 0.1129 at 64 — so Phase 2 hit would go from 5.5
      GPU-hours to 1.9, and 24 cores is tight for its 10 concurrent runs (20 docking slots
      on 24 cores). **Deliberately not changed**, because the trade is not obviously worth
      it: two 64-core hit tasks are 128 CPUs, the entire QOS cap, so hit would then block
      everything else including the lead screen, where at 24 cores it uses 48 and leaves
      room. Saving 3.6 GPU-hours is not worth serialising the programme. A decision for
      the user, not a defect.
- [ ] Job `500362`'s verdict, and the lead sweep design that follows from it.
- [ ] Phase 2 job shapes — delegated to the experiment-designer against the measured
      ceiling; `02-sizing-pilots.md` recommends splitting spec into one job per
      antitarget pair rather than one 3.5-day reservation.
- [ ] **Can a lead run reach its 1000-call budget at all?** Four of six validation tasks
      did not, at 10x the step ceiling (`500416`). Job `500428` screens `exp-1` and
      `exp-11` to separate "artifact of the worst grid corner" from "structural cap on the
      task". **No lead sweep may be sized, and no lead leaderboard row written, until this
      is answered** — a metric computed over 438 calls is not comparable with one computed
      over 1000, and the shortfall correlates with the grid's own axes.
- [x] ~~**The lead sweep writes no per-`exp` `config.json`.**~~ **Wrong — withdrawn
      2026-12-06.** It does, at `reinvent_lead_runner.py:259`, beside `history.csv` in the
      seed directory, exactly where the hit runner puts it. The original note was written
      after listing `exp-0/` one level too shallow and seeing only `sim_thr-0.6/`. Reading
      the file confirms `exp-0` = `sigma=128, batch_size=32, temperature=0.8,
      distance_threshold=100, bucket_size=25, max_steps=6400`, which independently
      confirms the grid ordering derived from `extract_hparam_combinations`.
- [ ] REINVENT4's lead row in `BEST_HPARAMS.md` is `pending` and must not be filled from
      anything but a sweep result.
- [ ] `BEST_HPARAMS.md`'s "Grid → exp index" section is an empty heading. Any `exp-N` in
      the REINVENT4 rows is undecodable without it; the hit grid's order is recorded in
      `/nfs/dgx/raid/chem/gor/results/reinvent4/hit/2026-12-04-hparam/README.md` instead.

---

## The hit sweep ran three seeds where the paper fixes ten

**Machine:** `arubani`. **Date:** 2026-12-06. **Source:** arXiv:2610.19011v2 (revised
2026-11-09), full text fetched from `https://arxiv.org/html/2610.19011v2`.
**Verified by:** SLURM job `500436` — 170 passed, 3 skipped.

The user's challenge was that the hit validation seeds looked wrong. They are. This
supersedes the claim made one section above — *"the tuning seed count is not stated"* —
which was wrong. The paper states it, in the place where it states the oracle budget.

### What the paper says

Section 2.1, closing the hit-generation task definition immediately after `B = 3000`:

> We run each algorithm with ten random seeds and report the average metric.

Sections 2.2 and 2.3 carry the same sentence with **three** for lead optimization and for
specificity. Appendix E.1 restates the same counts as `|S| = 10` for hit and `|S| = 3`
for lead and specificity, for the bootstrap intervals.

The sentence sits in the **task definition**, not in the evaluation section. Nothing in
the paper licenses a smaller count for tuning: Appendix I.1 (*Hyperparameter Sweep
Details*) says only that sweeps were run "independently on every validation task" and
"all tuning was confined to validation tasks", leaving the per-run protocol to section 2.

### What we ran

| | paper | our hit sweep | our Phase 2 |
|---|---|---|---|
| seeds | 10 | **3** (0, 1, 2) | 10 — `phase2_hit.slurm:69` |
| budget | 3000 | 3000 | 3000 |

Confirmed on disk: every `history.csv` under `results/sweeps/hit-500367` and
`hit-500382` lives in `seed-0`, `seed-1` or `seed-2`, 24 of each per job. Jobs `500294`
and `500310` (parp1) are the same shape. 108 runs = 12 combinations × 3 targets × 3 seeds.

So the configuration frozen in `BEST_HPARAMS.md` was **selected on a three-seed mean and
will be reported as a ten-seed mean** — a different statistic, and the noisier one. Given
that the whole grid spans 0.90 points inside a 1.38-point seed sd, selecting on one third
of the seeds is exactly the condition under which a flat landscape gets ranked by noise.

### Why it was not caught

Two causes, both fixed:

1. **`benchmark/splits.py` named the constants `HIT_TEST_SEEDS` / `LEAD_TEST_SEEDS` /
   `SPEC_TEST_SEEDS`.** The `_TEST_` infix asserted something the paper does not: that
   the count binds test runs only. `sweep_array.slurm` then carried its own
   `SEEDS="${SEEDS:-0 1 2}"` default for *both* tasks it supports. Renamed to
   `HIT_SEEDS` / `LEAD_SEEDS` / `SPEC_SEEDS`, with the history in a comment.
2. **`test_paper_conformance.py` had no seed assertion at all.** It pinned
   exhaustiveness, budgets, constraints, thresholds and metrics — and the file's own
   docstring claims it holds "every constant the paper fixes". A budget test with no
   seed test checks half of "B calls × S seeds". Added
   `test_seed_counts` and `test_sweep_scripts_default_to_the_paper_seed_count`; the
   second reads the `#SBATCH` script itself, because that is the layer where it broke —
   the Python constants were right the whole time.

`sweep_array.slurm` now defaults per task: ten seeds for `hit`, three for `spec`.
`hit_sweep.slurm` (the parp1-only pilot behind `500294`/`500310`) is annotated as
superseded rather than changed; it is the record of what ran.

### What it costs to complete the grid

The existing 108 runs are not wasted — they are seeds 0–2 of the ten. Completing the
grid is a **seeds 3–9 pass**: 7 seeds × 12 combinations × 3 validation targets = **252
runs × 3000 calls = 756,000 hit oracle calls**.

Sized from measurement, not estimate. Job `500367` (fa7) ran 4 array tasks at 32 CPUs,
9 runs of 3000 calls each, in 1:22–1:24 per task; `500382` (5ht1b) in 1:22–1:32. That is
27,000 calls per ~1.4 h at 32 CPUs. The seeds-3–9 pass at `COMBOS_PER_TASK=1` is 7 runs
(21,000 calls) per array task, 12 tasks per target, 36 tasks:

| | value | basis |
|---|---|---|
| per array task | ~1.1 h | 21,000 calls at `500367`'s measured rate |
| concurrency | 4 | 32 CPUs × 4 = 128, the QOS `cpu` cap |
| waves | 9 | 36 tasks ÷ 4 |
| **wall-clock** | **~10 h** | 9 × 1.1 h, plus queue |

Submission, one per target (`ORACLE_NAME_OVERRIDE` is checked against
`benchmark/splits.py`, so a held-out target is refused):

```bash
COMBOS_PER_TASK=1 SEEDS="3 4 5 6 7 8 9" ORACLE_NAME_OVERRIDE=parp1 \
  sbatch --array=0-11%4 --time=3:00:00 reinvent4/slurm/sweep_array.slurm hit
```

**Submitted 2026-12-06** on the user's go-ahead, one array per validation target:
`500437` (parp1), `500438` (fa7), `500439` (5ht1b), each `--array=0-11%1 --time=3:00:00`.
All PENDING on `(Priority)`; all 8 A100s are held by other users, and `500428` (the lead
screen) has been pending since 2026-12-05. Each of these 36 tasks needs a card.

**Why `%1` per array and not `%4`.** The QOS caps the user at 128 CPUs, so at 32 CPUs per
task only four tasks run at once *in total*, across every job. A per-array `%N` cannot
express a global cap, and three arrays at `%4` would request twelve. `%1` each requests
three — explicitly under the cap, and deliberately one slot short of it, so `500428` keeps
a CPU slot and a GPU rather than being crowded out by work submitted after it. The lead
screen blocks the lead leaderboard row and has waited longest. The cost is wall-clock:
twelve waves of ~1.1 h, three arrays abreast, is ~13 h rather than ~10 h.

### What this does *not* change

- **The 108 runs already on disk are valid runs** — correct budget, correct constraints,
  correct targets, no leakage. They become seeds 0–2 of the full set, not a re-run.
- **Phase 2 was already right**: `phase2_hit.slurm` defaults to seeds 0–9,
  `phase2_lead_*.slurm` and `phase2_spec.slurm` to 0–2. The deviation was confined to
  the sweep.
- **Lead and specificity sweeps are unaffected.** `lead_sweep_array.slurm:87` defaults to
  three seeds, which is what sections 2.2 and 2.3 fix.

### Everything else re-checked against v2 in the same pass

| paper | ours | |
|---|---|---|
| hit `B = 3000`, QED [0.5, 1.0], SA [1.0, 5.0], exhaustiveness 1 | same | ok |
| per-target floors 10.0 / 8.50 / 8.7845 / 10.30 / 9.10 | same | ok |
| lead `B = 1000`, QED [0.6, 1.0], SA [1.0, 4.0], `sim ≥ 0.6`, metric top-1 | same | ok |
| spec `B = 3000`, QED [0.4, 1.0], SA [1.0, 4.0], `s(6NZP) ≥ 10.67` | same | ok |
| spec docking: 3 independent runs at exhaustiveness 8 | same | ok |
| spec objective written as `max` over molecules (section 2.3) | ours is **mean top-10** | **known tension, unresolved** |

The last row is not new, but v2 does not resolve it, and the paper is internally
inconsistent about it: section 2.3's formal objective is a max, while Figure 19's axis
label in Appendix F.4 reads "mean top-10 specificity score (delta)". We follow the
figure, and `test_spec_metric_k_is_ten_and_this_is_a_known_tension` pins the choice
rather than hiding it.

### Protocol questions the paper still does not settle

1. **The tuning oracle budget.** We use 3000 for hit, matching the task definition. The
   paper does not separately state a sweep budget.
2. **Which mean produces the test-task configuration.** Section 3.2 defines the
   exclusion rule for scoring *a validation task*: "each configuration is scored by its
   mean performance on the other validation tasks in the same category". For a test task
   there is no task to exclude. **Resolved by the user, 2026-12-06: the mean over all
   validation tasks in the category.** `tools/select_hit_config.py` already does this.
3. **REINVENT4's search space.** REINVENT4 is not one of the paper's four methods, so
   there is nothing to conform to. Our 12-point grid is our own design, and small beside
   the paper's own sweeps (Saturn 16, Genetic-GFN 9, ChemLlama 64, GenMol 120
   combinations — Appendix B). Conformance here can only mean the protocol.

### Open items this adds

- [ ] **Seeds 3–9 hit pass is queued, not finished** — `500437` / `500438` / `500439`,
      36 array tasks, all PENDING as of 2026-12-06. Until they land and are checked, the
      hit row in `BEST_HPARAMS.md` is selected on 3 of 10 seeds and must be described
      that way. Submitted is not run, and run is not verified.
- [ ] **Re-run `tools/select_hit_config.py` over all ten seeds** and compare the argmax
      with `exp-1`. If it moves, the blocked ANOVA in `BEST_HPARAMS.md` is re-run too;
      `batch_size` at F = 4.73, p = 0.032 is the only effect with any support and would
      not survive Bonferroni, so it is a live possibility that it moves.
- [ ] **Audit the other methods' sweeps for the same deviation.** `saturn/`, `genmol/`,
      `genetic_gfn/` and `genetic_chemllama/` were ported before this test existed. The
      new conformance tests only read `reinvent4/slurm/sweep_array.slurm`.
