# Porting the REINVENT4 experiments back to yerevann-cluster

**Machine:** `yerevann-cluster`. **Status:** in-progress — 2026-12-26.

## Goal

`reports/2026-12-04-arubani-port/11-porting-the-experiments.md` built a machine-profile
mechanism on `arubani` and said plainly that it had never been exercised on a second
machine, so "the first run elsewhere is the test". This is that run. The question is
whether the designed experiments (A: finish the hit grid, B: the lead generator sweep,
C: the lead mechanism screen) can be run here, and what the port breaks on the way.

## Outcome

The port's prediction was right: it broke immediately, twice, both times in the shared
mechanism rather than in anything machine-specific, and both times **silently**. Both are
fixed and the fixes are in this branch. `preflight.sh` now passes with 0 failures.

The smoke run passed Phase 0 (job `426160`), and experiments A, B and C were submitted.
**Phase 1 now has its first real results**, analysed in `report.html`: with `sigma` held
at 128, neither `batch_size` (F=2.08, p=0.153) nor `bucket_size` (F=0.01, p=0.932) moves
the hit rate over 120 runs in 30 target x seed blocks, and the data bound either effect
below about 5% relative. Target and seed account for 99.6% of the variance. `sigma`
itself is still unmeasured — the grid is traversed in order and only its first four
combinations have finished.

**The Mol2Mol lead grid has a feasibility constraint, found 2026-12-17** across four
single-factor boundary probes (jobs 451748, 452258, 452799). Half of its 48 combinations
— every one with `batch_size=32` — cannot spend the benchmark's 1,000-call budget: those
runs stop on `max_steps` at 408–957 calls, because batch 32 takes 6,400 gradient updates
against batch 64's 3,200 over the same 204,800 sampled molecules, and the agent collapses
onto molecules the oracle has already scored. `temperature`, `distance_threshold` and
`bucket_size` are not involved. The 24 feasible combinations ran as job 453185 (432 runs,
~6 h wall); what to do with the other 24 is an open scope decision. See `25-`.

**The grid has landed and been analysed (job 453185, 2026-12-17).** Its largest result
is one the probes could not have found, because every probe held `sigma` at 128:
**`sigma=512` spends 216 of 216 budgets** where `sigma=128` loses 26 of 190, and runs
about 3x cheaper per oracle call. It does not improve the lead score — `sigma` is null
at p=0.85 — it makes the run comparable at all. Of the four axes tested, only
`temperature` moves the score (F=3.92, p=0.0206, best at 1.0), and that does not survive
a Bonferroni correction over the 15 terms tested. 48% of full-budget runs still fall
back to their seed's docking score. See `26-`.

**The other 24 combinations are running (job 461750, submitted 2026-12-17).** The
"open scope decision" above was closed by the user, against my recommendation: *"We had
a full hparam grid which we should run our validation through."* Narrowing the grid was
my error — the justification for skipping the `batch_size=32` half rested on four probes
that all held `sigma` at 128, and `sigma` turned out to be the axis that controls budget
spend. All 48 combinations x 6 validation tasks x 3 seeds = **864 runs** will therefore
exist. `461750` is still running as of 2026-12-18.

**The shard shape was re-measured and the replicates exposed something larger
(2026-12-18, jobs 461819/461820).** The launcher's 9-worker cap turns out to be
A100-40GB arithmetic applied to an 80 GB H100: 18 workers fit with room to spare and run
a `sigma=128` shard **22 % faster on the same allocation**, while the same change makes a
`sigma=512` shard **36 % slower** by starving it of CPU. The binding quantity is CPUs per
worker (~3.6), not workers per GPU. But the determinism check those arms were carrying
failed: **0 of 54 runs reproduced the grid byte for byte.** The cause is not the worker
count — two arms at *identical* worker count diverge just as much — it is the documented
`obabel` `gen_3d` nondeterminism (`reports/2026-12-05-oracle-determinism/`). The
generator is exact: SMILES, QED, SA and similarity agree on **every** molecule compared.
What is new is the magnitude. On 2,140 repeat dockings, `parp1` reproduces the recorded
bound almost exactly (mean 0.185, max 1.40 kcal/mol), but **`5ht1b` moves by more than 2
kcal/mol on 21.7 % of dockings, with a tail to 37.8** — which both explains the
long-standing "`5ht1b` seed variance" item and means the grid's blocked ANOVA rests on
an equal-variance assumption that is measurably false. See `27-`.

**The shape decision was confirmed on the half it was extrapolated to (2026-12-19, job
461916).** Both test arms had been `batch_size=64`; everything left to run is
`batch_size=32`. Measured on real oracle calls, 18 workers gives **1.24x
temperature-matched** on `batch_size=32`, against 1.29x on `batch_size=64` — mean shard
wall 5 h 47 m down to 4 h 28 m. A second result fell out of it: of the ten
`sigma=128`/`batch=32` shards now measured, the only two losing 14 of 18 runs to the
budget guard are the two `temperature=0.8` arms, every other arm losing 9 or 10. That
reproduces the `temperature`-to-short-run association from `26-` on a separate half of
the grid, as a count rather than an F test. It does not rescue the *score* claim for
`temperature`. See `27-`.

**The grid is complete: 48 configurations, 864 runs, scored together (2026-12-19, jobs
462971 and 462976).** The result is about feasibility, not score. The `batch_size=32`
half is **not** uniformly infeasible, which is what narrowing the grid assumed: it
splits on `sigma`. At `sigma=128` it loses **59.7 %** of its runs to the budget guard;
at `sigma=512` it loses **3.2 %**, finishing a shard in 1 h 37 m - 2 h 58 m. That
quarter of the space was never run before 461750 and it works. Meanwhile the benchmark
metric separates nothing: over the 22 arms where all 18 runs spent the budget, the lead
score spans 7.911 to 8.978 against a within-arm sd of ~2.1, and the largest per-axis
marginal gap is 0.49. The F table (462976) reports `sigma`, `batch_size` and
`sigma x batch_size` as significant and **none of it should be read as an effect on
score**: cells run 3-18 runs, 129 of the 162 exclusions fall in one cell so the
surviving runs there are a selected subsample, one SS term comes out negative, the
equal-variance assumption across blocks is measurably false, and 53 % of the scored runs
are fallback. The one axis effect larger than its noise is H-passers per run:
`sigma=128` 2.20 against `sigma=512` 5.18 — not the benchmark metric. So `sigma=512` is
settled by feasibility and the other four axes are free, which makes the tie-break a
decision rather than a measurement. See `28-`.

**Rescored on the user's QED+SA rule (2026-12-19, job 463926).** Asked to filter on QED
and SA alone and take top-1 docking with the seed as a floor, the metric behaves
completely differently: **2 runs in 864 fail to beat their seed**, against 53 % fallback
under the benchmark rule, and passers go from under 10 per run to 375-692. The hit
docking floor was the whole of the fallback problem. The ranking is then clean — the top
**14** arms are all `sigma=512`, the best is `sigma=512`/`batch=32`/`dist=99999`/
`temp=1.0`/`bucket=25` at **10.289 ± 1.570** (centred **+0.406 ± 0.535**), and `sigma`
is the one axis with a real marginal (±0.129, gap 0.258) with `temperature=0.8`
measurably the worst level and `distance_threshold` null to three decimals. Nine arms
tie within one standard error and all nine are `sigma=512`. **The catch: the molecules
this rule reports average 0.551 ECFP4 similarity to their seed and not one of the 48
arms clears the task's own 0.6 floor** — dropping similarity from the filter is most of
what makes the metric discriminate. See `29-`.

**Similarity put back in the filter, on the user's decision (2026-12-19, job 463949).**
With QED + SA + similarity >= 0.60 and still no docking floor, fallback settles at
**86 of 864 (10 %)** — the hit floor really was the whole of the 53 %. But the answer
changes: **`sigma` goes null** (marginal gap 0.012, against 0.258 without similarity)
and **`temperature` becomes the strongest axis** (gap 0.499, best at 1.0), with
`batch_size=64` and `bucket_size=1000` rising out of the noise and
`distance_threshold` null under both. Within-arm noise more than doubles (mean centred
sd 0.570 → 1.390) because passers halve, so **17 arms now tie at one standard error**
and arms move a mean of 12.6 places of 48 between the two filters — the QED+SA-only
winner falls to rank 27. The best arm is `sigma=512`/`batch=32`/`dist=99999`/`temp=1.0`/
`bucket=1000` at **9.511 ± 1.628** (centred +0.550 ± 1.031, 18/18 full budget). The one
claim robust to the filter choice is `temperature=1.0` best and `0.8` worst. See `29-`.

**The lead row is frozen and Phase 2 is running (2026-12-19, job 463967).** On the
user's instruction the Mol2Mol lead configuration is `sigma=512`, `batch_size=32`,
`distance_threshold=99999`, `temperature=1.0`, `bucket_size=1000` — job 463949's argmax
at 9.511 ± 1.628, 18/18 full budget. It is held in a new
`reinvent4/configs/lead_m2m_frozen.json`, recorded in `BEST_HPARAMS.md` as a second lead
row (note ¶, beside the RNN row, which is a measured null), and pinned by 7 new tests in
`reinvent4/tests/test_frozen_lead_m2m_config.py` that fail if the config, the launcher's
runtime guard and the table ever disagree. **Only `temperature=1.0` and `sigma=512` rest
on evidence** — the first because it is best under both scoring rules, the second on
feasibility, not score; the other three come from the top arm and 17 arms tie with it.
Phase 2 submitted as `--array=0-4`: 9 held-out (target, start molecule) pairs × 3 seeds
= **27 runs**, all five shards past the held-out-task and five-axis config guards. Two
`arubani` numbers in the launcher were corrected on the way: its A100-40GB VRAM
arithmetic (these are 80 GB H100s) and a walltime extrapolated from a 300-call pilot,
now measured from the grid's own `sigma=512`/`batch=32` shards. See `30-`.

> **Correction, 2026-12-09.** The paragraph above was written while the sweep was still
> running and is superseded. All 36 shards have since completed and the full grid was
> re-analysed as job `428498`: **360 runs**, 12 combinations x 3 targets x seeds 0-9, 30
> blocks. `sigma` is now measured and is null (F=0.48, p=0.618); so is `bucket_size`
> (p=0.336); and `batch_size` fails to clear 0.05 (p=0.0625) *with its sign reversed*
> against the 3-seed arubani sweep that `BEST_HPARAMS.md` is frozen on. The honest
> summary is that none of REINVENT4's three swept axes moves the hit rate.
> See `07-hit-sweep-at-ten-seeds.md`. The 5% relative bound quoted above still holds and
> is if anything tighter.

Experiment C returned no usable comparison: its warm-up arm (4 of 8 shards, 72 runs)
failed inside three minutes on a config-construction defect in `runner_common.py:229`,
and the surviving arms are near-degenerate — 2.2-3.2 molecules per 1000 satisfy the lead
constraint set and 39-56% of runs fall back to the seed's own docking score. The warm-up
arms were resubmitted as job 426560 once that defect was fixed and **failed again for an
unrelated reason**: a REINVENT4 stage that ends on `max_steps` terminates every
subsequent stage, so 66 of 72 warm-up stages killed their own run before it docked
anything (`05-`). The warm-up mechanism has still never been measured.

That near-degeneracy on lead, plus the question of whether REINVENT4 should contribute
one algorithm to all three task families the way every other method does, is what job
427588 pilots: the de-novo Reinvent RNN on the same six lead validation tasks (`06-`).

One thing found on the way is not about the port at all: both test suites are red here
and green on `arubani` at the same commit, because two conformance tests scan the working
tree rather than the repository and this machine carries four stale untracked launchers.
Diagnosed in `02-`, deliberately not fixed.


**Phase 2 landed: the held-out Mol2Mol lead score is 9.500 (2026-12-19, jobs 463967 +
464226).** All five shards COMPLETED, 27 runs, **every one at full budget** -- the
feasibility that `sigma=512` was frozen for transferred completely. The benchmark metric
gives **9.500** as the mean over the 9 held-out tasks, with **13 of 27 runs (48 %)
reporting their seed molecule's score rather than a generated one**, in line with the
grid's 53 %. Three tasks -- `parp1` [2], `fa7` [2], `braf` [0] -- are pure fallback with
zero H-passers per run. Under the rule the configuration was chosen with (QED + SA +
similarity, no docking floor) the same runs score **9.770**, 6 of 27 failing to beat
their seed, mean reported similarity 0.646.

A check prompted by the pure-fallback tasks (job 464229) found that **seven of the nine
held-out lead seeds do not clear their own target's docking floor** -- on `parp1` [2]
by 1.8 kcal/mol. The fallback therefore reports a score the benchmark's own filter would
reject, and the metric cannot distinguish a method that improves its seed but stays
under the floor from one that generates nothing. This is a property of the benchmark's
lead metric, not of Mol2Mol, and it applies to every method on the leaderboard. On the
validation split (job 464241) it is **6 of 6** -- `5ht1b` [0] has a seed at 4.500
against a floor of 8.784 -- so **13 of the 15 lead tasks in the benchmark have a seed
the filter H would reject**. The 53 % grid fallback and the 48 % test fallback have the
same cause, and validation is the harder split on this axis, not the easier one. See
`31-`.


**The lead task's docking floor was dropped (2026-12-21, user's instruction).** The lead
filter is now QED, SA and similarity only, and the objective is to maximise docking as
far as it will go. The deciding fact turned up only after the change: the `geam` reward
every lead run actually optimised (`comp_pmodock.py:401`) is
`dock_norm * qed * sa_reward * similarity` and **never contained a docking floor**, so
the floor lived only in the scoring layer and the agents were already optimising what is
now measured. **No run needs repeating.** Under the new metric (job 471656) Mol2Mol
scores **9.770** on the 9 held-out tasks against the Reinvent RNN's 8.848 and 8.833, with
the RNN still a null -- it never failed on the floor, it failed on similarity -- so the
leaderboard lead row is settled and `BEST_HPARAMS.md` now says so. Job 471684 confirmed
the metric has two independent implementations agreeing to 0.000e+00 on all 81 Phase 2
runs. **What it costs:** lead numbers are no longer comparable with the published rows in
`paper_figure_rows.json`, which were produced with the floor in. **What it does not fix:**
10 of the 15 seeds still fail the remaining filter (9 on QED, 1 on SA), so the fallback is
still reporting a molecule the filter would reject on two thirds of the tasks.

**Audited: rescoring only, no reruns (job 471713).** Five checks cleared the run side --
`geam` on all **1,431** lead run configs, the constraint dict read only inside the
never-called `_hit_rewards`, no runtime caller of the thresholds outside tools and tests,
and every run single-stage at an unreachable `max_score: 1.0` with no warm-up and no
`dock_gate`. Every existing lead run is bit-for-bit what it would have been had the floor
never existed. On the selection side the Mol2Mol argmax is unchanged (still the frozen
row, rank 1 at 9.511), and the RNN grid cannot select anything under either rule: all 24
arms span **0.033 kcal/mol**, 2.9 % of one within-arm sd, with the only filter-clearing
molecule being the seed resampled under oracle noise.

**QED and SA stay in (user, 2026-12-21).** The lead filter is final: QED [0.60, 1.00],
SA [1.00, 4.00], similarity >= 0.60, docking the free objective. The 10-of-15
seed-fails-filter consequence is accepted rather than fixed, so `score_lead_qedsa.py
--by-task` now computes and prints it per task instead of leaving it to a caption --
**7 of the 9 held-out tasks are marked**. `fa7` [2] is the sharp case: 3/3 no-improve
*and* seed-fails-filter, so its 8.500 is entirely a value the filter rejects while still
counting for a ninth of the headline 9.770. See `32-`.

**Mol2Mol lead completeness, audited 2026-12-21 (jobs 474346, 474357, 474375).** The
held-out test split is finished and clean: 27 of 27 runs, no truncation. The validation
grid covers **864 of 864 cells** with nothing missing -- but **189 of its 891 runs
(21.2 %) stopped before spending the 1000-call budget**, leaving **162 cells with no
full-budget run**. The cause is `max_steps`, not walltime and not a crash: `sigma=128`
with `batch_size=32` resamples the seed's neighbourhood so heavily that a run generates
~205,000 molecules to reach 1000 distinct ones, and duplicates cost steps but not oracle
calls. The sweep's budget guard caught every case at the time and exited 1, which is why
those array tasks read `FAILED`. **The frozen configuration survives the audit** -- 18/18
full budget, rank 1 of 48 -- but the grid's `sigma` and `batch_size` marginals do not.
See `33-`.

**Costed the re-run, 2026-12-21 (jobs 475075, 475080, 475083).** Each run's
`summary_1.csv` gives its discovery curve -- unique scored molecules against step, which
matches `history.csv`'s oracle calls exactly. Fitted across all 189 truncated runs,
discovery goes as **step^0.283**: doubling the molecules found costs about 11.6x the
steps. That splits the 162 cells cleanly. **33 of them (`128/64/*`, `512/32/*`) are cheap
-- 2 shards, ~22 GPU-hours -- and would take the grid from 22 to 36 of 48 clean arms.**
The other **156 (`128/32/*`) cannot be bought**: 342 GPU-hours under the most optimistic
extrapolation, 10,523 under the realistic one, with no shard fitting a 10 h walltime
under any model and the worst runs exceeding `research`'s 5-day `MaxTime`. That corner is
**infeasible rather than unmeasured**, and should be reported as a result. Nothing has
been submitted. See `34-`.

**Submitted the cheap tier, 2026-12-22 (job 479206).** The 33 affordable truncated
cells are re-running on 4 GPUs with the step ceiling raised from a slack of 200 to 3000
— the ceiling, not walltime and not a crash, is what stopped them: job 479196 found every
`128/64` cell halted at 1,937–3,199 steps against a cap of 3,200 and every `512/32` one at
5,065–6,398 against 6,400. The repair needed a new launcher, because the cells are sparse
(33 runs over 14 of the 48 arms) and re-running whole arms would have been 252 runs to fix
33. Raising the ceiling does not break comparability with the 702 runs that finished first
time: a run that reaches 1000 calls is budget-limited, and a ceiling it never touched
cannot have changed its result. **Running, not yet verified.** See `35-`.

**The cheap tier landed, and it corrected the cost model, 2026-12-22 (jobs 479206,
479665, 479668).** All 33 cells reached full budget on the first attempt, for 15.5
GPU-hours against the ~22 estimated. Running them also turned 33 of `34-`'s predictions
into held-out tests: the log model is refuted, the power law and the optimistic linear
model are indistinguishable from each other, and both scatter by 6.6x at p90. The reason
is that a re-run is a fresh trajectory, not a continuation — the same cell at the same
seed took 6,369 steps for its first 793 molecules once and 450 steps the next time. That
undercuts `34-`'s "infeasible" verdict on the `128/32` corner, which projected 156 single
trajectories forward. The ordering survives; the 10,523 GPU-hour figure does not. The grid is now
**36 of 48 clean arms, up from 22, with every dirty arm confined to the `128/32`
corner** (job 479706). See `35-` and `36-`.

**The RNN's lead numbers are its seeds' docking scores (2026-12-23, jobs 487245,
487250).** Asked whether the 2026-12-21 metric change forces a re-run of the *RNN* lead
work: it does not — `geam` never contained the docking floor, so the change is a
rescoring for either generator. But the rescored RNN grid measures nothing. Over **450
validation runs exactly one molecule the RNN generated passed the filter**, and **zero
runs improved on their seed**; the 42 runs the metric calls improved are all the seed
re-docking above its stored reference. ~500 molecules per run clear QED+SA and the
similarity floor removes all but one of them across the whole grid. A third of the runs
(150 of 450) had no inception seed at all, the prior's vocabulary being unable to spell
the lead. See `37-`.

**The RNN lead row is reported as a measured result (2026-12-24, the user's decision;
jobs 488920, 488939, 488956).** The claim it carries: *a de-novo RNN cannot attempt the
lead task at similarity 0.60* — over 432 validation and 54 held-out runs, at 24
configurations, **not one reported score came from a molecule the model generated**.
`score_lead_qedsa.py` now partitions every run as `earned` / `seed-win` / `no-improve`
so the number cannot be read as the model's; the Mol2Mol test root reads `earned 21`
against the RNN's 0, which is the control that the column works. See `38-`. The user
also declined the 0.4 re-test on the same day, which closes the RNN lead line of work at
similarity 0.60.

**The spec number is real but measures a weaker thing than the task describes
(2026-12-24, jobs 490163, 490171).** Asked for the same clarification on specificity:
unlike lead, every spec number is made of molecules the RNN generated — there is no
seed, no fallback, nothing degenerate. But `metric_spec_margin_topk_mean` applies **no
constraint at all**: not the spec task's QED, not its SA, not its 10.67 docking floor.
**80 % of the molecules that set the reported 2.421 fail the spec task's own
constraints and 60 % are below its docking floor**; they bind 6nzp 1.35 kcal/mol worse
than the run's own ten best binders. Constrained to the task's constraints the same
runs read **1.984**. The reward does not share the blind spot — it is
`margin x dock x qed x sa` — so the objective and the metric disagree, and the metric
is the one on the leaderboard. It is a property of the metric, which the paper also
reports, so it applies to every method and changes no published comparison. See `39-`.

**REINVENT4 enters the leaderboard as two rows (2026-12-26, the user's decision).**
`REINVENT4-RNN` and `REINVENT4-Mol2Mol` are separate rows; Mol2Mol does not stand in for
the RNN on lead, and the RNN's lead result is reported even though it is negative.
**REINVENT4-RNN needs no further compute** — hit, spec and lead are all run, scored and
verified, and **re-verified 2026-12-26** at 89 of 89 required runs, every one exactly at
budget and at the frozen configuration — only `paper_tables.py`'s lead path, which still cannot show `earned`, and the
three caveats the row must carry. **REINVENT4-Mol2Mol has lead nearly done** (735 of 864
cells, 36 of 48 clean arms, test 9.770 at `earned 21 of 27`) with the arm selection not
yet final, **and has no hit or spec at all**: `reinvent_hit_runner.py` is RNN-only by
design, because Mol2Mol needs an input molecule that hit and spec do not define. See
`40-`.

**The leaderboard's lead scorer is fixed, and the fix refused the row (2026-12-26, jobs
504876, 504889).** `paper_tables.py` now scores lead by `score_lead_qedsa`, prints
`earned`/`seed_win`/`no_improve` per task, reports the superseded rule beside the current
one as `paper_rule_test`, and will emit a one-family row so Mol2Mol can be lead-only. 22
of 22 of its own tests pass; the full suite is 435 passed with the 2 known failures and 4
errors from the `genetic_chemllama` workstream's own import break, none from this change.
**Re-emitting the RNN row was then refused, correctly:** under the old rule all 24 lead
arms were bit-identical, so the Section 3.3 check passed vacuously; under the current
rule the tie breaks and the argmax is `512/64/1000`, which no test tree was run at. The
gap to the frozen arm is **0.011 against a per-run sd of 1.169** — the tie is broken by
oracle noise on seed re-docks, not by the model. See `41-`.

## Where things live

| What | Where |
|---|---|
| Machine profile | `reinvent4/slurm/machines/slurm.env` (named for `ClusterName`, not for the machine — see below) |
| Launchers | `reinvent4/slurm/*.slurm` |
| Results | `/mnt/weka/gsimonyan/results/` |
| Smoke output | `/mnt/weka/gsimonyan/results-smoke/` |
| SLURM logs | `/mnt/weka/gsimonyan/results/slurm_logs/<job-name>/<jobid>.{out,err}` |

### Job ids

| Job | What | State |
|---|---|---|
| 426158 | `reinvent4/slurm/tests.slurm` | FAILED — 213 passed, 2 failed; both failures from untracked files, see `02-` |
| 426159 | `benchmark/slurm/run_tests.slurm` | FAILED — 105 passed, 2 failed; same cause |
| 426160 | `reinvent4/slurm/smoke.slurm` | **COMPLETED** 00:02:02 — Phase 0 passed, see `03-` |
| 428498 | `reinvent4/slurm/analyze_hit_sweep.slurm 426193 426194 426195` | **COMPLETED** — 360 runs scored, 36/36 shards complete; no axis significant, see `07-` |
| 428500 | `reinvent4/slurm/tests.slurm` | FAILED — 223 passed, 2 failed; both the pre-existing untracked-launcher failures of `02-` |
| 428505 | `reinvent4/slurm/render_hit_figures.slurm 426193 426194 426195` | **COMPLETED** — regenerated `report.html`'s figure data from all 360 runs |
| 428510 | `reinvent4/slurm/phase2_hit.slurm --array=3-4` | COMPLETED — hit TEST, braf + jak2 × 10 seeds, 20 runs × 3000; verified, scored as 429048 |
| 428511 | `reinvent4/slurm/validate_spec.slurm --array=0-1` | COMPLETED — spec VALIDATION, 7uyt + 5ut5 × 3 seeds, 6 runs × 3000; verified, scored as 429049 |
| 428512 | `reinvent4/slurm/phase2_spec.slurm --array=2-4` | COMPLETED — spec TEST, 3 pairs × 3 seeds, 9 runs × 3000; verified, scored as 429060 |
| 429048 | `reinvent4/slurm/score_phase2.slurm hit test 428510` | COMPLETED — hit test: braf 2.623 %, jak2 10.260 %, mean 6.442 % |
| 429049 | `reinvent4/slurm/score_phase2.slurm spec validation 428511` | COMPLETED — spec validation: 5ut5 2.553, 7uyt 1.793, mean top-10 margin 2.173 |
| 429060 | `reinvent4/slurm/score_phase2.slurm spec test 428512` | COMPLETED — spec test: 4l00 2.980, 5khw 2.140, 7uyw 2.143, mean 2.421 |
| 429066 | `reinvent4/slurm/tests.slurm` | COMPLETED — 250 passed, 2 pre-existing failures, after the sweep split-guard fix |
| 429068 | `sweep_array.slurm spec --array=0-11%7`, `6nzp_7uyt` | COMPLETED — spec grid, 12 combos × 3 seeds = 36 runs × 3000, all histories full |
| 429069 | `sweep_array.slurm spec --array=0-11%7`, `6nzp_5ut5` | COMPLETED — spec grid, 12 combos × 3 seeds = 36 runs × 3000, all histories full |
| 429084 | `test_anova_sweep_matches_the_hit_tool.py` | COMPLETED — anova_sweep.py reproduces anova_hit_sweep.py on the 360-run hit tree |
| 435095 | `anova_spec_sweep.slurm 429068 429069` | COMPLETED — spec ANOVA: no axis significant, argmax = frozen row, gap 0.0167 vs LSD 0.2390 |
| 435135 | `lead_vocab_feasibility.slurm` | COMPLETED — lead seeds the `.reinvent` prior can spell: validation 3/6, test 7/9; 4/6 and 8/9 after free stereo-stripping |
| 435261 | `tests.slurm` | COMPLETED — 15 new lead-RNN tests pass; 2 pre-existing `saturn` failures |
| 435270 | `lead_sweep_array.slurm` GENERATOR=reinvent, `--array=2-2` | COMPLETED — RNN lead screen, 18/18 successful; first run of the two `5ht1b` validation tasks |
| 435534 | `lead_sweep_array.slurm` GENERATOR=reinvent, `--array=0-11%7` | COMPLETED — RNN lead validation grid, 216 runs x 1000, all histories full |
| 436064 | `select_lead_config.slurm 435534` | COMPLETED — measured null: 0 of 215,856 molecules cleared delta=0.6; all 12 combinations tie at 6.717 |
| 436089 | `phase2_lead_reinvent.slurm --array=0-4` | COMPLETED — lead TEST, 27 held-out runs x 1000, p2_verify PASS |
| 436243 | `score_lead_phase2.slurm 436089` | COMPLETED — lead leaderboard 8.811, 27/27 fallback |
| 436257 | `lead_sweep_array.slurm` GRID=rnn_hparams_bucket, `--array=0-11%7` | COMPLETED — the `bucket_size=25` half, 216 runs x 1000 |
| 436591 | `select_lead_config.slurm` (both halves) | COMPLETED — full 24-combination grid: 432/432 fallback, 1 of 431,712 above 0.6; frozen row unchanged |
| 436625 | `anova_lead_sweep.slurm 435534 436257` | COMPLETED — lead ANOVA on 432 runs: `batch_size` F=132.83 and `sigma` F=24.96 both p<0.0001; `bucket_size` n.s.; argmax = the frozen row |
| 437377 | `tests.slurm` | FAILED — 290 passed, 1 skipped, 2 failed; both the pre-existing `saturn` untracked-launcher failures of `02-`. The 6 new distribution tests pass |
| 437378 | `lead_distributions.slurm 435534 436257` | COMPLETED — 431,712 molecules: 28,609 pass QED+SA+docking, **0** also clear similarity 0.6 |
| 437399 | `lead_distributions.slurm 435534 436257` (re-render) | COMPLETED — superseded; added the seed-shortfall section |
| 437408 | `lead_distributions.slurm 435534 436257` (re-render) | COMPLETED — **the page as it stands**; same figure data as 437378 |
| 437532 | `score_lead_floors.slurm 435534 436257` | COMPLETED — first two-floor score; exposed that `score_run` counted the lead as its own passer |
| 437605 | `score_lead_floors.slurm 435534 436257` | COMPLETED — 2x2 floor x lead-exclusion: seed floor gives 5.77x the docking passers and still 0 through H |
| 437606 | `tests.slurm` | FAILED — 296 passed, 1 skipped, 2 pre-existing `saturn` failures; the 6 new seed-floor tests pass |
| 437615 | `select_lead_config.slurm 435534 436257` | COMPLETED — re-score after the refactor: 6.717, 18/18 fallback per arm, **unchanged** |
| 437616 | `score_lead_phase2.slurm 436089` | COMPLETED — re-score after the refactor: 8.811, 27/27 fallback, **unchanged** |
| 437770 | `score_lead_floors.slurm 435534 436257` | COMPLETED — no lead seed in either split satisfies H; `fa7`-2 and `5ht1b`-2 miss by one constraint each |
| 439032 | `tests.slurm` | FAILED — 300 passed, 1 skipped, 2 pre-existing `saturn` failures; the 4 new `strict` tests pass |
| 439033 | `select_lead_config.slurm 435534 436257` (`FLOOR=seed EXCLUDE_LEAD=1 STRICT=1`) | COMPLETED — the metric as the user restated it: 432/432 fallback, all 24 combinations tie at 6.717 |
| 439034 | `select_lead_config.slurm 435534 436257` (`STRICT=1`) | COMPLETED — same pooling under the benchmark hit floor: identical table |
| 439035 | `lead_near_misses.slurm 435534 436257` | COMPLETED — similarity fails for 431,711 of 431,712 and is the sole failure for 28,609; QED and SA never are |
| 439039 | `lead_near_misses.slurm 435534 436257` (`FLOOR=seed`) | COMPLETED — the one similarity-passer still fails docking against its own seed (7.500 vs 7.600); similarity-only failures 28,609 → 165,027 |
| 440926 | `tests.slurm` | FAILED — 307 passed, 1 skipped, 2 pre-existing `saturn` failures; the 7 new per-task similarity tests pass |
| 440927 | `lead_similarity_by_task.slurm 435534 436257` (`WITH_TEST=1`) | COMPLETED — 459 histories, 6x24 validation cells + 9 held-out tasks; test split has 2 molecules above 0.6, both on `parp1` mol 2 |
| 440934 | `lead_near_misses.slurm` (`SPLIT=test`) | COMPLETED — the two test similarity-passers: 0.727 fails docking by 0.20 against its own seed, 0.673 fails QED and docking |
| 440941 | `lead_similarity_by_task.slurm 435534 436257` (`WITH_TEST=1`) | COMPLETED — re-render with the near-miss table and the phase-2 job in the provenance line |
| 440947 | `lead_similarity_by_task.slurm 435534 436257` (`WITH_TEST=1`) | COMPLETED — final re-render correcting "neither of the two" to "none of the three" molecules above the floor |
| 442516 | `tests.slurm` | FAILED — 313 passed, 1 skipped, 2 pre-existing `saturn` failures; the 6 new hit-cell tests pass |
| 442517 | `hit_validation_cells.slurm 426193 426194 426195` | COMPLETED — the hit validation grid as 36 cells; at the frozen row `parp1` 6.350 %, `fa7` 1.917 %, `5ht1b` 24.617 % |
| 442518 | `tests.slurm reinvent4/tests/test_hit_validation_cells.py` | FAILED — exit code carries the same 2 `saturn` failures; all 6 tests in the new file pass |
| 442556 | `tests.slurm` | FAILED — 318 passed, 1 skipped, 2 pre-existing `saturn` failures; the 11 hit+spec cell tests pass |
| 442557 | `validation_cells.slurm hit 426193 426194 426195` | COMPLETED — the hit grid re-scored through the generalised tool: all 36 cells identical to job 442517 |
| 442558 | `validation_cells.slurm spec 429068 429069` | COMPLETED — the spec grid as 24 cells; at the frozen row `6nzp_7uyt` 2.010, `6nzp_5ut5` 2.657, mean 2.333 |
| 442597 | `tests.slurm` | FAILED — 322 passed, 1 skipped, 2 pre-existing `saturn` failures; the new lead ablation config validates |
| 442598 | `phase2_lead_reinvent.slurm --array=0-4` at `sigma=128 batch=32 bucket=1000` | COMPLETED — the lead ablation: 27 runs x 1000 calls, all five shards PASS, 0 short |
| 442620 | `score_lead_phase2.slurm` (`ROOT=lead_reinvent_s128b32-442598`) | COMPLETED — **8.811**, 27/27 fallback, identical to job 436089 in every digit |
| 442621 | `lead_similarity_ab.slurm 436089-tree 442598-tree` | COMPLETED — the frozen row leads on 9/9 held-out tasks, mean +0.0059 of Tanimoto, against 0.0053 predicted |
| 442624 | `tests.slurm` | FAILED — 326 passed, 1 skipped, same 2 pre-existing `saturn` failures |
| 446657 | figure-crop helper | FAILED — the script sat in a login-node `/tmp` the compute node cannot see |
| 446659 | figure-crop helper (from `/mnt/weka`) | COMPLETED — the paper's Figure 2/3/4 screenshots cropped and upscaled 4x |
| 446669 | figure-crop helper (re-crop) | COMPLETED — Figure 4's top row recovered; this is the crop the transcription was read from |
| 446722 | `tests.slurm` | FAILED — 343 passed, 1 skipped, 2 pre-existing `saturn` failures; the 17 new paper-table tests pass |
| 446723 | `paper_tables.slurm` | COMPLETED — Figures 2, 3 and 4 computed for REINVENT4; the Section 3.3 config check passes for all three categories |
| 446754 | `paper_tables.slurm` (re-render) | COMPLETED — **the page as it stands**, same numbers; notes written once in Markdown and placements added |
| 446755 | `tests.slurm` | FAILED — 343 passed, 1 skipped, same 2 pre-existing `saturn` failures |
| 449665 | `seeded_generator_feasibility.slurm` | FAILED — the RNN tokenizer helper raises on a transformer prior blob, which has no `tokenizer` key |
| 449666 | prior-blob probe | COMPLETED — RNN, Mol2Mol and LibInvent priors have three different layouts |
| 449667 | `seeded_generator_feasibility.slurm` | COMPLETED — Mol2Mol 4/6 validation and **8/9 test**; LibInvent 6/6 and 8/9, refusing `5ht1b` mol 2 |
| 449672 | Mol2Mol vocabulary probe | COMPLETED — 128 tokens, **no `unk_token`**; all three `5ht1b` seeds lose one token silently |
| 449674 | `lead_similarity_by_task.slurm 426165` | COMPLETED — the Mol2Mol screen: 71,308 molecules, mean Tanimoto **0.6086**, **55.7 %** over the 0.6 floor |
| 449678 | `tests.slurm` | FAILED — 343 passed, 1 skipped, same 2 pre-existing `saturn` failures; the new feasibility launcher passes conformance |
| 451725 | Mol2Mol vocabulary probe (all priors) | COMPLETED — **none** of the six Mol2Mol priors (126-128 tokens) carries `[NH+]`/`[NH2+]`/`[N@H+]`; `[H]` absent too, so the identical molecule cannot be respelled. Neutralised Tanimotos 0.8472 / 0.6571 / 0.7931 |
| 451729 | `tests.slurm` | FAILED — **383 passed**, 1 skipped, same 2 pre-existing failures; all 40 new `test_m2m_seed.py` tests pass |
| 451730 | `seeded_generator_feasibility.slurm` | COMPLETED — after the fix: Mol2Mol **6/6** validation and **9/9** test runnable (4/6 and 8/9 with the lead itself); LibInvent unchanged at 6/6 and 8/9 |
| 451748 | `lead_sweep_array.slurm` GENERATOR=mol2mol, `--array=0,23`, COMBOS_PER_TASK=1 SEEDS=0 | **Landed 2026-12-16** after a 2 h 22 m wait (not the predicted 2026-12-29). `_23` COMPLETED 01:13:57, 6/6 runs full, 0.7390 s/call. `_0` TIMEOUT at 03:00, 2/6 full — 3 runs stopped on `max_steps`, 2.3400 s/call. See `25-` |
| 452258 | `lead_sweep_array.slurm` GENERATOR=mol2mol, `--array=2,6`, COMBOS_PER_TASK=1 SEEDS=0 | **Landed 2026-12-16**, both shards to natural end (2 h 54 m / 3 h 04 m under a 4.5 h limit). `_2` (`temp=1.0`) 2/6 runs full; `_6` (threshold off) 1/6. **Neither axis explains the budget failure** — the earlier reading is withdrawn. See `25-` |
| 452799 | `lead_sweep_array.slurm` GENERATOR=mol2mol, `--array=1,12`, COMBOS_PER_TASK=1 SEEDS=0 | **Landed 2026-12-17**, both shards to natural end under a 4.5 h limit. `_1` (`bucket=1000`) **2/6** runs full; `_12` (`batch=64`) **5/6**. **`batch_size` is the lever**; `bucket_size` is not. See `25-` |
| 453185 | `lead_sweep_array.slurm` GENERATOR=mol2mol, `--array=12-23,36-47%7`, COMBOS_PER_TASK=1, seeds 0 1 2, `--mem=48G` | **Landed 2026-12-17** — the whole grid in ~6 h wall (04:00:10 to 09:58:20), no shard timed out (longest 2:52:38 of 7 h). 432 runs; **406 spent the full budget, 26 did not, and all 26 are `sigma=128`**. See `26-` |
| 454584 | `analyze_lead_grid.slurm 453185` | COMPLETED — scored the grid by all 5 axes. 24 configurations, 48% fallback at the benchmark floor. See `26-` |
| 454599 / 454600 / 454601 | `anova_lead_grid.slurm 453185` (hit floor, seed floor, re-run with marginal means) | COMPLETED — blocked ANOVA. Task block F=58.34; **`temperature` the only significant axis** (F=3.92, p=0.0206); `sigma`, `distance_threshold`, `bucket_size` and all 11 interactions null. See `26-` |
| 461750 | `lead_sweep_array.slurm` GENERATOR=mol2mol, `--array=0-11,24-35%7`, COMBOS_PER_TASK=1, seeds 0 1 2, `--mem=48G --time=10:00:00` | **All terminal 2026-12-19 06:42** — the grid's `batch_size=32` half, submitted 2026-12-17 after the user rejected narrowing the grid. 21 shards contribute (indices 0-8, 24-35); `_9`/`_10`/`_11` were cancelled at 7 m 33 s and rerun as 461916, and their truncated output was renamed `cancelled-461750-shard-N-N` so the scorer skips it. **The `sigma=512`/`batch=32` quarter is feasible** (7 short runs of 216, shards 1 h 37 m - 2 h 58 m); `sigma=128`/`batch=32` is not (129 of 216 short). `_0` and `_7` did **not** time out (6 h 28 m, 6 h 55 m of 10 h). See `28-` |
| 461819 | `lead_sweep_array.slurm` MAX_WORKERS=18, `--array=16,36`, `--mem=64G --time=04:00:00` | COMPLETED 2026-12-18 — 18 workers at 32 CPUs. `_16` (`sigma=128`) **22 % faster** than its 9-worker baseline; `_36` (`sigma=512`) **36 % slower**, with CPU use *falling* 23.2 -> 17.7 busy cores. No OOM: 18 Mol2Mol transformers fit an H100. See `27-` |
| 461820 | `lead_sweep_array.slurm` MAX_WORKERS=18, `--array=36`, `--cpus-per-task=64`, `--mem=64G` | COMPLETED 2026-12-18 — 18 workers at 64 CPUs. Fastest shard measured (1611 s, 0.0895 s/call) and **rejected anyway**: 64 CPUs per GPU against a node ratio of 28 would have cut our concurrency from 14 to 6. See `27-` |
| 461916 | `lead_sweep_array.slurm` MAX_WORKERS=18, `--array=9,10,11%3`, `--mem=56G --time=10:00:00` | **Landed 2026-12-19 04:21** — all three exit 1 on the **budget guard** (9/10/9 of 18 runs short), which is the expected `batch_size=32` infeasibility, not a crash. **The 18-worker gain holds at `batch_size=32`: 1.24x temperature-matched** (1.3601 -> 1.0940 s/call on real oracle calls), against 1.29x at `batch_size=64`. Mean shard wall 5 h 47 m -> 4 h 28 m. See `27-` |
| 462971 | `analyze_lead_grid.slurm 453185 461750 461916` | **COMPLETED 2026-12-19, 29 s** — scored the whole grid: **864 runs under 48 configurations**, no run unreadable. 53 % of full-budget runs are fallback. See `28-` |
| 462976 | `anova_lead_grid.slurm 453185 461750 461916` | **COMPLETED 2026-12-19** — blocked factorial ANOVA, 702 full-budget runs, 162 excluded. Reports `sigma` p=0.0191, `batch_size` p=0.0073, `sigma x batch_size` p=0.0000. **Not reportable as a score effect** — unbalanced cells driven by the exclusion itself, a negative SS term, unequal block variance, 53 % fallback. See `28-` |
| 463926 | `score_lead_qedsa.slurm 453185 461750 461916` | **COMPLETED 2026-12-19** — the user's rule: top-1 docking among QED+SA passers, seed fallback. **864 runs, only 2 fail to beat their seed** (against 53 % fallback under the benchmark rule). Best arm `sigma=512`/`batch=32`/`dist=99999`/`temp=1.0`/`bucket=25` at **10.289 ± 1.570**; nine arms tie within 1 SE and all nine are `sigma=512`. **Mean similarity of the reported molecule is 0.551 — no arm clears the 0.6 lead floor.** See `29-` |
| 463949 | `score_lead_qedsa.slurm 453185 461750 461916` (similarity back in the filter) | **COMPLETED 2026-12-19** — the adopted rule: QED + SA + similarity >= 0.60, no docking floor. Fallback 86 of 864 (10 %). Best arm `sigma=512`/`batch=32`/`dist=99999`/`temp=1.0`/`bucket=1000` at **9.511 ± 1.628**, but **17 arms tie at 1 SE**. Adding similarity makes `sigma` null (gap 0.012, was 0.258) and `temperature` the strongest axis (gap 0.499, best at 1.0); arms move a mean of 12.6 places of 48 between the two filters. See `29-` |
| 463963 | `tests.slurm` | FAILED — **394 passed, 1 skipped, 2 failed** in 75 s. Both failures are the pre-existing `test_paper_conformance.py` pair (job 451729), pointing at `saturn/` and `genetic_chemllama/`. Pass count 383 → 394: the 7 new frozen-lead-config tests plus the new config's validation cases |
| **463967** | `phase2_lead_m2m.slurm` `PHASE2_LEAD_CONFIG_FROZEN=1 --array=0-4` | **COMPLETED 2026-12-19 13:27-15:27**, all 5 shards exit 0, `verification: PASS` — Phase 2 on the lead TEST split at the frozen Mol2Mol row: 9 held-out (target, start molecule) pairs × 3 seeds = **27 runs** × 1000 calls at delta 0.6. **All 27 histories are 1001 lines: zero short runs.** Longest shard 2h00m of a 3h00m limit. Both runtime guards passed on every shard. See `30-`, `31-` |
| **464226** | `score_lead_phase2.slurm` `GENERATOR=m2m 463967` | COMPLETED 4 s, exit 0 — scores 463967 under **both** rules. Benchmark metric **9.500** over 9 held-out tasks, 13/27 fallback; selection rule (QED+SA+sim, no docking floor) **9.770**, 6/27 no-improve, mean sim 0.646. Verbatim in `31-score-464226.txt` |
| 464229 | `seedcheck` (ad hoc, `research_cpu`) | COMPLETED, exit 0 — **7 of the 9 held-out lead seeds do not clear their own target's docking floor**, so the benchmark rule's fallback reports a score H would reject |
| **464241** | `seedcheck` (ad hoc, `research_cpu`) | COMPLETED, exit 0 — the same check over **both** splits: **6 of 6 validation** seeds and 7 of 9 test seeds fail their own target's docking floor, **13 of 15 across the benchmark**. `5ht1b` [0] is 4.500 against a floor of 8.784. Superseded by 464244, which is the repo version of the same check |
| **464244** | `benchmark/slurm/lead_seed_vs_floor.slurm` | COMPLETED, exit 0 — the repo version of the 464229/464241 check, added so the finding does not depend on a scratch file. Reproduces both exactly through a **different** constraint code path (`benchmark.tasks.lead_constraints` rather than `verify_phase0.constraints_for`); the two agree on all 15 floors. Verbatim in `31-seed-vs-floor-464244-repo-tool.txt` |
| 464231 | `tests.slurm` | FAILED — 403 passed, 3 failed. One was mine: the new by-task test's one-row fixture is short against budget 1000, so the summary line it asserted on never printed. Fixed in the test |
| 464238 | `tests.slurm` | FAILED — **405 passed, 1 skipped, 2 failed** in 58.97 s. Both failures are the pre-existing `test_paper_conformance.py` pair. Pass count 394 → 405: 11 new `test_score_lead_qedsa.py` tests |
| 464245 | `tests.slurm` | FAILED — **405 passed, 1 skipped, 2 failed** in 52.02 s. Re-run after adding `benchmark/lead_seed_vs_floor.py` and its launcher; same two pre-existing failures, and the new SLURM script does not trip the launcher-scanning conformance checks |
| 471622 | `benchmark/slurm/lead_seed_vs_constraints.slurm` | COMPLETED, exit 1 (by design: nonzero when a seed fails the filter) — every lead seed against every constraint, QED and raw SA computed from SMILES. **9 seeds fail QED, 1 fails SA**, 13 fail the now-dropped docking floor. Supersedes 471571, which compared the CSV's SA *reward* against the raw-SA window and wrongly reported 15/15 failing |
| **471656** | `score_lead_qedsa.py` on all three lead Phase 2 roots | COMPLETED, exit 0 — under the new metric: Mol2Mol **9.770** (6/27 no-improve), RNN `436089` **8.848** (24/27), RNN `442598` **8.833** (25/27). Verbatim in `32-three-roots-471656.txt` |
| **471684** | differential: `score_run(floor="seed")` vs `score_run_qedsa` | COMPLETED, exit 0 — **81 runs compared, largest disagreement 0.000e+00.** The lead metric has two independent implementations that agree exactly |
| 471697 | `tests.slurm` | FAILED — **405 passed, 1 skipped, 2 failed** in 60.14 s: the same two pre-existing `test_paper_conformance.py` failures. Nothing broke in the relabelling |
| **471713** | `score_lead_qedsa.py` on both validation grids | COMPLETED, exit 0 — re-selection under the new rule. **Mol2Mol argmax unchanged** (`512/32/99999/1.0/1000`, rank 1, 9.511 — the frozen row). **RNN grid spans 0.033 kcal/mol across all 24 arms** (6.717–6.750), 0.3 passers/run at sim 1.000: a null under either rule, so no selection is possible. Verbatim in `32-reselection-471713.txt` |
| 471725 | `lead_seed_vs_constraints.slurm` | COMPLETED, exit 1 (by design) — re-run after factoring out `seed_qualifies`; same 10 of 15 seeds fail, now listing only the keys in the current filter |
| 471728 | `tests.slurm` | FAILED — **409 passed, 1 skipped, 2 failed** in 72.53 s: the same two pre-existing failures. Pass count 405 → 409, the new seed-caveat tests |
| **471729** | `score_lead_qedsa.py` on all three lead Phase 2 roots | COMPLETED, exit 0 — rescored with the seed-fails-filter column. Scores unchanged (Mol2Mol 9.770, RNN 8.848 / 8.833); **7 of 9 test tasks now flagged**. Verbatim in `32-three-roots-471729-with-caveat.txt` |
| **473946** | first coverage scan of the Mol2Mol lead grid | TIMEOUT at 20 min, **0 s of CPU** — hung in the shell on `/auto`, arubani's conda path. Produced nothing. See `33-` |
| **474044** | same scan, 2 h limit | CANCELLED by me at 1 h 37 m, **0 s of CPU** — the same hang, renewed. Produced nothing |
| **474346** | coverage scan, rewritten to source `_machine.sh` | COMPLETED in **8 s** — 864/864 validation cells covered, **189 of 891 runs short of budget**, Phase 2 27/27 clean. Verbatim in `33-coverage-474346.txt` |
| **474357** | the short runs broken down by job, arm, axis and task | COMPLETED in 7 s — truncation is `sigma=128` (39.7 %) and `batch_size=32` (35.5 %); 22 of 48 arms clean. Verbatim in `33-short-breakdown-474357.txt` |
| **474373** | re-rank with and without short runs | FAILED — ran under `$ORACLE_PY`, which has no pandas; all 891 scores errored |
| **474375** | the same re-rank under `$REINVENT_PY` | COMPLETED in 12 s — frozen arm is rank 1 on all runs, rank 3 on full runs only behind two arms scored on n=4 and n=3. **Selection stands.** Verbatim in `33-rerank-474375.txt` |
| **475075** | discovery curves for all 189 truncated Mol2Mol runs | COMPLETED in 1 m 42 s — power-law exponent **b = 0.283**, marginal discovery 48.8 new molecules per 1000 steps. Verbatim in `34-discovery-curves-475075.txt` |
| **475080** | hours per run and shard wall clock for a re-run | COMPLETED in 39 s — **57 % of truncated runs need more than the 10 h walltime used**; `128/32` is 10,523 GPU-hours. Verbatim in `34-shard-costing-475080.txt` |
| **475083** | both tiers priced under all three extrapolation models | COMPLETED in 38 s — cheap tier 10–52 GPU-hours, `128/32` 342 GPU-hours even optimistically, 0 of 9 shards fitting. Verbatim in `34-three-models-475083.txt` |
| **479196** | build the re-run manifest: map 33 truncated cells to grid indices | COMPLETED in 36 s — every `128/64` cell stopped at 1,937–3,199 steps against a 3,200 ceiling, every `512/32` one at 5,065–6,398 against 6,400 |
| **479201** | test suite after adding `--max_steps_slack` | FAILED — 3 of 160; one mine (a key-level config diff too coarse), two pre-existing |
| **479203** | test suite after tightening the diff to leaves | COMPLETED — **158 passed**; the 2 remaining failures are the known `saturn/` and `genetic_chemllama/` ones |
| **479204** | smoke run: 3 cells, budget 20, new launcher end to end | COMPLETED in 44 s — all 3 spent budget; `idx13` and `idx30` resolved to the arms the manifest names, checked against the **real runner** |
| **479206** | **the re-run: 4 shards, 33 cells, budget 1000, ceiling slack 3000** | **COMPLETED** all four shards, exit 0 — **33 of 33 cells at budget**, 33,000 calls, **15.5 GPU-hours** against the ~22 estimated. Peak 19.5 GiB of 24 G. See `35-` |
| **479665** | score the three cost models against what 479206 actually did | COMPLETED in 43 s — log model refuted (1.76x median bias); power and linear indistinguishable (1.14x / 1.16x) but scattered to 6.6x at p90. Verbatim in `36-model-scorecard-479665.txt` |
| **479668** | replicate spread at an identical seed | COMPLETED in 1 m 12 s — same cell, same seed: **median 1.31x, max 14.15x** apart; re-run faster in 24 of 33. Verbatim in `36-replicate-spread-479668.txt` |
| **479706** | clean-arm count over all four roots after the repair | COMPLETED in 7 s — **36 of 48 clean, up from 22**; 0 dirty arms outside the `128/32` corner; 735 of 864 cells. Verbatim in `35-clean-arms-479706.txt` |
| **487245** | `rnn_lead_whats_passing.py` on the 3 RNN validation roots + both RNN Phase 2 roots | COMPLETED in **2 m 06 s** — of 151 filter-passing molecules over 450 validation runs, **150 are the seed itself and 1 was generated**; **0 of 450** runs improved via a generated molecule; ~509 generated molecules per run pass QED+SA alone. Inception: as-is 225 / stereo-stripped 75 / **omitted 150**. Verbatim in `37-rnn-passers-487245.txt` |
| **487250** | `rnn_lead_improvers.py`: which molecule earned each recorded improvement | COMPLETED in **13 s** — **42 of 42** improvements (37 validation, 3 + 2 test) are **the seed re-docking above its stored reference**, deltas +0.1 to +0.5 kcal/mol, similarity 1.000; **0 are a generated molecule**. Also the config census showing 450 = 432 grid + 18 screen. Verbatim in `37-rnn-improvers-487250.txt` |
| **488920** | full test suite after adding win attribution to `score_lead_qedsa.py` | **423 passed**, 2 failed — both pre-existing (`saturn/run_saturn_hit.slurm:30`, hardcoded seed lists). Nothing this change touched regressed |
| **488939** | `test_score_lead_qedsa.py -v` | **20 passed**, including the 5 new attribution tests. Verbatim in `38-attribution-tests-488939.txt` |
| **488956** | the RNN validation grid + both RNN test roots + Mol2Mol test root, rescored with the instrumented scorer | COMPLETED in 11 s — RNN **earned 0** on all three roots (432 + 27 + 27 runs); Mol2Mol control **earned 21 of 27**. Per-task sd exactly 0.000 on 7 of 9 RNN test tasks. Verbatim in `38-rnn-as-measured-488956.txt` |
| **490163** | all 15 Phase 2 spec histories: what satisfies `SPEC_TASK_CONSTRAINTS`, and what sets the reported margin | COMPLETED 3 s — reproduces 2.421 / 2.553 / 1.793 exactly. **18 of 90** test top-10 molecules satisfy the constraints, 54 are below the 10.67 floor; constrained margin **1.984**. Verbatim in `39-spec-margin-attribution-490163.txt` |
| **490171** | the same runs: top-10 by margin against top-10 by docking | COMPLETED 2 s — the metric's molecules dock **1.35 kcal/mol worse** at 6nzp than the run's best binders. Verbatim in `39-spec-margin-source-490171.txt` |
| **504826** | all three lead test roots under both lead rules, old against current | COMPLETED 5 s — RNN 8.8111 → **8.8481**; Mol2Mol **9.5000 → 9.7704**, 7 of 27 runs suppressed by the removed hit docking floor. Verbatim in `40-both-lead-rules-504826.txt` |
| **504876** | `test_paper_tables.py` verbose + the full suite, after the scorer fix | **22 of 22** in the changed file; suite **435 passed, 1 skipped, 2 failed, 4 errors** — 2 pre-existing, 4 from `genetic_chemllama/oracles/oracle.py:12`'s `from logging_ import logger`, none from this change. Verbatim in `41-scorer-tests-504876.txt` |
| **504889** | re-emit the `REINVENT4-RNN` row with the fixed scorer | **REFUSED, correctly** — the lead test tree is `512/8/1000` and the current rule's grid selects `512/64/1000` (6.750 against 6.739, a 0.011 gap on a 1.169 sd). Verbatim in `41-row-refused-504889.txt` |
| **504911** | full suite after moving the frozen lead row to `512/64/1000` | **435 passed, 1 skipped, 2 failed, 4 errors** — byte-identical to the pre-change run, so the config move broke nothing |
| **504915** | **Phase 2 lead RNN at the new frozen row** — `--array=0-4`, `research`, 27 runs, budget 1000 | **COMPLETED**, all 5 shards, ~1.2 GPU-hours. Verified by 505342: 27 histories, all 1000 rows, all `(512, 64, 1000, '.reinvent')`, tasks match `LEAD_TEST_TASKS` |
| **505342** | verify `lead_reinvent-504915` and emit the `REINVENT4-RNN` row | **COMPLETED** — no refusal. **Lead 8.8370** (superseded rule 8.8111), `earned 0 / seed-win 4 / no-improve 23`. Verbatim in `41-rnn-row-505342.txt` |
| **505020** | re-rank the 48 Mol2Mol arms + ANOVA over the 4 repaired roots | **COMPLETED 47 s** — frozen arm `¶` still rank 1 at 9.511 ± 1.628; `batch_size` p=0.0022 and `sigma`x`batch_size` p=0.0004; `seed-win 0` on all 48 arms |
| **505068** | emit the `REINVENT4-Mol2Mol` lead row | **REFUSED, correctly** — 162 validation runs below budget. Not a selection problem; a grid-state problem |
| **505105** | census: are the short runs missing or superseded? | **COMPLETED** — 189 short = 50 superseded + 139 orphan; **all 139 orphans are in the `128/32` corner**, 0 outside it |
| **505107** | could the missing corner hold the argmax? | **COMPLETED** — best corner arm ranks **7 of 48** on n=3; gap 0.156 against a ~0.7 standard error. **Not excluded** |
| **505793** | first cross-method core smoke | **FAILED** — harness defect, `saturn/` and `genmol/` missing from `PYTHONPATH`. Superseded |
| **505796** | cross-method core smoke, all four methods in their own envs | **COMPLETED — 24 of 24 checks passed.** `get_log_dir`, semaphore sizing, `compute_similarity` and the splits all intact for saturn, genmol, genetic_gfn and reinvent4. Verbatim in `43-core-smoke-505796.txt` |
| 429937 | `reinvent4/slurm/tests.slurm` | COMPLETED — 250 passed, 1 skipped, 2 pre-existing failures; no regression from the sizing-comment rewrite |
| 432161 | `oracle_saturation.slurm` (64 CPU) | FAILED — oracle initialized 0 receptors (`OUT_DIR` defaulted to an unwritable `/tmp`); timed 160 HTTP 400s per point as throughput. Defect fixed, see `11-` |
| 432166 | `oracle_saturation.slurm` (32 CPU) | FAILED — same defect |
| 432167 | `oracle_saturation.slurm` (96 CPU) | CANCELLED before start, same defect |
| 432171 | `oracle_saturation.slurm` (32 CPU, `7uyt`) | COMPLETED — 0.921 peak calls/s |
| 432172 | `oracle_saturation.slurm` (64 CPU, `7uyt`) | COMPLETED — 1.359 peak calls/s (×1.48 over 32, same node) |
| 432173 | `oracle_saturation.slurm` (96 CPU, `7uyt`) | COMPLETED — 1.865 peak calls/s |
| 432200 | `prove_scratch_fix.slurm` | COMPLETED — 6 of 8 new tests fail against the pre-fix tree; 258 pass against the fix |
| 432203 | `oracle_smoke.slurm` | COMPLETED — real oracle loads 11/11 receptors and scores on `7uyt` after the change |
| 432675 | `lead_vocab_feasibility.slurm` | COMPLETED — the prior represents 3/6 lead validation and **7/9 TEST** seeds; 4/6 and 8/9 after free stereo-stripping |
| 432679 | pilot re-derivation | COMPLETED — 427588's 2997 molecules: best Tanimoto 0.300 vs threshold 0.6, zero passers, no movement over the run |
| 426164 | B: lead generator sweep (Mol2Mol), `--array=1,11%2` | **Resolved 2026-12-16** (this row read "RUNNING (2 tasks, at 13:37)" until then): shard 11 exit 1 at 05:22 — the budget guard, 52/54 runs full; shard 1 TIMEOUT at 08:00 with 14/54 full. **Not results** — the `5ht1b` seeds were truncated (`23-`). Kept as this machine's only Mol2Mol lead timing: **0.3604 and 1.0869 s/call**, a 3x spread between arms. See `24-` |
| 426165 | C: lead mechanism screen, `--array=0-7%4` | **shards 0-1 COMPLETED; 2-3 FAILED** (4 of 18 runs short of budget each); **4-7 FAILED** (warm-up config invalid, 0 of 18 runs) |
| 426193/4/5 | A: hit grid seeds 0-9, parp1 / fa7 / 5ht1b, `--array=0-11%2` | **all 12 shards of all three COMPLETED** (last at 17:29). The full grid is available for the first time; `report.html` still shows the four-combination analysis of job 426368. |
| 426368 | `reinvent4/slurm/analyze_hit_sweep.slurm 426193 426194 426195` | **COMPLETED** — produced the hit results in `report.html` |
| 426372 | `reinvent4/slurm/analyze_lead_screen.slurm 426165` | **COMPLETED** — produced the lead results in `report.html` |
| 426560 | C resubmitted: warm-up arms 4-7 after the `lead_smiles` fix | **all four FAILED** — the fix worked (72/72 ran) but 66 of 72 wrote 0 oracle calls; root cause in `05-` |
| 427581 | `reinvent4/slurm/tests.slurm` | FAILED — 222 passed, 3 failed; one was a brittle source-grep test this change invalidated, now rewritten |
| 427582 | `reinvent4/slurm/tests.slurm` (rerun) | FAILED — **223 passed, 2 failed**; both are the pre-existing untracked-launcher failures of `02-`. Every `reinvent4/` test passes. |
| 427588 | `reinvent4/slurm/lead_pilot_reinvent.slurm` — the de-novo RNN on lead | FAILED (3 of 6 runs refused — the leads are outside the prior's vocabulary). The 3 that ran spent full budget; **zero H-passers**, best similarity 0.300 of a required 0.6. See `06-` |
| 427610 | `analyze_lead_screen.slurm` with `ROOTS=` pointing at the pilot | **COMPLETED** — 3 full runs, 3 fallback, 0.0 H-passers/run |
| 427600 | vocabulary check: which tokens of each lead the `.reinvent` prior lacks | **COMPLETED** — 34-token vocabulary, no stereo and no charged atoms |
| 427603 | what flattening each lead costs in ECFP4 similarity | **COMPLETED** — stereo free (1.0000), neutralising costs 0.847 / 0.657 on the two 5ht1b leads |

## The profile's name

`_machine.sh` selects a profile by SLURM's `ClusterName`. This cluster's `ClusterName` is
the literal string `slurm`, so the file had to be `machines/slurm.env`. Reports still
call the machine `yerevann-cluster`; that remains the citable short name. Renaming the
file would break automatic resolution and force `PMO_MACHINE=` on every submission.

## Open Babel

**3.1.0** (`Open Babel 3.1.0 -- Nov 30 2023`), from
`/mnt/weka/gsimonyan/envs/vina-oracle/bin/obabel`, reported by `preflight.sh`.

This is the same version `arubani` runs, so on this one axis the two machines' docking
scores are **not** separated by an Open Babel mismatch. That is not the same as saying
results are poolable — the hardware, the oracle concurrency and the CPU count all differ,
and the oracle does not reproduce at a fixed seed in any case
(`reports/2026-12-05-oracle-determinism/`). Recorded here because
`11-porting-the-experiments.md` asks for it, and because a later reader will want to know
the versions matched rather than having to assume.

## Index

| File | Covers |
|---|---|
| `01-two-silent-portability-bugs.md` | `scontrol` exit 1 killing every launcher; `set -e` leaking out of `_machine.sh` |
| `02-suite-depends-on-untracked-files.md` | Why both suites are green on `arubani` and red here at the same commit |
| `03-smoke-run.md` | The smoke run, Phase 0 criteria, and the 1.114x sizing ratio |
| `04-experiments-submitted.md` | A, B and C as submitted here, and what each sizing decision cost |
| `05-warmup-terminates-the-whole-run.md` | Why 66 of 72 warm-up runs scored nothing: a stage that ends on `max_steps` terminates ALL stages upstream |
| `06-reinvent-rnn-lead-pilot.md` | The de-novo RNN on lead — one algorithm for all three families, job 427588 |
| `07-hit-sweep-at-ten-seeds.md` | The hit grid at the paper's ten seeds: nothing significant, and `batch_size` reversed — job 428498 |
| `08-phase2-hit-and-spec.md` | Phase 2 complete for hit and spec — test and validation, all scored. Jobs 428510, 428511, 428512, 429048, 429049, 429060 |
| `13-lead-rnn-validation-grid.md` | The lead RNN validation grid: the inception vocabulary blocker that stopped 3 of 6 validation tasks, the stereo-strip/omit rule, the 12-combination grid and its `batch_size` deviation. Jobs 435135, 435261, 435270 |
| `14-lead-distributions.md` | Where the molecules actually are: the four scored distributions over all 431,712 validation molecules, the constraint cascade, and the seeds' own shortfall. Jobs 437377, 437378, 437408 |
| `15-lead-seed-floor.md` | Scoring the lead grid against the seed's own docking score instead of the hit floor: 5.77x more docking passers, still 0 through H, and the lead-as-its-own-passer trap. Jobs 437605, 437615, 437616, 437770 |
| `16-lead-validation-metric.md` | The validation metric as restated on 2026-12-10 (seed floor, strict comparison), the whole 24-combination grid under it, why no configuration can be selected, and the one molecule in 431,712 that cleared similarity. Jobs 439032, 439033, 439034, 439035, 439039 |
| `17-lead-similarity-by-task.md` | Similarity to the seed per protein, per seed molecule and per hyperparameter combination: 144 validation cells plus the 9 held-out tasks, and the three molecules that ever crossed the floor. Jobs 440926, 440927, 440934, 440941 |
| `18-hit-validation-cells.md` | The hit validation grid cell by cell: 12 configurations x 3 targets, mean hit rate ± sd over 10 seeds, the frozen row's validation numbers, and seed noise 2.8–15.7x the configuration spread. Jobs 442516, 442517, 442518 |
| `19-spec-validation-cells.md` | The spec validation grid cell by cell: 12 configurations x 2 antitargets, mean top-10 margin ± sd over 3 seeds, and an accidental replicate showing the same configuration and seeds give means 0.10–0.22 apart. Jobs 442556, 442557, 442558 |
| `20-lead-test-at-the-hit-row.md` | The 9 held-out lead tasks re-run at `sigma=128 batch=32`: 8.811 again, identical in every digit, and the out-of-sample check that the secondary diagnostic the lead row was selected on holds on 9/9 test tasks. Jobs 442597, 442598, 442620, 442621, 442624 |
| `21-paper-figures-with-a-reinvent4-row.md` | The paper's Figures 2, 3 and 4 with REINVENT4 as a fifth row: the three selection rules implemented, the Section 3.3 configuration check, where the row places, and the lead column's fallback signature in the published rows too. Jobs 446669, 446722, 446723, 446754, 446755 |
| `21-paper-figures.html` | The rendered page for `21-`: the three tables, five rows each, with the notes and the transcription checksum |
| `22-mol2mol-and-the-other-generators.md` | Should lead switch to Mol2Mol, and are LibInvent / LinkInvent worth adopting? What is already wired, the similarity evidence, the silent seed truncation, and the cost. Jobs 449665-449674 |
| `23-fixing-the-mol2mol-seed-truncation.md` | The fix for the silent token drop: the escapes ruled out by measurement, the repair ladder and why it differs from the RNN's, what changed, and what it means for the 126 run directories already on disk. Jobs 451725, 451729, 451730 |
| `24-sizing-the-mol2mol-grid-and-the-queue.md` | What a Mol2Mol lead run costs on this machine (0.36-1.09 s/call, a 3x spread between arms, re-read from job 426164), the 48-shard form that follows, the saturated queue of 2026-12-16, and the completion estimate. Job 451748 |
| `27-the-shard-shape-and-what-replicates-exposed.md` | Why the launcher's 9-worker VRAM cap is an A100 number on an H100 cluster; 18 workers measured 22 % faster at `sigma=128` and 36 % slower at `sigma=512`; 64 CPUs per GPU rejected on scheduling arithmetic. Then the determinism check, which found **the oracle, not the worker count** — and measured `5ht1b` moving by more than 2 kcal/mol on **21.7 %** of repeat dockings, against `parp1`'s 0.0 %. Jobs 461819, 461820, 461916 |
| `28-the-complete-grid.md` | All 48 configurations scored together. The grid's real result is **feasibility**: `sigma=512` spends the budget at either batch size, `sigma=128`/`batch=32` loses 59.7 % of its runs. The lead score separates nothing (22 clean arms span 1.07 against a 2.1 sd) and the F table is not reportable. 53 % fallback. Jobs 462971, 462976 |
| `29-the-qed-sa-top1-metric.md` | The lead metric with the hit docking floor dropped, scored both ways: QED+SA only (463926) and QED+SA+similarity (463949, adopted). Fallback falls from 53 % to 10 %. **Which axis matters depends on the filter** — `sigma` is strongest without similarity and null with it; `temperature=1.0` survives both. 17 arms tie at the top. Tables in `29-full-table-463926.txt` and `29-full-table-463949-with-similarity.txt` |
| `30-freezing-the-lead-row-and-phase-2.md` | Freezing the Mol2Mol lead row (`sigma=512`, `batch=32`, `dist=99999`, `temp=1.0`, `bucket=1000`) and submitting Phase 2 on the 9 held-out tasks. What each value rests on, the new config + 7 drift tests, and two `arubani` numbers corrected in the launcher (A100 VRAM arithmetic, an extrapolated walltime). Jobs 463963, 463967 |
| `31-phase-2-the-held-out-lead-result.md` | The first Mol2Mol lead Phase 2 number: **9.500** on the benchmark metric (48 % fallback), **9.770** on the rule the config was chosen under. Why the two splits' means are not comparable, what did transfer (budget feasibility, completely), and the seed-vs-floor finding. Jobs 463967, 464226, 464229, 464238 |
| `31-score-464226.txt` | Job 464226's output verbatim, both rules |
| `32-dropping-the-docking-floor.md` | The lead metric change of 2026-12-21: why, what it cost, the `geam` finding that no rerun is needed, all three lead Phase 2 roots rescored, and the differential. Jobs 471622, 471656, 471684, 471697 |
| `32-seeds-vs-constraints-471622.txt` | Job 471622's output verbatim: every lead seed against every constraint |
| `32-three-roots-471729-with-caveat.txt` | Job 471729's output verbatim: all three lead Phase 2 roots under the final filter, with the seed-fails-filter column |
| `32-reselection-471713.txt` | Job 471713's output verbatim: both validation grids re-selected under the new rule |
| `33-is-the-mol2mol-lead-work-finished.md` | Whether the Mol2Mol lead task is done: test split complete, validation complete in coverage but 21.2 % of runs truncated by `max_steps`, and why the frozen config survives it. Jobs 473946, 474044, 474346, 474357, 474373, 474375 |
| `33-coverage-474346.txt` | Job 474346's output verbatim: cell coverage and budget across the three grid roots and all three Phase 2 lead roots |
| `33-short-breakdown-474357.txt` | Job 474357's output verbatim: the 189 short runs by sweep job, arm, axis value and task |
| `33-rerank-474375.txt` | Job 474375's output verbatim: all 48 arms ranked on all runs and on full-budget runs only, with each arm's `max_steps` |
| `34-cost-of-redoing-truncated-cells.md` | What re-running the 162 truncated cells would cost, measured from each run's discovery curve: 33 of them are cheap, the `128/32` corner is infeasible at any price. Jobs 475075, 475080, 475083 |
| `34-discovery-curves-475075.txt` | Job 475075's output verbatim: curve fits, exponents and steps-to-budget under three models |
| `34-shard-costing-475080.txt` | Job 475080's output verbatim: hours per run, shard wall clock, per-arm worst case |
| `34-three-models-475083.txt` | Job 475083's output verbatim: both tiers priced under all three models |
| `35-redoing-the-33-cheap-truncated-cells.md` | Repairing the cheap tier: why the ceiling was the cause, the `--max_steps_slack` override, the sparse manifest-driven launcher, and job 479206 |
| `36-what-the-rerun-taught-us-about-the-cost-model.md` | The 33 repaired cells as held-out tests of the three cost models, why they scatter, and the dated correction to `34-`'s infeasibility claim |
| `37-does-the-metric-change-affect-the-rnn.md` | Whether the 2026-12-21 metric change forces RNN lead re-runs (it does not, and why the argument is generator-independent), and what the rescored RNN runs actually contain: the seed. Jobs 487245, 487250 |
| `37-rnn-passers-487245.txt` | Job 487245's output verbatim: what passes the lead filter in every RNN run |
| `37-rnn-improvers-487250.txt` | Job 487250's output verbatim: every recorded RNN improvement attributed to a molecule |
| `38-the-rnn-lead-row-as-a-measured-result.md` | The RNN lead row reported as measured, per the user's decision of 2026-12-24: the claim, the four-root table with the Mol2Mol control, why "measured" and not "failed", and the `earned`/`seed-win`/`no-improve` partition added to the scorer. Jobs 488920, 488939, 488956 |
| `38-rnn-as-measured-488956.txt` | Job 488956's output verbatim: all four roots under the instrumented scorer |
| `38-attribution-tests-488939.txt` | Job 488939's output verbatim: the 20 scorer tests |
| `39-what-the-spec-number-measures.md` | Specificity given the same treatment as hit and lead: the spec runs are real, but the metric is unconstrained — 80 % of the molecules setting 2.421 fail the task's own constraints, and the constrained value is 1.984. Jobs 490163, 490171 |
| `39-spec-margin-attribution-490163.txt` | Job 490163's output verbatim: all 15 Phase 2 spec histories |
| `39-spec-margin-source-490171.txt` | Job 490171's output verbatim: margin set against docking set |
| `40-both-lead-rules-504826.txt` | Job 504826's output verbatim: every lead test run under both rules |
| `41-fixing-the-leaderboard-lead-scorer.md` | The scorer fix: what was wrong, the change, five new tests, and the Section 3.3 refusal it exposed. Jobs 504876, 504889 |
| `42-the-mol2mol-grid-re-ranked.md` | The Mol2Mol lead grid over the repaired roots: the frozen arm survives at rank 1, the grid is NOT null (batch_size p=0.0022), and two data defects the row emission exposed |
| `43-preparing-the-rnn-merge.md` | The four merge decisions, the cross-method core smoke (24/24), the chemllama split, and what stripping Mol2Mol costs |
| `41-scorer-tests-504876.txt` | Job 504876's output verbatim: the changed file's tests and the full suite |
| `41-row-refused-504889.txt` | Job 504889's output verbatim: the refusal and its reason |
| `40-two-leaderboard-rows.md` | The 2026-12-26 decision to report `REINVENT4-RNN` and `REINVENT4-Mol2Mol` separately, with the full inventory of what each row still needs and why Mol2Mol on hit/spec is new work rather than a re-run |
| `35-clean-arms-479706.txt` | Job 479706's output verbatim: clean-arm count over all four roots |
| `36-model-scorecard-479665.txt` | Job 479665's output verbatim: predicted vs actual steps for all 33 cells |
| `36-replicate-spread-479668.txt` | Job 479668's output verbatim: old run vs re-run at the same seed |
| `31-seed-vs-floor-464244-repo-tool.txt` | Job 464244's output verbatim: validation **6/6**, test 7/9, **13/15** across the benchmark |
| `26-the-grid-result-and-what-it-selects.md` | The grid's result: `sigma=512` spends 216/216 budgets where `sigma=128` loses 26 of 190 and runs 3x slower per call; `temperature` the only significant axis and three reasons not to overclaim it; 48% fallback; what the measurement selects. Jobs 453185, 454584, 454599-454601 |
| `25-the-screen-and-a-grid-that-cannot-spend-its-budget.md` | The screen's result: a 3.2x cost spread between arms, three of six tasks at index 0 stopping on `max_steps` rather than budget, the index->config mapping verified, and the seed repair confirmed against the real oracle. Then the two boundary probes that found the cause -- **`batch_size`, not `temperature`, `distance_threshold` or `bucket_size`** -- and the grid that follows from it. Jobs 451748, 452258, 452799, 453185 |
| `09-spec-hyperparameter-grid.md` | The spec grid: why it was run, the bare-argmax switch rule, two defects found first, and the result — no axis significant, argmax = the frozen row. Jobs 429068, 429069, 435095 |
| `10-sweep-resource-utilisation.md` | What a sweep task actually uses: 98.5% CPU, 7.9 G of 24 G, GPU unmeasured — and the 6-worker/128-CPU spec shape that follows. Job 429937 |
| `11-oracle-scaling-probe.md` | Does throughput scale with cores? The probe ported off arubani, the empty-oracle defect it found, jobs 432171-432173 |
| `12-lead-state-and-the-rnn-question.md` | Lead: no validation grid exists for either generator; the RNN pilot's zero-passer result re-derived; the vocabulary objection partly retracted. Jobs 432675, 432679 |
| `report.html` | **Phase 1 research report**: benchmark definition, design, hit-grid ANOVA (jobs 426368, 426372), lead screen, threats to validity, conclusions |

**The Mol2Mol lead grid is not null, and its frozen arm survives the repair.** Re-ranked
over all four roots under the current rule (job 505020), `512/32/99999/1.0/1000` is still
rank 1 at 9.511 ± 1.628, and the grid discriminates where every RNN grid tied: `batch_size`
p = 0.0022, `sigma` x `batch_size` p = 0.0004. `seed-win` is 0 on all 48 arms and `earned`
is 14-22, so unlike the RNN these are the model's own molecules. Emitting the row was
nevertheless refused (505068) on 162 under-budget validation runs; the census (505105)
splits those into 50 superseded duplicates and 139 orphans, **every orphan inside the
`128/32` corner**. The corner is probably worse but **not excluded** (505107: its best arm
ranks 7 of 48 on n = 3, and its surviving runs are a biased sample). See `42-`.

**The REINVENT4-RNN lead row is now protocol-correct: 8.8370 kcal/mol** (job 505342,
config `512/64/1000`, budget 1000, 27 verified runs). It emitted without a refusal, so
the frozen row, the test tree and the validation argmax finally agree. The cell moved
−0.011 from the old tree's 8.8481, which is the selection's own 0.011 margin reversing
sign on the test split — the selection was noise, demonstrated rather than argued.
`earned` is **0 on all 27 test runs and all 432 validation runs**: the row measures that
the de novo RNN cannot satisfy a similarity-0.60 constraint, not its lead optimisation.

## Open items
- [x] ~~**Does the 2026-12-21 metric change affect the RNN lead runs?**~~ **Answered
      2026-12-23** (jobs 487245, 487250): no re-runs — `geam` has no floor in it — but
      the rescored RNN grid measures the seed, not the model. See `37-`.
- [x] ~~**Decide what the RNN lead row reports.**~~ **Decided 2026-12-24 by the user:
      report as measured.** The claim, the evidence and the scorer change that makes the
      number carry it are in `38-`. The scorer now prints `earned` beside every lead row,
      so 8.848 can no longer be read as the model's score.
- [ ] **`paper_tables.py` cannot separate a seed-win from an earned win.** It uses
      `analyze_lead_screen.score_run` (the OLD rule, a 4-tuple consumed in four places),
      so the attribution added to `score_lead_qedsa.py` does not reach the leaderboard
      row. It is not silent — it reports per-task fallback counts and inception
      dispositions — but the distinction `38-` turns on is absent there.
- [x] ~~**DECIDE: run 27 RNN lead test runs at `512/64/1000`.**~~ **Decided 2026-12-26
      by the user: run them.** The frozen lead RNN row moved to `512/64/1000` in
      `BEST_HPARAMS.md` (exp 11), `reinvent4/configs/lead_reinvent.json` and
      `phase2_lead_reinvent.slurm`; the § footnote records that the selection is 0.011
      against a per-run sd of 1.169 and contradicts the old secondary diagnostic. Suite
      re-run clean after the change (job 504911, 435 passed, same 2 failures, same 4
      foreign errors). See `41-`.
- [x] ~~**Job 504915 is PENDING and unverified.**~~ **COMPLETED and verified**
      (job 505342): 27 histories, all at budget 1000, all at `(512, 64, 1000)`, tasks
      matching `LEAD_TEST_TASKS`. The row emitted with no refusal — the Section 3.3
      check now passes on its merits. **REINVENT4-RNN lead = 8.8370**, `earned 0`. The
      recorded prediction held; the re-run moved the cell by **−0.011**, so the arm that
      won validation by 0.011 lost the test split by 0.011. See `41-`.
- [ ] **DECIDE: complete the Mol2Mol `128/32` corner (~342 GPU-hours) or declare it
      unrun and report a 36-arm grid.** 139 orphan cells, all inside it. Job 505107 says
      it is probably worse but not excluded. Blocks the `REINVENT4-Mol2Mol` row. See `42-`.
- [ ] **`paper_tables.py` must drop superseded duplicates** — 33 of the 162 runs it
      refuses on are partial attempts whose cell was later re-run to completion.
- [ ] **`score_lead_qedsa.py` folds short runs into the arm mean**, which biases them
      low. The order behind rank 1 changes when this is fixed; `33-`'s table has the
      same contamination.
- [ ] ~~**`paper_tables.py`'s lead path blocks the RNN row.**~~ **Fixed 2026-12-26**
      (job 504876): lead is scored by `score_lead_qedsa`, `attribution_*` partitions
      every run, `paper_rule_test` keeps the superseded number for comparison with the
      published rows, and a one-family row is allowed so Mol2Mol can be lead-only.
      Superseded detail kept below for the record.
      ORIGINAL ITEM: It scores lead through
      `analyze_lead_screen.score_run` (old 4-tuple rule, four consumers). Job **446754**
      already emitted the row on 2026-12-14 — hit 6.4417 %, spec 2.4211, lead **8.8111**
      — but 8.811 is the SUPERSEDED metric (the current one gives 8.848 on the same
      tree, job 488956), and the output cannot distinguish a seed-win from an earned win.
      It is not silent: `fallback_test` reads 3 of 3 on all nine test tasks. **Job 504826
      shows the same defect costs Mol2Mol seven times as much**: the old rule applies the
      per-target HIT docking floor, which the 2026-12-21 change removed, and that drops
      the Mol2Mol test row from 9.7704 to **9.5000** (7 of 27 runs suppressed to
      fallback, `parp1` [2] losing ~1.5 kcal/mol on all three seeds) against the RNN's
      0.04. **So this is Mol2Mol's blocker, not RNN cleanup.** See `40-`.
- [ ] **Where would a Mol2Mol hit/spec input molecule come from?** `reinvent_hit_runner.py`
      is RNN-only by design and Mol2Mol needs an input the two de-novo families do not
      define. Any choice — known active, prior sample, scaffold, evolving pool — is a
      declared deviation. Raised in `40-`, not decided; nothing is scheduled.
- [ ] **Decide whether the spec row carries a constrained margin beside 2.421.**
      `39-` measures it — 1.984 on test, 1.675 on validation, computable in 15 of 15
      runs — but only for REINVENT4: the other four methods' spec numbers are
      transcribed from the paper's figures and their trees hold no `history.csv`. A
      constrained REINVENT4 cell beside four unconstrained ones would mislead more than
      the present table. Raised in `39-`, not decided.
- [ ] **The spec metric is unconstrained and the spec reward is not.**
      `metric_spec_margin_topk_mean` scores the top-10 margin over every row;
      `_geam_rewards` optimises `margin x dock x qed x sa`. The repo follows the paper's
      reported statistic deliberately (`test_paper_conformance.py:317`), so this is a
      caveat to carry, not a defect to fix — but every sentence claiming REINVENT4
      "finds specific binders" needs the qualification in `39-`.
- [ ] **Decide how the RNN lead row is PRESENTED in the paper figure.** `38-` settles
      what the number means; it does not settle how a row reading 8.848 with `earned 0`
      sits in a table beside methods whose scores were earned.
- [ ] **The RNN lead validation grid cannot select a configuration.** 24 arms span
      6.717–6.750 (range 0.033) against a per-run sd of ~1.15, because every arm scores
      the same seeds. Any argmax over it is noise. `20-`'s nominal argmax and the
      untested `512/64/1000` row inherit this.
- [ ] **150 of 450 RNN validation runs ran with no inception seed** — the prior's
      34-token vocabulary cannot spell a third of the leads even stereo-stripped. Those
      runs are structurally incapable of producing a passer. Decide whether they belong
      in the grid's denominator.
- [x] ~~**A similarity threshold of 0.4 is untested for the RNN.**~~ **Decided
      2026-12-24 by the user: leave the row here — the 0.4 grid is not to be run.** The
      benchmark's lead threshold is 0.60 and the reported row is the row at 0.60. The
      question itself is unanswered, not resolved: whether the RNN's failure is specific
      to 0.60 or holds at any similarity constraint rests only on the counts from job
      487245 (69 of 450 runs reached 0.40 at least once, 23 reached 0.50, 1 reached
      0.60), which are suggestive and not a measurement. See `38-`.

- [x] ~~**162 of 864 Mol2Mol lead validation cells have no full-budget run** — measure
      the marginal new-molecule rate before sizing a re-run.~~ **Measured 2026-12-21**
      (jobs 475075, 475080, 475083). Discovery goes as step^0.283; doubling the molecules
      found costs ~11.6x the steps. The 162 cells split in two, and the split is robust
      across all three extrapolation models. See `34-`.
- [x] ~~**Run the 33 cheap truncated cells** (`128/64/*` and `512/32/*`).~~ **Submitted
      2026-12-22 as job 479206** (4 shards, not the 2 in `34-`: at the VRAM cap of 9
      concurrent Mol2Mol runs, 4 shards cover all 33 in one wave instead of two). Running,
      **not yet verified**. See `35-`.
- [x] ~~**Verify 479206**: 33 of 33 cells at 1000 calls, 0 short.~~ **Done 2026-12-22** —
      all four shards exit 0, 33 of 33 at budget, 15.5 GPU-hours against ~22 estimated.
- [x] ~~**Confirm the grid reaches 36 of 48 clean arms.**~~ **Done 2026-12-22** (job
      479706): **36 of 48 clean, up from 22**, 0 dirty arms outside the `128/32` corner,
      735 of 864 cells with a full-budget run.
- [ ] **Re-rank the arms and redo the `sigma`/`batch_size` marginals over the new root.**
      Coverage is confirmed; the per-arm means are not. The frozen
      `512/32/99999/1.0/1000` ranked 1st on all 891 runs and 3rd on full-budget runs only
      (`33-`), and four `512/32` arms were among the dirty ones.
- [ ] **Re-check the frozen config once `512/32/*` is clean.** The survivorship argument
      in `33-` was about `128/32`, but four `512/32` arms were dirty too, and the frozen
      arm is itself a `512/32`.
- [ ] **`.gitignore:57`'s `*rerun*` rule is a trap.** It silently hid report `34-` (renamed)
      and then the re-run manifest and its test (now negated at lines 81-82). `git status`
      gives no warning. Check `git check-ignore -v` after adding any file whose name
      contains `rerun` or `plot`.
- [ ] **Re-decide the `128/32` corner — `34-`'s infeasibility figure is corrected.**
      Jobs 479665/479668 show the extrapolation that produced it has per-cell errors up
      to 16x and rests on a false premise: replicates at an identical seed differ by up
      to 14x, so projecting one trajectory forward does not characterise the cell. The
      ordering stands, the 10,523 GPU-hour figure and "not submittable" do not. Under the
      linear model — which scored exactly as well as the power law — the corner is 342
      GPU-hours with a longest run of 64.6 h, inside `research`'s 121 h MaxTime. The
      24 GPU-hour pilot is now the cheap way to settle it. See `36-`.
- [ ] **Within-cell replicate variance belongs in every caption from this grid.** 13 of
      33 cells differ by more than 2x between replicates at the same seed (job 479668).
      Seed-to-seed spread is a floor on the uncertainty, not an estimate of it. This is a
      fifth, independent objection to the F table (job 462976) and the `28-` marginals.
- [ ] ~~**`128/32/*` is infeasible, not unmeasured.**~~ *Superseded by the item above.* 156 runs, **342 GPU-hours even under
      the optimistic model** and 10,523 under the realistic one, with 0 of 9 shards
      fitting a 10 h walltime and the worst runs exceeding `research`'s 5-day `MaxTime`.
      At `sigma=128`/`batch=32` Mol2Mol exhausts the seed's neighbourhood before 1000
      distinct molecules — a duplicate rate above 99.5 %. **Decide whether to report this
      as a result rather than a gap.** A 24 GPU-hour pilot on the worst arm would settle
      it empirically. See `34-`.
- [ ] **The grid's `sigma` and `batch_size` marginals are confounded with truncation.**
      The two axes with the largest nominal effects are the two that predict being cut
      off early, so the grid cannot separate "searches badly" from "was stopped". This
      is a fifth objection to the F table (job 462976) and to the `28-` marginals. The
      *selection* is unaffected — see the next item. See `33-`.
- [x] ~~**Is the frozen Mol2Mol config an artefact of truncation?**~~ **No, checked
      2026-12-21 as job 474375.** `512/32/99999/1.0/1000` is 18/18 full budget and rank
      1 of 48 on all runs. On full-budget runs only it is rank 3, behind two arms scored
      on **4 and 3** runs out of 18 — survivorship within a badly truncated arm, not a
      better configuration. It is the best arm with complete data under either ranking.
- [ ] **The 21.2 % truncation rate must travel with every figure from this grid**,
      next to the 53 % fallback rate already flagged below.
- [ ] **Nothing pins the budget guard's behaviour on a short run.** It printed every
      offending path and exited 1 on jobs 453185/461750/461916, which is why those array
      tasks read `FAILED`. No test would catch it regressing to silence.
- [ ] **The coverage audit lives in `/mnt/weka/gsimonyan/scratch/`, not the repo.**
      `m2m_coverage.py`, `m2m_short_breakdown.py` and `m2m_rerank.py` with their
      wrappers. Two of the three wrappers were wrong on first submission (arubani's
      conda path; the wrong interpreter). If this audit is repeated it should be a
      `reinvent4/tools/` script with a `_machine.sh` wrapper.
- [ ] **`fa7` [2] measures nothing and still counts for a ninth of the lead score.** 3/3
      no-improve *and* its seed fails the filter, so its 8.500 is a molecule the filter
      rejects. Decide whether to report it, exclude it, or carry it with a mark.

- [x] **Decide whether QED and SA should also come out of the lead filter.** Decided
      2026-12-21: **leave them in.** The filter is final. The consequence -- 10 of 15
      seeds fail it -- is accepted, and the scorer now prints it per task. See `32-`.
- [x] ~~**Pin the two implementations' equivalence in a test.**~~ **Done 2026-12-26**
      (job 504876): `test_the_two_lead_scorers_agree_on_the_score` in
      `reinvent4/tests/test_paper_tables.py` compares `score_run(floor="seed")` against
      `score_run_qedsa` on five synthetic histories — beats the seed below the hit floor,
      beats nothing, the seed re-docked higher, docks superbly but too dissimilar, and an
      exact tie. Job 471684's one-off is now a standing test. See `41-`.
- [ ] **Reports `28-` and `29-` still present the superseded rule as the benchmark one.**
      The numbers in them are fine; the labelling is now wrong.

- [x] **Decide whether the lead metric's fallback should be the seed's score at all.**
      Resolved 2026-12-21: the user dropped the per-target docking floor from the lead
      filter. The fallback stays, and is now coherent on 5 of 15 tasks rather than 0.
      See `32-` for what remains incoherent.
- [ ] **Decide how `parp1` [2], `fa7` [2] and `braf` [0] are reported.** All three are
      pure fallback on the benchmark rule with zero H-passers per run; their rows are seed
      molecules. Report them as results, or flag the metric as uninformative there?
- [ ] **The 48 % fallback must travel with the 9.500** in every caption, as the 53 % must
      with every grid figure. Neither is in a caption yet.
- [ ] **The test split's no-improve rate is four times the validation split's** (22 % vs
      5.6 %), driven by `fa7` [2] (3/3) and `braf` [0] (2/3). Not separable from this run:
      the test split changes targets and start molecules at once.
- [ ] **9.770 has no baseline beside it.** The two Reinvent RNN variants are now scored
      on the lead test split (8.848, 8.833) but both are nulls, so they bound nothing. No
      method outside REINVENT4 has been scored on the lead test split.

- [x] **`runner_common.py:229` fixed** 2026-12-08. It wrote `{"lead_smiles": [lead_smiles]}`
      where `reinvent.scoring.config.collect_params` already appends one entry per
      endpoint, so the component received `[[str]]` and pydantic rejected every warm-up
      config. Now a plain string, matching `reinvent_lead_runner.py:250`. Two regression
      tests added: one drives `get_components`, REINVENT4's own parameter collection,
      which is the step the old test skipped; one couples the warm-up and scoring stages
      so they cannot diverge again. **Proved to fail against the pre-fix code** on job
      426559 (a throwaway copy with the defect restored) and to pass on job 426555
      (2 failed, 215 passed — the 2 are the pre-existing untracked-launcher failures).
      C's shards 4-7 resubmitted as **job 426560**.
- [ ] **Decide how the warm-up stage should terminate.** 426560's four arms all failed:
      66 of 72 warm-up stages never reached `max_score` 0.65 within `max_steps` 300, and
      upstream terminates *all* stages when one ends on its step ceiling, so the budgeted
      stage never ran. Three options, none clearly right, in `05-`. **Nothing is
      resubmitted until this is decided** — the warm-up mechanism remains unmeasured.
- [x] **Re-ran `analyze_hit_sweep.slurm 426193 426194 426195`** 2026-12-09 as job
      `428498`, over all 360 runs (12 combinations x 3 targets x seeds 0-9, every one with
      exactly 3000 history rows). **No axis clears p = 0.05**, and `batch_size` -- the one
      axis the frozen row rested on -- *reversed sign*: 1.041x for 32 at 3 seeds became
      1.019x for 64 at 10, at p = 0.0625. See `07-hit-sweep-at-ten-seeds.md`.
- [x] **Frozen REINVENT4 hit row decided** 2026-12-09: keep
      `sigma=128, batch_size=32, bucket_size=3000`, rewrite the justification. All three
      axes are now recorded as frozen on *absence* of evidence, and the `batch_size` = 32
      selection is explicitly retracted. Applied to `BEST_HPARAMS.md` (both the † and ‡
      footnotes), `reinvent4/tests/test_frozen_hit_config.py` and
      `reinvent4/hit/hparams.yaml`. No config file changed, because no value changed.
- [x] **`report.html` regenerated** 2026-12-09 from all 360 runs. Its figures are no longer
      hand-transcribed: `reinvent4/tools/render_hit_figures.py` (new) emits them from the
      result tree together with a `provenance.json` naming the roots, shards, seeds and run
      count, and refuses outright if any (combination, seed) cell is missing -- so the failure
      that made the page stale is now a dead job rather than a quiet figure. Submitted as job
      `428505` via `reinvent4/slurm/render_hit_figures.slurm` (new). A copy of the provenance
      sits beside the page as `figure-provenance.json`.
- [ ] Score the screen across BOTH submissions once 426560 lands:
      `sbatch reinvent4/slurm/analyze_lead_screen.slurm 426165 426560`. Arms 0-3 live
      under `lead-426165`, arms 4-7 under `lead-426560`; the launcher now takes several
      job ids for exactly this.
- [ ] **Raise the `%2` / `%4` array throttles.** They were sized from `arubani`'s
      128-CPU QOS cap; here the binding limit is `researcher: gres/gpu=14`. Tasks sat
      `PENDING` with reason `JobArrayTaskLimit` while GPUs were free.
- [ ] Decide what to do with the 8 short-budget runs in C's gated arms (817-995 calls of
      1000, all on `start_mol_idx-1`). The grid file predicted it: gated molecules cost a
      step but no budget, so a gated arm can bind on `max_steps` first.
- [ ] `reinvent4/tools/analyze_lead_screen.py` is new and **has no test**. It takes its
      thresholds from `verify_phase0.constraints_for`, but every number in `report.html`
      section 5 depends on it.
- [ ] Re-size `--time`/`--mem` from the finished tasks: A used 1:03 mean of 5:30 and
      17.1 GiB of 80G; C used 2:37 max of 22:30 and 15.9 GiB of 48G.
- [ ] Decide `02-`'s open question: scope the two conformance tests to `git ls-files`,
      or clear the four stale untracked launchers, or both.
- [x] **Reinvent-RNN lead variant: answered, do not pursue** (job 427588, 2026-12-08).
      The prior's 34-token vocabulary cannot express 3 of the 6 validation leads, and on
      the other 3 the best of 2997 generated molecules reached Tanimoto 0.300 against a
      0.6 threshold — zero passers. The gap is bounded by gradient steps (~31 at this
      budget), which no hyperparameter changes. Full reasoning in `06-`.
- [x] ~~**Decide the REINVENT4 leaderboard naming policy.**~~ **Decided 2026-12-26 by
      the user: two rows, `REINVENT4-RNN` and `REINVENT4-Mol2Mol`.** Mol2Mol does not
      stand in for the RNN on lead; the RNN's negative lead result is reported as its
      own. `06-`'s recommendation is adopted with that one change — the RNN row carries
      lead too, rather than ceding it. `BEST_HPARAMS.md` already holds two REINVENT4
      Lead rows, one per generator. See `40-` for what each row still needs.
- [x] **Phase 2 hit test and spec validation are done and scored** (2026-12-09). Hit test:
      `braf` 2.623 %, `jak2` 10.260 % (job 428510, scored 429048). Spec validation: top-10
      margin 2.553 / 1.793 (job 428511, scored 429049). Every history verified at exactly
      3000 rows. See `08-`.
- [x] **Phase 2 spec TEST is done and scored** (2026-12-09, job 428512, scored 429060).
      Mean top-10 margin 2.421. All 35 Phase 2 histories verified at exactly 3000 rows.
- [x] ~~**Phase 2 *lead* remains gated** — on the warm-up termination decision (`05-`)
      and on the leaderboard naming policy (`06-`), since the lead row needs Mol2Mol, not
      the RNN.~~ **Superseded 2026-12-26.** Both lead paths have since been run — RNN
      (436089, 442598) and Mol2Mol (463967) — and the naming policy is decided: they are
      two rows, so neither gates the other. See `40-`.
- [x] **The spec hyperparameter grid is done** (jobs 429068, 429069 — 72 runs,
      216,000 calls; analysed by job 435095). No axis significant at 0.05 (`sigma`
      p=0.835, `batch_size` p=0.431, `bucket_size` p=0.590); argmax is the frozen row
      itself, so the bare-argmax switch rule fires no change and `phase2_spec.slurm` is
      not re-run. Gap to second-best 0.0167 against a 95 % LSD of 0.2390, so the ranking
      inside the grid is noise. See `09-` Results.
- [x] **`BEST_HPARAMS.md`'s ‡ footnote rewritten** — "spec's optimum is unmeasured"
      becomes "measured and flat"; the exp-index column for the spec row is now `1`.
- [x] **Hit validation now has a per-cell table** (2026-12-11, job `442517`). The 360-run
      sweep had only ever been analysed as an ANOVA, so the only hit validation numbers in
      the reports were a prose spread ("2 % to 24 %") naming no configuration. All 36
      (target, configuration) cells are now printed with their 10-seed sd, and the frozen
      row's validation numbers exist for the first time: `parp1` 6.350 ± 0.272, `fa7`
      1.917 ± 0.154, `5ht1b` 24.617 ± 3.435, mean 10.961 %. Reproduced cell-for-cell
      against job `428505`'s `figures.json`. See `18-`.
- [x] **The spec grid now has a per-cell table too** (2026-12-11, job `442558`). All 24
      cells printed; at the frozen row `6nzp_7uyt` 2.010 ± 0.306 and `6nzp_5ut5`
      2.657 ± 0.263, mean 2.333. `hit_validation_cells.py` was generalised into
      `validation_cells.py` with a `--category {hit,spec}` switch, scoring through
      `score_phase2.score_run`; job `442557` confirms the hit table is unchanged by that.
      See `19-`.
- [x] **The lead test tasks were re-run at the hit/spec row** (2026-12-11, job `442598`,
      scored `442620`): `sigma=128, batch_size=32, bucket_size=1000` returns **8.811**,
      27/27 fallback, identical to job `436089` in every digit. `13-`'s advance prediction
      is now measured. Job `442621` adds the out-of-sample check of the secondary
      diagnostic the lead row was chosen on: the frozen row leads on **9 of 9** held-out
      tasks by a mean 0.0059 of Tanimoto, against 0.0053 predicted from the validation
      marginals — correct, and ~1.2 % of the 0.49 gap that would matter. See `20-`.
- [ ] **`PHASE2_LEAD_CONFIG_FROZEN=1` now gates ablations as well as leaderboard runs**, so
      the acknowledgement it was built to force has been diluted. A separate
      `PHASE2_LEAD_ABLATION=1` requiring a non-default `TASK_LABEL` would restore it.
- [ ] **The same spec configuration measured twice differs by 0.10–0.22 kcal/mol.** Job
      `428511` and the frozen cell of `429068`/`429069` share configuration, budget, tasks
      and seeds 0–2, and disagree by more than their reported precision. Two different
      launchers are involved (`validate_spec.slurm` vs `sweep_array.slurm`), so it is not
      a clean replicate and the cause is unestablished. Until it is, no spec margin should
      be quoted to better than ~0.2. See `19-`. **Now load-bearing for a second claim:**
      `39-`'s constrained-vs-reported gaps (0.44 test, 0.50 validation) are 2-2.5x this
      figure, which is what makes them readable as real rather than as replicate scatter.
- [ ] **Apply the measured walltime/memory re-size** worked out in `08-` Results: hit
      5 h → 2 h 30 m and 32 G → 24 G; spec 9 h → 6 h 30 m. The `#SBATCH` lines still carry
      pre-measurement guesses.
- [ ] **Add a test pinning the launchers' frozen-config assertions to `BEST_HPARAMS.md`.**
      Both `phase2_hit.slurm` and `phase2_spec.slurm` asserted `bucket_size=25` against
      configs holding 3000 and would have aborted at second one;
      `test_frozen_hit_config.py` checks the configs but never the launchers. Fixed in the
      scripts 2026-12-09, not yet pinned by a test.
- [ ] The five jobs queued on `arubani` (`500428`, `500437`, `500438`, `500439`,
      `500444`) must be cancelled if the same experiments are run here. Two machines
      writing the same `BEST_HPARAMS.md` row is the failure `11-` exists to prevent.
      **Cannot be done from here** — it needs a shell on `arubani`.
- [ ] `preflight.sh` section 8 prints `DefMemPerCPU = <unknown>` on this machine: the
      value is not in `scontrol show config` here, only per-partition
      (`scontrol show partition research` → `DefMemPerCPU=8192`, which is what the
      profile records). Harmless, but the check cannot confirm the profile here.
- [ ] `benchmark/slurm/`'s probe scripts still carry `arubani` `#SBATCH` blocks. Not
      adapted — they are diagnostics, not experiments.
- [x] **Docking throughput scales with cores, sublinearly** — measured 2026-12-10, jobs
      432171/432172/432173 at 32/64/96 CPUs on `7uyt`: 0.921 / 1.359 / 1.865 peak calls/s.
      Doubling cores buys ×1.48, not ×2 (exponent 0.56 on the clean same-node step), so
      64 → 128 should be expected to give ~×1.5. The 6-worker/128-CPU resize still wins
      — one wave instead of two under the 14-card QOS, ~6.7 h against ~9.9 h — but costs
      **+36% core-hours** on a shared partition. 128 itself is still unmeasured
      (`research_cpu` caps at `MaxCPUsPerNode=96`), so that ×1.5 is an extrapolation from a
      measured exponent. **REJECTED on that costing** (user, 2026-12-10): the spec shape
      stays at 3 workers / 64 CPUs, the shape arrays 429068/429069 ran. The alternative is
      kept in the launcher with its exponent and price so it is re-decidable without
      re-measuring. See `11-oracle-scaling-probe.md`.
- [ ] **The saturation probe's process-count instrument does not work on a shared node.**
      `count_of` uses `pgrep -u $USER` and `load1` comes from node-wide `/proc/loadavg`, so
      both count other jobs — ours included. Its printed rule "`load1 >= CPUS` at the knee
      → CPU-bound" is therefore unusable here and should not be quoted. Only `calls_per_s`
      is per-job. Needs a cgroup-scoped instrument, or the guidance removed.
- [ ] **Arm 4 of the saturation probe was not run.** It scores REAL generated molecules
      (`SMILES_FILE=<a shard's history.csv>`) rather than the built-in pool of 16 small drug
      molecules, and it is the only thing that would make the probe's ABSOLUTE throughput
      comparable with a sweep's. Until then only ratios across core counts are usable.
- [x] **`benchmark/slurm/oracle_saturation.slurm` ported off `arubani`** 2026-12-09 —
      partition, log paths and interpreter now come from `_machine.sh`, and the stale
      "QOS cpu cap = 128" justification is corrected (`PMO_QOS_CPU_CAP=0` here). The other
      probe scripts in `benchmark/slurm/` are still unported.
- [x] **`OUT_DIR` defaulting to `/tmp` made the oracle initialize ZERO receptors here**
      (job 432161) — `/tmp/tmp` is a fixed path under a world-writable root, so whichever
      account creates it on a node owns it and every other account gets EACCES there for
      the life of the node. Fixed at source 2026-12-09: no `OUT_DIR` now means
      `tempfile.mkdtemp` (unique, 0700), an unwritable `OUT_DIR` raises an error naming the
      variables, and an oracle that loads zero receptors refuses to start instead of serving
      HTTP 400s that look like timings. 8 tests in
      `benchmark/tests/test_docking_scratch_dir.py`; **6 of them proved to fail against the
      pre-fix tree on job 432200**, and job 432203 confirmed a real oracle still loads 11/11
      receptors and scores. See `11-oracle-scaling-probe.md`.
- [ ] **GPU utilisation during a sweep is unmeasured on this machine.** `srun --overlap`
      and `sstat` both fail from the submit host (`Communication connection failure`), so
      the "the card is nearly idle" claim that the whole per-card sizing argument rests on
      comes from job 500294 on `arubani`, a different machine and a *hit* task.
- [ ] **LEAD IS THE OPEN FAMILY, and it needs a decision before any compute.** No lead
      validation grid exists for EITHER generator — 426164/426165/426560 are the warm-up
      mechanism screen (all `lead_m2m`, mostly FAILED), not a grid. The Reinvent-RNN pilot
      scores zero passers (verified, job 432679) and the gap does not close over the run,
      so an RNN lead grid is predicted to be 100% fallback. Three options in `12-`: run it
      anyway as the honest negative, keep Mol2Mol and label the rows by variant, or run the
      RNN grid with `batch_size` pushed DOWN to buy gradient steps. Whichever is chosen, a
      lead validation grid must be run first.
- [x] **Checked the held-out leads for the vocabulary problem** (job 432675) — `06-`'s
      open decision 2. The test split is far better than validation: 7/9 against 3/6, and
      8/9 against 4/6 once stereo is stripped, which is free by the benchmark's own
      fingerprint. `06-`'s "cannot represent half its own validation set" is corrected in
      `12-`; the vocabulary is not the blocker, the similarity gap is.
- [x] **The paper's Figures 2, 3 and 4 now carry a REINVENT4 row** (2026-12-14, jobs
      446723 and 446754, written up in `21-`). All three selection rules are implemented
      from the grids rather than approximated, and the Section 3.3 check — that the Phase 2
      runs were made at the configuration the validation grid selects — passes for hit and
      spec uniquely and for lead inside its 24-way tie. On the test leaderboard REINVENT4
      places 4/5 on hit, 4/5 on spec and 5/5 on lead.
- [ ] **Saturn's published `Lead braf seed0`, 9.07, is below that seed molecule's recorded
      docking score of 9.30**, which the paper's own fallback rule should have floored. Read
      off a by-eye transcription of their figure, so it is an observation to check against
      the paper's text, not a finding. See `21-`.
- [ ] **The published rows' intervals are not transcribed.** `benchmark/paper_figure_rows.json`
      carries point estimates only, so the page cannot say whether a gap is inside seed
      noise. Transcribing them needs the same care and the same checksum as the cells.
- [x] **Mol2Mol silently drops a token from all three `5ht1b` lead seeds**, `5ht1b`
      mol 2 among them, which is a TEST task (job 449672). **Fixed 2026-12-16** by
      `reinvent4/m2m_seed.py`: the seed goes through a repair ladder, a substitute below
      the run's `sim_thr` is refused, and `m2m_seed.json` records the choice per run.
      Verified on jobs 451729 and 451730. See `23-`.
- [x] **`reinvent4/README.md` claims Mol2Mol covers all 15 lead seeds.** It covers 12
      cleanly and repairs 3 (job 449667). **Corrected 2026-12-16**, see `23-`.
- [ ] **The 126 Mol2Mol run directories with a `5ht1b` seed ran on a truncated input.**
      Verified by reading `seed.smi` in the job 426560 tree. Their numbers stand as
      measured, but `22-`'s per-task `5ht1b` figures (mean 0.5533 / 0.5028, 22.0 % / 8.2 %
      over the floor) are a truncated generator's and must not be quoted as Mol2Mol's.
      Nothing re-run. See `23-`.
- [ ] **Historical Mol2Mol run directories have no `m2m_seed.json`.** Absence currently
      means "written before 2026-12-16", which is a convention, not a check. If those
      trees are re-analysed, make it explicit.
- [ ] **`config_key` reads three axes; `lead/hparams.yaml` sweeps five.** A 48-combination
      Mol2Mol grid would pool into 8 arms silently. Already visible: job 449674 read the
      screen's 4 arms as 2 combinations. Fix before any grid with `temperature` or
      `distance_threshold`, or freeze those axes. **Now load-bearing (2026-12-17):** job
      453185 varies sigma, `distance_threshold`, `temperature` and `bucket_size`, but the
      key reads only (sigma, batch_size, bucket_size) and `batch_size` is constant at 64 —
      so its 24 combinations collapse to **4** keys, each averaging over the 6
      (`distance_threshold`, `temperature`) cells. Must be fixed before 453185 is
      analysed, not before it is run.
- [ ] **No Mol2Mol walltime at the real 1000-call budget exists on this machine.**
      `phase2_lead_m2m.slurm`'s header has asked for it since it was written.
- [x] **`reinvent_lead_runner.prior_path` mis-resolves Mol2Mol prior names** (`.m2m_high`
      -> `m2m_high.prior`, which does not exist). **Fixed 2026-12-16**: it reads
      `prior_registry`. Pinned by `test_prior_keys_resolve_the_way_reinvent_resolves_them`.
- [x] **`reinvent4/tools/seeded_generator_feasibility.py` has no test** (job 449678).
      **Fixed 2026-12-16**: its vocabulary and tokenizer code moved into
      `reinvent4/m2m_seed.py`, which `test_m2m_seed.py` pins against the encoder's own
      verdict on all fifteen seeds (job 451729).
- [x] **Mol2Mol lead screen 451748.** **Landed 2026-12-16** after 2 h 22 m, not the predicted 13 days. Result in `25-`.
- [ ] The 48 grid arms' split between the fast and slow rate is still unknown. **Updated 2026-12-16** by job 451748: the extremes are **0.7390 and 2.3400 s/call at 6 workers** (the 0.36/1.09 figures above are job 426164's, at 9 workers). The grid will run 9 workers, so both are upper bounds, and the cost stays a ~3x bracket rather than a number.
- [ ] Whether to spend `premium_gpu24` on this grid has not been asked and is the user's call. **Less pressing since 2026-12-16**: the screen backfilled in 2 h 22 m on a fully allocated cluster, so the queue may not need buying past.
- [x] ~~**The grid cannot be submitted yet.**~~ **Resolved 2026-12-17** by job 452799. Across six measured arms, every `batch_size=32` arm completes 1-2 of its 6 validation tasks and both `batch_size=64` arms complete 5-6; `temperature`, `distance_threshold` and `bucket_size` each move the count by at most one run. The cause is the gradient-update count -- 6400 steps at batch 32 against 3200 at batch 64 over the same 204,800 sampled molecules -- not the sampling budget. **Job 453185 submitted** with the 24 `batch_size=64` combinations. See `25-`.
- [ ] **The 24 `batch_size=32` combinations are unrun and their fate is undecided.** Three defensible answers: drop them (what 453185 does, and report the infeasibility as a result), run them at ~2.1x the per-shard wall and mark their metrics non-comparable, or raise `SEEDED_MAX_STEPS_SLACK` -- which would change what the benchmark's budget means and break comparison with every hit and spec number already produced at slack 200. **This is a scope decision for the user**; 453185 is not blocked on it. **Updated 2026-12-17:** the grid weakens the case for running them as specified — `sigma=512` is what fixed budget spend, and it was never tested at `batch_size=32`. One probe at sigma 512 / batch 32 (~1 h) would settle whether that half is feasible after all. **Closed 2026-12-17 by the user: run the full grid.** Submitted as job 461750 (`--array=0-11,24-35`). Narrowing the grid was my error, not a finding; see the Outcome section. Running as of 2026-12-18.
- [x] ~~**453185 has not started.**~~ **Landed 2026-12-17** in ~6 h. Scored and analysed; see `26-`.
- [x] ~~**`sigma=512` has never been measured at any batch size.**~~ Measured by 453185, and it is the grid's biggest result: at `batch_size=64` it spends **216 of 216** budgets where `sigma=128` loses 26 of 190, and runs ~3x cheaper per oracle call (0.12-0.17 s vs 0.33-0.58 s). It does **not** move the lead score (p=0.85). See `26-`.
- [ ] **`select_lead_config.py` cannot select from 453185** — 3-axis key, no rule for budget-short arms. Prerequisite for the test split.
- [ ] **The `temperature` finding is not established.** p=0.0206 against a Bonferroni threshold of 0.0033 over 15 terms, effect 0.35 sd, and cells unbalanced in a way correlated with the factor (`temperature=0.8` contributed 19 of the 26 short runs). See `26-`.
- [ ] **48% of full-budget runs fell back to the seed's score.** Must travel with every number from this grid.
- [ ] **`analyze_lead_grid.py` and `anova_lead_grid.py` are new and untested.**
- [ ] **`lead_sweep_array.slurm` hardcodes `--mem=24G`**, sized for the 6 workers a 1-seed shard uses, while `MAX_WORKERS` scales to the VRAM cap of 9 -- which measured **MaxRSS 36.2 G** on job 426164_1. Two submissions have now needed a manual `--mem=48G`. Derive the request from `WANT_WORKERS`, with a test.
- [ ] `select_lead_config.py` has no rule for runs that could not spend their budget; if such arms stay in the grid it would compare incomparable metrics.
- [ ] If `bucket_size=25` is the lever, that axis stops being a tuning knob and becomes a feasibility switch for Mol2Mol — a result in its own right, and half the grid's arms.
- [ ] Raising `SEEDED_MAX_STEPS_SLACK` so the failing arms can reach budget has **not** been done and is not obviously right; the benchmark's budget is in oracle calls and the slack exists to stop runaway sampling. To be decided explicitly.

- [x] ~~**`461916` vs `461750_0`-`_8` has not been read.**~~ **Read 2026-12-19: the
      18-worker gain holds at `batch_size=32`**, 1.24x temperature-matched. The
      extrapolation `27-` flagged was sound. See `27-`.
- [x] ~~**`461750`'s `ArrayTaskThrottle` is at 11, not 14.**~~ **Moot 2026-12-19** —
      `461750` has 10 tasks left and all 10 are running, so the throttle no longer binds.
- [x] ~~**`461750_0` may time out.**~~ **It did not, 2026-12-19.** `_0` finished in
      6 h 28 m and `_7` in 6 h 55 m against a 10 h limit. Both exited 1 on the budget
      guard, not on walltime.
- [x] ~~**The grid is not yet complete.**~~ **Complete 2026-12-19.** All 48
      configurations scored together as job 462971: 864 runs, 48 arms, none
      unreadable. ANOVA as 462976. See `28-`.
- [ ] **`VRAM_WORKER_CAP` is hardcoded A100-40GB arithmetic** in
      `reinvent4/slurm/lead_sweep_array.slurm:186-190`. It belongs in the machine
      profile. The `MAX_WORKERS` env override is the stopgap; **no test pins it**.
- [ ] **`5ht1b`'s oracle noise is not a seed effect and is far larger than recorded.**
      21.7 % of its repeat dockings move by more than 2 kcal/mol (n=563, job 461819 vs
      461820), against 0.0 % for `parp1`. Decide whether it stays in the lead validation
      set unchanged, gets repeat docking, or is reported with its own error bar. This
      supersedes the older "`5ht1b` seed variance" item.
- [ ] **The grid's F tests assume equal residual variance across task blocks, and that
      is measurably false.** Either report per-block, or stop quoting p-values from
      `454599`-`454601`. `temperature` (p=0.0206) is the only claim affected.
- [ ] **The lead metric has no measured noise floor.** `27-` quantifies per-docking
      noise, not per-run lead score. Re-scoring the three replicate arms with
      `analyze_lead_grid.py` would give the honest error bar for every number in `26-`.
      **Not run.**
- [ ] **The tie-break across four free axes is undecided, and it now blocks the test
      split.** The grid settles `sigma=512` on feasibility and separates nothing else:
      `batch_size`, `distance_threshold`, `temperature` and `bucket_size` all move the
      lead score by less than a quarter of its within-arm sd. A rule has to be written
      down — cheapest (`batch_size=64` halves the shard wall), most H-passers
      (`sigma=512`/`batch=32`/`temp=1.0`/`dist=100`/`bucket=1000` at 9.1 per run), or the
      paper's default. **This is a decision for the user, not a measurement.** See `28-`.
- [ ] **Report `26-`'s `temperature` claim is superseded.** On the full grid
      `temperature` is p=0.0759 with marginals spanning 0.49 against a 2.1 sd. The
      `26-` number (F=3.92, p=0.0206) came from the `batch_size=64` half alone.
- [ ] **Decide whether the grid's F table is reported at all.** Four objections, three
      measured: exclusion-driven cell imbalance (129 of 162 exclusions in one cell), a
      negative SS term, unequal residual variance across blocks, 53 % fallback. See
      `28-`.
- [ ] **53 % fallback must travel with every lead figure from this grid** — 371 of 702
      full-budget runs report their seed's docking score. Not yet in any caption.
