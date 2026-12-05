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

## STOP — the oracle is not running the paper's docking protocol

**Found 2026-12-05 while checking the lead metric against the paper
([arXiv:2610.19011](https://arxiv.org/abs/2610.19011), PMO-Dock's own paper).**

| task | paper | this oracle | match? |
|---|---|---|---|
| hit | QuickVina **exhaustiveness 11** | **1** (`docking.py:30`, `DEFAULT_HIT_EXHAUSTIVENESS`) | **NO** |
| lead | QuickVina **exhaustiveness 11** | **1** (same constant — the 5 hit targets) | **NO** |
| spec | 3 independent runs at **exhaustiveness 8** | 3 repeats at 8 (`DEFAULT_SPEC_EXHAUSTIVENESS`, `DEFAULT_ANTITARGET_DOCK_REPEATS`) | yes |

Exhaustiveness is the number of independent Monte-Carlo search runs QuickVina does per
ligand. At 1 there is a single run, so the reported affinity is the best of one attempt
rather than the best of eleven. **Lower exhaustiveness systematically under-scores
molecules**, and the paper measures this itself: its Appendix H.1 tables hit rate at
exhaustiveness 11 against 8 and reports lower values at the lower setting. We are at 1.

Nothing in this repo or in any report justifies the choice against the paper. It is
recorded everywhere as a fact of the oracle — `01-phase0-smoke-passed.md`,
`02-sizing-pilots.md`, `04-resource-utilisation.md` all state "exhaustiveness 1" without
once comparing it to the protocol the numbers are meant to join.

**What this costs, concretely:**

1. **The hit sweep's 6.40 % is not a leaderboard-comparable number.** It is a hit rate at
   exhaustiveness 1. The paper's leaderboard is at 11.
2. **It is why the lead task is only just satisfiable.** Job `500362` clears the parp1
   docking floor with **3 molecules out of 1000**, topping out at 10.100 against a floor
   of 10.00. A protocol that under-scores every molecule is exactly what would squeeze a
   task down to a 3-in-1000 margin, and it means the lead sweep will separate its arms on
   a handful of molecules rather than on a comfortable distribution.
3. **It invalidates the cost model in the table above.** Every per-call cost here was
   measured at exhaustiveness 1. Raising hit and lead to 11 multiplies their docking work
   by roughly 11×, so hit's test run is not 2.6 machine-hours and lead's is not 2.1.
   Spec is unaffected — it already matches.

**Nothing further should be submitted for hit or lead until this is settled.** Spec's
protocol is correct and its runs are unaffected.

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

## Also found, not yet acted on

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

- [ ] **The exhaustiveness discrepancy above — this blocks everything for hit and lead.**
      Either the oracle moves to the paper's 11, or the departure is deliberate and must
      be stated wherever these numbers appear. It cannot stay unnoticed.
- [ ] Job `500362`'s verdict, and the lead sweep design that follows from it.
- [ ] Phase 2 job shapes — delegated to the experiment-designer against the measured
      ceiling; `02-sizing-pilots.md` recommends splitting spec into one job per
      antitarget pair rather than one 3.5-day reservation.
- [ ] REINVENT4's lead row in `BEST_HPARAMS.md` is `pending` and must not be filled from
      anything but a sweep result.
- [ ] `BEST_HPARAMS.md`'s "Grid → exp index" section is an empty heading. Any `exp-N` in
      the REINVENT4 rows is undecodable without it; the hit grid's order is recorded in
      `/nfs/dgx/raid/chem/gor/results/reinvent4/hit/2026-12-04-hparam/README.md` instead.
