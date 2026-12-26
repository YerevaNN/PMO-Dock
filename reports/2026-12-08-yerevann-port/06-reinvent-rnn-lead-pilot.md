# Pilot: the de-novo Reinvent RNN on lead tasks

**Status:** submitted, result pending — 2026-12-08
**Machine:** yerevann-cluster (see `reports/MACHINES.md`)
**Job:** 427588 (`rv4_lead_pilot_rnn`, partition `research`)

## The question, and why it is not a tuning question

Every other method on the leaderboard contributes **one algorithm** to all three task
families. Saturn's hit, lead and spec rows are the same Mamba model under the same
reward-based RL, differing only in hyperparameters
(`saturn/hit/configs/hit.json`, `saturn/lead/config/lead.json`, `saturn/spec/spec_best.json`
— all `model_architecture: mamba`, all `prior = agent = ${SATURN_PRIOR_PATH}`).

REINVENT4 as currently configured would not. Hit and spec use the **Reinvent RNN**
(`.reinvent` → `reinvent.prior`, de novo); lead uses the **Mol2Mol transformer**
(`.m2m_high` → `mol2mol_high_similarity.prior`, seeded). Three rows, two models.

The paper cannot settle this. REINVENT4 is not one of its four methods — v2 names
Saturn, GenMol, Genetic-guided GFlowNet and Chemlactica — so there is no published
REINVENT4 search space and no precedent for which generator the lead row should use
(`reports/2026-12-04-arubani-port/07-validation-to-leaderboard.md:645`). What the paper
*does* bind is the selection protocol (§3.2), and that is generator-agnostic.

So the decision is ours, and the only thing that can inform it is evidence: **can the
de-novo RNN clear the lead constraint at all?**

## What makes this a fair question at all

The lead reward is already generator-agnostic. `comp_pmodock.py` builds the similarity
window from `sim_thr` and `lead_smiles` alone
(`comp_pmodock.py:233-236`); nothing in it knows or cares which model produced the
SMILES. A Reinvent-RNN lead run is scored by **exactly** the reward a Mol2Mol lead run
is scored by — same 0-1 task-dependent score, same thresholds, same fallback. That is the
property that makes the comparison meaningful rather than two different experiments.

What differs is *where the constraint is carried*:

| | Mol2Mol | Reinvent RNN |
|---|---|---|
| Model | transformer, seeded | RNN, de novo |
| Lead enters via | `parameters.smiles_file` — resampled every RL step | `inception.smiles_file` — experience-replay memory only |
| Similarity constraint carried by | the model **and** the reward | the reward **alone** |
| Prior | `mol2mol_high_similarity.prior` | `reinvent.prior` — the same prior as hit and spec |

This is the hard version of the lead task, and that is the point: if the RNN clears it,
one REINVENT4 entry can be one algorithm across all three families.

## Implementation

- `reinvent4/configs/lead_reinvent.json` — new. The `hit.json` parameters block (prior
  `.reinvent`, `batch_size` 32, `randomize_smiles` true, `inception` present) with the
  lead scoring stage (`sim_thr` 0.6, budget 1000) and `bucket_size` 1000, which equals
  the lead budget so the diversity filter is inert by construction.
- `reinvent4/reinvent_lead_runner.py` — `--generator reinvent` added alongside
  `mol2mol` and `libinvent`. Two things the runner must get right, both pinned by tests:
  - the lead goes to **`inception.smiles_file`**, never `parameters.smiles_file`. The
    Reinvent parameters section does not declare that key and REINVENT4's config is
    `extra="forbid"`, so the wrong one aborts the run before a molecule is sampled — the
    same class of failure as the `lead_smiles` double-wrap in `e655f4d`.
  - `max_steps` takes `MAX_STEPS_SLACK` (20), not `SEEDED_MAX_STEPS_SLACK` (200). The
    seeded generators need 200 because they revisit their own analogues; a de-novo RNN
    does not, and carrying the seeded slack over would mask a collapsed agent for 200x
    longer than the hit sweep allows.
- `reinvent4/slurm/_lead_split_guard.sh` — new, extracted from
  `lead_sweep_array.slurm` rather than copied. The lead split is **by (target, start
  molecule) pair**, so a guard that checked only the target would wave through
  `parp1` mol 2, which is held out. There must be exactly one copy of that logic, and
  the pilot is the second launcher to need it.
- `reinvent4/slurm/lead_pilot_reinvent.slurm` — new.
- Tests: `reinvent4/tests/test_lead_reinvent_generator.py` (4 tests, drives the real
  runner `main()` end to end and asserts the written `config.json`, including a mol2mol
  contrast case so the new assertions cannot pass vacuously);
  `lead_reinvent.json` added to `test_configs_validate.py`'s schema sweep;
  `test_budget_is_spent.py::test_lead_runner_asks_for_the_seeded_slack` rewritten — it
  grepped for the literal `steps_slack=SEEDED_MAX_STEPS_SLACK`, which the conditional
  made false while the behaviour it meant to protect was intact.

**Verified on job 427582:** 223 passed, 2 failed. Both failures are
`benchmark/tests/test_paper_conformance.py` on the four stale **untracked** `saturn/`
launchers, which predate this change and are the open question recorded in
`02-suite-depends-on-untracked-files.md`. Every `reinvent4/` test passes.

Preflight clean before submission: 0 failures, 5 warnings (all expected — Open Babel
version note, no CUDA on the submit host).

## Shape and cost

One configuration, one seed, the six lead validation tasks
({parp1, fa7, 5ht1b} × start molecules {0, 1}), δ = 0.6, budget 1000.
**6 runs = 6000 oracle calls.** Resources: `research`, 32 CPUs, 24 G, 1 GPU, 3 h.

Walltime sized from two measurements, both quoted as bounds rather than as a prediction:
the hit RNN at 0.1826 s/call (array 500367, same 32-CPU/9-worker shape) gives 18 min;
the pessimistic lead figure, 0.3347 s/call aggregate at 6 workers (job 500401, Mol2Mol),
gives 34 min. 3 h is ~5x the pessimistic estimate.

Memory: 6 concurrent × 1.78 GiB measured (job 500416) × 1.3 = 14 GiB against 24 G.
VRAM: the hit RNN peaked at 1361 MiB (job 500292), so 6 × 1361 × 1.15 = 9.4 GB of 40.

This is deliberately the **same six tasks at the same budget** as the Mol2Mol baseline
(jobs 500401 / 500416, and the exp-0 control arm of 426165 / 426560), so the two are
directly comparable.

## One accounting note

`run_staged_learning.py:361` calls `inception.update_scoring_function(...)`, which scores
the inception SMILES — the lead molecule itself — through PMODock. That is one distinct
molecule sent to the docking service, so it costs **1 of the 1000 oracle calls**, and the
lead's own docking score appears in `history.csv`. This does not inflate the lead metric:
the metric already falls back to the seed molecule's score when no generated molecule
beats it (`tools/analyze_lead_screen.py`), so the seed's score was the floor either way.
Stated here because it is the kind of thing that is invisible until someone wonders why a
Reinvent-RNN run has 1000 calls and a scored molecule identical to the lead.

## How to read the result

**As a floor, not a verdict.** Mol2Mol is handed the lead as model input; the RNN must
rediscover the neighbourhood from reward alone, untuned, at a budget of 1000. A near-zero
result is the expected outcome and would mean a 12-point Reinvent-RNN lead grid is not
worth running — *not* that the task is impossible for the RNN.

The pilot produces **no leaderboard number**. It feeds exactly one decision: whether to
spend a grid on this.

Score it with `reinvent4/slurm/analyze_lead_screen.slurm` once it lands, and note that
that script is itself new and untested (open item in `00-overview.md`).

## Result: the prior's vocabulary cannot express half the leads

**3 of the 6 runs died in the first minute.** Not on our config — REINVENT4 refused them
itself, at `runmodes/RL/memories/inception.py:129`, which validates every inception seed
against the prior's vocabulary and raises rather than skipping:

```
RuntimeError: Found smilies incompatible with the prior: <the lead molecule>
```

The `reinvent.prior` vocabulary is **34 tokens**, and contains no stereocentre tokens and
no charged-atom tokens at all (verified, job 427600):

| Task | Missing from the vocabulary | Run |
|---|---|---|
| parp1 mol 0 | none | ran |
| parp1 mol 1 | none | ran |
| fa7 mol 0 | none | ran |
| fa7 mol 1 | `[C@H]` | **refused** |
| 5ht1b mol 0 | `[C@]`, `[N@H+]` | **refused** |
| 5ht1b mol 1 | `[NH2+]` | **refused** |

### What it would cost to flatten the seed

The obvious repair is to hand inception a flattened copy of the lead while the reward
keeps scoring against the real one. Job 427603 measures what that costs, using the exact
fingerprint `comp_pmodock.py` uses (`GetMorganFingerprintAsBitVect(mol, 2, 2048)`):

| Task | Tanimoto after stereo stripping | after also neutralising |
|---|---|---|
| parp1 mol 0 / mol 1, fa7 mol 0 | 1.0000 | 1.0000 |
| fa7 mol 1 | **1.0000** | 1.0000 |
| 5ht1b mol 0 | 1.0000 | **0.8472** |
| 5ht1b mol 1 | 1.0000 | **0.6571** |

**Stereochemistry is free.** The benchmark's fingerprint is built with RDKit's default
`useChirality=False`, so stripping stereo changes no bit of the similarity the task
scores. fa7 mol 1 is therefore fully repairable at zero cost to the measurement.

**Charge is not.** A formal charge changes the Morgan atom invariants, so neutralising
moves 5ht1b mol 0 to 0.847 and 5ht1b mol 1 to **0.657** against its own lead.

### The part that is not a bug

The vocabulary does not merely block the *seed*. The Reinvent RNN **cannot emit a charged
atom at all**, so no molecule it generates can set the fingerprint bits that the charged
nitrogen of 5ht1b mol 1 contributes. The flattened parent — same heavy-atom skeleton,
charge removed — is the closest neutral molecule to that lead, and it scores 0.657. That
figure is therefore a close estimate of the **ceiling** on similarity for anything this
generator can produce on that task, against a task threshold of 0.6.

*(Estimate, not a proven maximum: the flattened parent is the obvious nearest neutral
molecule but was not shown to be the maximiser over all neutral molecules.)*

For 5ht1b mol 1 the feasible region is close to empty by construction — the RNN must land
within 0.057 Tanimoto of its own ceiling *and* satisfy QED, SA and the docking floor. On
5ht1b mol 0 the ceiling is 0.847, which leaves real room. On the three leads with no
missing tokens there is no ceiling at all.

This is a property of the generator and the task, not of our wiring, and it is the first
substantive evidence on the question the pilot was built to answer.

### The three runs that did start: zero passers

parp1 mol 0, parp1 mol 1 and fa7 mol 0 ran normally, each spending its **full 1000
oracle calls** (job 427588, 428 s wall, 0.143 s/call over the three runs that actually
ran — roughly twice Mol2Mol's rate, as a de-novo generator should be).

Scored with `tools/analyze_lead_screen.py` (job 427610):

```
shard  warm-up  gate  bucket | full short fallback |  lead score     sd |  H-passers/run
    ?    False  None    1000 |    3     0        3 |       7.167  0.709 |            0.0
```

**Zero molecules satisfied the lead constraint set, in any run.** All three runs fall
back to the seed's own docking score, so the 7.167 measures the seed molecules and
nothing about the generator.

The reason is not the docking floor or QED or SA. It is the similarity constraint, and
it is not close:

| Task | Generated | Best similarity | Mean | ≥0.3 | ≥0.4 | ≥0.5 | ≥0.6 |
|---|---|---|---|---|---|---|---|
| parp1 mol 0 | 999 | 0.220 | 0.115 | 0 | 0 | 0 | 0 |
| parp1 mol 1 | 999 | 0.241 | 0.108 | 0 | 0 | 0 | 0 |
| fa7 mol 0 | 999 | 0.300 | 0.122 | 1 | 0 | 0 | 0 |

Across **2997 generated molecules the best Tanimoto to the lead was 0.300**, against a
threshold of 0.6. Exactly one molecule reached 0.3. The mean sat at 0.11 and did not
move: the last rows of each history are at the same similarity as the first.

(The one row at similarity 1.000 in each run is the lead molecule itself, scored when
`inception.update_scoring_function` loads the replay memory — the 1-of-1000 accounting
cost predicted above, now confirmed.)

### Why this is structural rather than a tuning deficit

The reward is **not** flat: `geam` is shaped and every one of the 1000 molecules scored
non-zero (mean 0.023, max 0.241 — the seed). There is a gradient. The agent simply has
nowhere near enough steps to follow it.

At budget 1000 and `batch_size` 32 the whole run gets **~31 gradient steps**. That is the
binding constraint, and it is set by the benchmark, not by us: halving the batch to 16
buys 62 steps, which is still nothing for a de-novo RNN asked to find a *specific*
molecular neighbourhood it has never been shown. `sigma` scales the size of each update
but not how many there are.

Mol2Mol does not have this problem because it does not have to move: it is handed the
lead and samples analogues of it from step one. That is the whole difference, and no
hyperparameter in the Reinvent grid addresses it.

## Conclusion and recommendation

**Do not run a Reinvent-RNN lead grid.** The pilot's purpose was to decide exactly this,
and the evidence is one-sided:

1. The prior's vocabulary cannot express 3 of the 6 validation leads at all.
2. On the 3 it can express, 2997 generated molecules produced a best similarity of 0.300
   against a 0.6 threshold — zero passers, 100% fallback.
3. The gap is bounded by gradient steps, which the benchmark's budget fixes at ~31.

So **one REINVENT4 entry cannot be one algorithm across all three task families** — not
because the idea is unprincipled (it is the right instinct, and matches how Saturn's rows
are built), but because this particular generator cannot do this particular task at this
particular budget. The recommendation is therefore the second option: keep Mol2Mol for
lead and **label the leaderboard rows by variant** — `REINVENT4-Reinvent` for hit and
spec, `REINVENT4-Mol2Mol` for lead — so the entry states plainly that it is two models
rather than implying one.

### What this result is NOT

- It is **1 seed, 1 configuration, 3 tasks, untuned.** It does not prove the RNN cannot
  ever clear the constraint; it shows that it does not come close under the benchmark's
  budget, which is the question that mattered.
- It says nothing about the RNN on hit or spec, where it is the measured method and the
  task has no similarity constraint.
- The three refused tasks were never scored, so the per-task picture is incomplete by
  half. That does not change the conclusion — a variant that cannot represent half its
  own validation set is already disqualified.

## Open decisions this raises

1. **Flatten the inception seed, or not?** Stereo stripping is free and should probably
   just happen. Neutralising is a judgement call: at 0.657 the seed handed to 5ht1b mol 1
   is barely the same molecule by the benchmark's own measure.
2. **Check the held-out leads for the same problem** before any grid is designed. If
   braf and jak2 carry charged leads too, a Reinvent-RNN lead row may be infeasible on
   the test set regardless of how it scores on validation. A vocabulary check tunes
   nothing and reads no result, but it does touch held-out task data, so it is recorded
   here as a decision rather than taken.
3. `inception.py:129` raises rather than skipping an incompatible seed. Running those
   tasks without inception is possible, but it makes the arm non-uniform: three tasks
   seeded, three not.
