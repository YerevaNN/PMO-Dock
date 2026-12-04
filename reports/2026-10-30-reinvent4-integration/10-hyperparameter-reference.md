# Every REINVENT4 RL hyperparameter: role, value, and applicability here

**Machine:** `arubani` (see `../MACHINES.md`).

Read off the v4.5.11 checkout (`reinvent/runmodes/RL/validation.py` and the modules it
drives), 2026-12-04. **Analysis from code, no run behind it** unless a job id is named.
§4a is the exception: it reports measurements from the paper's own supplement, which are
the *authors'*, on their objective, not ours.

Papers, supplied by the user and read 2026-12-04, under `reinvent4/paper/`
(**gitignored** — they are copyrighted PDFs and the repo holds no large files):
Loeffler, He, Tibo, Janet, Voronov, Mervin, Engkvist, *REINVENT 4: Modern Generative AI
for Molecular Design*, J. Cheminform. **16**:20 (2024), `s13321-024-00812-5`, and its
supplement.
The schema is `RLConfig`; `ReinventConfig` sets `extra="forbid"`, so anything not listed
here aborts the run before the first step.

The point of this file: `04-experiment-plan.md` says *what* to sweep,
`09-generator-modes-and-tuning.md` says *which mode* per task. Neither says what each
knob actually does to the algorithm, which is what decides whether sweeping it can
possibly tell us anything.

## 0. The one equation everything attaches to

From Olivecrona 2017, unchanged through v2/v3/v4 (`reward.py:40`):

```python
augmented_lls = prior_lls + sigma * scores
loss          = (augmented_lls - agent_lls) ** 2
```

The agent is trained to match a *target* likelihood that is the prior's likelihood
shifted by σ × score. Every hyperparameter below either changes `scores`, changes `σ`,
changes which molecules enter that equation, or changes how many times it is applied.

---

## 1. `parameters`

### `batch_size` — default 100, ours 64, swept {32, 64}

**Role.** Molecules sampled per RL step, so it sets how many gradient steps the run gets:
`steps ≈ budget / batch_size`.

**Here.** This is the sharpest knob in the whole config, because PMO-Dock fixes the
oracle budget rather than the step count. At budget 3000: 47 steps at batch 64, 94 at 32.
At the lead budget of 1000: **16 steps at 64**, 31 at 32. Sixteen policy updates is
close to no RL at all, and it is the most likely single reason REINVENT4 would look weak
against Saturn — which spends the same budget on 10× more updates via augmentation.

**Verdict: sweep. Consider adding 16** (188 steps on hit), because the interesting
hypothesis is that REINVENT4's gap to Saturn is step-count starvation, not algorithm.

### `randomize_smiles` — default True, live for RNNs only

**Role.** Presents each training SMILES in a random atom ordering. The prior was trained
that way (Arús-Pous 2019), so it is a regularizer matched to the model.

**Here.** Live for `.reinvent` and `.libinvent`; **force-overridden to `False` for
Mol2Mol** at `setup_sampler.py:37` with a warning, because transformers were trained on
canonical SMILES. Already set to `false` in `lead_m2m.json` to stop the config lying.

**Verdict: freeze at the per-model correct value.** Not a tuning axis — it is a property
of how the prior was trained.

### `temperature` — default 1.0, ours {0.8, 1.0, 1.2} on lead only

**Role.** Softmax temperature at sampling. <1 sharpens toward the mode, >1 flattens.
Applied at `setup_sampler.py:62`, `agent.model.set_temperature(temperature)`.

**Here.** Gated on `model_type in TRANSFORMERS`, so **inert for `Reinvent` and
`Libinvent`** — both RNNs. It is live only for Mol2Mol, where it is the direct
diversity-vs-stay-near-seed lever, which is the lead task's central tension.

**Verdict: sweep on lead. Never put it in the hit or spec grid** — it would buy a 3×
larger grid of identical runs.

### `sample_strategy` — default `multinomial`, Mol2Mol only

**Role.** `multinomial` samples; `beamsearch` sets beam width = `batch_size`
(`setup_sampler.py:63`) and returns the top-k deterministically.

**Here.** **Never a grid axis, in any grid.** Beam search is deterministic, so all three
seeds would produce identical molecules and REINVENT4's seed-to-seed spread — the thing
every other method in the benchmark reports — would be exactly zero. It would look
*stable*, not broken, which is the dangerous failure mode.
`reinvent4/tests/test_hparam_grids.py` enforces its absence.

**Verdict: frozen at `multinomial`, by test.**

### `distance_threshold` — default 99999, Mol2Mol only, swept {100, 99999}

**Role.** `distance_penalty.py:11`: molecules whose prior NLL exceeds the threshold have
their score scaled by `threshold / NLL`. A soft leash to the prior's manifold, in
likelihood space rather than fingerprint space. 99999 effectively disables it.

**Here.** The model-side analogue of the lead similarity floor: the reward already
multiplies by Tanimoto, this constrains by prior likelihood instead. Genuinely the right
axis for lead.

**Verdict: sweep on lead. Inert elsewhere.**

### `unique_sequences` — default False, ours True

**Role.** Deduplicates sampled sequences within a batch before scoring.

**Here.** **Deprecated upstream** — `setup_sampler.py:46` raises a `FutureWarning` saying
it will be removed. Our budget accounting already dedupes on canonical SMILES in
`comp_pmodock.py`, so it is largely redundant for us.

**Verdict: freeze. Do not build a result on a deprecated flag.** Worth a line in the
paper's reproducibility section that we ran with it on.

### `prior_file` / `agent_file`, `smiles_file`, `use_checkpoint`, `purge_memories`, `summary_csv_prefix`

Not hyperparameters. `prior_file`/`agent_file` select the generator (that is a *task*
decision, argued in `09-...`); `smiles_file` is the seed for the seeded generators;
the rest is plumbing.

---

## 2. `learning_strategy`

### `type` — default `dap`, **seven** implementations exist

`reward.py:__all__` lists `dap`, `mascof`, `mauli`, `sdap`, plus `dap_reinforce`,
`mascof_reinforce`, `mauli_reinforce`. Upstream's own docstring
(`run_staged_learning.py:67`) rules most of them out:

> *"DAP has been found to be the best choice… SDAP seems to have a smaller learning rate
> while the other two (MAULI, MASCOF) do not seem to be useful at all."*

`mascof` and `mauli` additionally emit deprecation warnings at call time.

**Verdict: freeze at `dap`.** Not because the alternatives are untested but because
changing it destroys the reason REINVENT4 is in this benchmark: the Augmented Memory
ablation (`04-experiment-plan.md` Phase 3a) only measures what replay buys *if both sides
optimize the same DAP objective*. A σ-matched, DF-matched, backbone-matched comparison
with a different loss measures nothing.

### `sigma` — default 128, ours {128, 256, 512}

**Role.** The score multiplier in `prior_lls + sigma * scores`. It sets how far the agent
is pulled from the prior per unit of score — effectively the exploitation/prior-fidelity
trade. Large σ: chase the score, drift off the prior's manifold toward degenerate SMILES.
Small σ: stay druglike, optimize slowly.

**Here.** `BEST_HPARAMS.md` records Saturn's frozen choices as σ=256 on hit and σ=512 on
lead and spec — all above REINVENT4's 128 default. Our grid now brackets both; the
earlier `[64, 128, 256]` was justified by a "saturn's best is 64" comment that was simply
wrong, and excluded 512 entirely.

**Verdict: sweep.** With a caveat worth stating in the paper: σ is **not** comparable
across methods with different reward scales, and only comparable across ours because the
GEAM reward is identical by construction.

### `rate` — default 1e-4

**Role.** Adam learning rate on the agent network.

**Verdict: freeze.** It co-varies with σ — both control how fast the agent moves per
step — so sweeping both spends grid on a ridge rather than a surface. If one is to be
swept, σ is the one the literature reports.

---

## 3. `diversity_filter` — the interesting one

Five implementations: `IdenticalMurckoScaffold`, `IdenticalTopologicalScaffold`,
`ScaffoldSimilarity`, `PenalizeSameSmiles`, plus `BucketCounter`. Paper:
Blaschke, Engkvist, Bajorath, Chen, *Memory-assisted reinforcement learning for diverse
molecular de novo design*, J. Cheminform. 12:68 (2020).

### `type`, `bucket_size` (25), `minscore` (0.4), `minsimilarity` (0.4), `penalty_multiplier` (0.5)

**Role** (`diversity_filter.py:score_scaffolds`): once a molecule scores **≥ `minscore`**
it is added to its scaffold's bucket; once that bucket holds `bucket_size` molecules,
every further molecule on that scaffold gets a training reward of **0**.
`minsimilarity` applies only to `ScaffoldSimilarity`, `penalty_multiplier` only to
`PenalizeSameSmiles`.

**`minscore` is the gate nobody has examined.** It is not a diversity knob — it is the
*switch* that decides when diversity pressure turns on at all. Below it the filter is
completely inert.

That is not speculation here: on the lead pilot (job `500292`, `02-sizing-pilots.md`)
**not one of 300 molecules reached 0.4** (max reward 0.2461), so the filter never fired
despite 85.7 % of molecules sharing a single Murcko scaffold. The hazard was latent, and
would have bitten the moment the agent started clearing 0.4.

**Verdict: sweep `type`, and add `minscore`.** `minscore` is one cheap axis and is the
difference between "the DF is shaping this run" and "the DF is decorative".

### The missing arm: no diversity filter at all

`diversity_filter` is `Optional` in the schema and `setup_diversity_filter` returns
`None` for a missing config, so **"no DF" is legal and expressible**. Our grid sweeps
`IdenticalMurckoScaffold` vs `ScaffoldSimilarity` — two filters — and therefore **cannot
measure whether having a filter helps at all.** It can only rank two ways of having one.

The cheap way to express the off arm without touching the runner, already used for lead:
set `bucket_size` to the full budget, so the bucket can never fill. On hit/spec that is
`bucket_size: [25, 3000]`.

---

## 4. `inception` — and why it fights the diversity filter

### `memory_size` (50, ours 100), `sample_size` (10), `deduplicate` (True), `smiles_file`

**Role.** A replay buffer of the top-scoring molecules seen so far, sorted by score and
truncated to `memory_size` (`inception.py:_to_internal_order`). Each step,
`sample_size` molecules are drawn at random from it, re-scored through the *same DAP
loss*, and their loss is **concatenated** onto the batch loss
(`inception.py:total_loss = torch.cat((loss, inception_loss), 0)`).

So inception is pure exploitation: it keeps re-asserting the gradient toward the best
molecules found so far. Free in oracle terms — replayed molecules are not re-docked —
which is exactly why it helps sample efficiency.

**Availability.** Guarded on `model_type == "Reinvent"` (`run_staged_learning.py:290`).
**hit and spec get inception; lead cannot have it**, whichever generator it uses. That is
a real asymmetry against Saturn (whose replay works for every mode) and belongs in the
paper's limitations, not in a sweep. It is disableable: omit the block and upstream logs
`"Inception disabled but may speed up convergence"` and continues.

### The interaction, traced in code

`learning.py:121-134`, in order:

```python
results = self.score()                                    # 121  raw scores
if self._state.diversity_filter:
    scaffolds = self._state.diversity_filter.update_score(
        results.total_scores, results.smilies, df_mask)    # 128  MUTATES IN PLACE -> zeroes
agent_lls, prior_lls, augmented_nll, loss = self.update(results)  # 134 -> RLReward(..., inception)
```

`update_score` rewrites `results.total_scores` in place, and the *same* array is then
handed to `RLReward`, which passes it to `inception_filter` (`reward.py:215`) and to
`inception.add`. **Inception therefore memorizes post-DF scores.** Two consequences
follow, and they are mechanical, not stylistic:

1. **Stale rewards are replayed.** A molecule stored in inception keeps the score it had
   *when stored*. If its scaffold's bucket has since filled, the live batch now gets 0
   for that scaffold while the replay buffer keeps asserting it is worth σ·S every step.
   The agent receives directly contradictory gradients about the same scaffold.
2. **The two mechanisms have opposite objectives, and inception wins the tie-break by
   being free.** Inception concentrates on the top-N, which in practice means the
   best-performing scaffold. The DF exists to penalize exactly that concentration. Worse,
   once DF zeroing is widespread, *fewer* molecules clear `minscore` to enter memory, so
   the buffer stops refreshing and keeps replaying older scaffolds — the DF's diversity
   pressure is partly undone by a buffer that is itself going stale.

This is a code-level account of why **"inception helps; inception + DF barely helps or
harms"** is exactly the shape of result one would expect. The SI has since been read and
confirms it; see §4a.

### §4a — What the SI actually measures (read 2026-12-04)

Source: `reinvent4/paper/`, both PDFs supplied by the user — Loeffler *et al.*,
*J. Cheminform.* **16**:20 (2024), and its supplement, §1 "Effect of Inception and
Scaffold Diversity Filter", Fig. S1. The user's reading was right, and the SI is more
specific than the summary suggested.

**The design.** A 2×2 ablation — inception on/off × DF on/off — **5 independent runs per
arm**, 300 RL steps, batch size 100 (so ~30,000 molecules per run, 10× our hit budget).
DAP, σ = 128, rate 1e-4, DF `IdenticalMurckoScaffold` with **`bucket_size` 10** and
`minscore` 0.4, inception `memory_size` 50 / `sample_size` 10. The objective is
QED + custom alerts + stereocentre count + a QSAR-like ΔG surrogate fitted to ~10,000
MM-PBSA calculations against the SARS-CoV-2 main protease. **Not docking** — a cheap
regression model, which is why they could afford 30,000 molecules × 4 arms × 5 seeds.

**Fig. S1a, mean predicted ΔG at step 300** (read off the plotted curves, so ±0.3
kcal/mol; the paper quotes no table):

| Arm | ΔG at step 300 | vs. the no/no baseline |
|---|---|---|
| inception, **no** DF | ≈ **−29.5** | **−3.7** (much better) |
| inception, DF | ≈ −27.8 | −2.0 |
| no inception, DF | ≈ −25.2 | +0.6 (slightly worse) |
| no inception, no DF | ≈ −25.8 | — |

Three things follow, and only the first was in the user's summary:

1. **Inception is worth a lot: ≈ 3.7 kcal/mol of the surrogate.** The two inception arms
   separate from the two non-inception arms from about step 75 onward and never rejoin.
2. **The DF costs about 45 % of that gain — but only when inception is on.** With
   inception, adding the DF gives up 1.7 of the 3.7. Without inception, the DF changes
   almost nothing (−25.2 vs −25.8, inside the shaded standard deviation). **This is an
   interaction, not two independent effects**, which is exactly what §4's ordering
   argument predicts: the DF's zeroing only has something to corrupt once a replay buffer
   is there to carry stale scores forward.
3. **Fig. S1b: the DF also costs validity.** The two DF-on arms show repeated downward
   spikes in valid-SMILES fraction (to ≈ 0.965) that the DF-off arms do not. Small in
   absolute terms — everything stays above 96 % — but it is a cost with no matching
   benefit in the plot.

**The gap in the SI, which matters for us.** Fig. S1c and S1d compare *inception on vs.
off, both with DF on*. **Neither panel compares DF on against DF off.** So the SI measures
the DF's cost in two panels and never once plots the diversity it is supposed to buy. What
S1c does show is that **inception increases scaffold diversity** (≈ 17,500 vs 17,000
unique scaffolds at step 300) rather than collapsing it — the opposite of the usual
argument for pairing a DF with it. S1d shows inception also produces more scaffolds seen
more than 10 times (76 vs 52 — 10 being the bucket size), i.e. **with inception on, more
buckets overflow**, so the DF fires harder on exactly the runs that are working.

**Two caveats before this is carried over.** Their `bucket_size` is 10 and ours was 25;
their horizon is 30,000 molecules against our 3,000, and a filter that fills late may
never bind within our budget at all — job `500292` measured ours never firing once in 300
calls. And their objective is a cheap surrogate, so their 300 steps cost what a handful of
our docking calls do. The direction of the effect transfers; the magnitude does not.

**Corroboration from the main paper, §"Inception" (p. 7)**, in the authors' own words:

> "…depending on the size of the inception memory and the number of sampled SMILES
> strings from the memory, the total loss and thus eventually the generation of new
> molecules **starts to be dominated by the highest scoring compounds in the memory**. The
> replay memory will either not at all or only marginally be updated in longer RL runs."

That is consequence 2 of §4 stated by the authors, independently of the DF. The DF makes
it worse by raising the bar for entry into a buffer that is already going stale.

**One correction to §4 from the main paper, §"Diversity filter" (p. 6):**

> "In the current implementation **all scaffold filters also contain a global SMILES
> string memory of size 1**. This means that every further occurrence of the same
> canonical SMILES string is scored with zero."

Verified in `diversity_filter.py:88` (`if smiles in self.smiles_memory: scores[i] = 0.0`).
So "turning the DF off" is **two** changes, not one: no scaffold bucketing *and* no
duplicate penalty. Setting `bucket_size` to the budget separates them — the bucket can
never fill, the duplicate memory keeps working. That is the arm we want, and it is why
the change below is a `bucket_size` value and not a removed config block.

**A finding for lead, not hit/spec.** The same section says of `PenalizeSameSmiles`:
*"This penalty is recommended for the Mol2Mol generator."* Both lead configs use
`IdenticalMurckoScaffold` instead. With `bucket_size` already raised to 1000 ours is
*behaviourally* close (duplicate memory only, no bucketing), but upstream's recommended
filter penalises by a multiplier rather than zeroing, and it is the documented choice for
the generator we use. **Not changed here** — it is a lead question, the lead grid already
carries its own `bucket_size` axis, and nothing should change in two places at once.
Logged in Open below.

### What this means for our configs, concretely

`hit.json` and `spec.json` currently ship **both** mechanisms on:

```json
"diversity_filter": {"type": "IdenticalMurckoScaffold", "bucket_size": 25, "minscore": 0.4},
"inception":        {"memory_size": 100, "sample_size": 10}
```

That was precisely the combination the SI measures as unhelpful-to-harmful, and the grid
varied only *which* filter, never *whether*. We would have tuned within the bad quadrant
and reported the winner as "REINVENT4 tuned".

**Changed 2026-12-04, after reading the SI** (tests: job `500293`, 57 passed):

- `hit.json` and `spec.json`: `diversity_filter.bucket_size` **25 → 3000**, the oracle
  budget. The bucket can never fill; the filter's global SMILES memory still zeroes
  repeats.
- `hit/hparams.yaml` and `spec/hparams.yaml`: the `type` axis is **replaced** by
  `bucket_size: [25, 3000]`. Not added — replaced. The two axes cannot both be swept:
  at `bucket_size` 3000 nothing is ever bucketed, so `IdenticalMurckoScaffold` and
  `ScaffoldSimilarity` are the same run under two names, and half the grid would be
  duplicates. `test_filter_type_is_not_an_axis_beside_a_non_filling_bucket` pins that.
- **The grids stay at 12 combinations.** The cost is unchanged; what they measure is not.

The DF type question is not abandoned, it is deferred: it only becomes meaningful among
runs where the bucket actually fills, i.e. inside the `bucket_size: 25` arm, and that arm
is in the grid.

---

## 5. `stage[]`

| Field | Default | Role | Verdict |
|---|---|---|---|
| `max_steps` | required | Hard step cap | **Safety net only.** `runner_common.set_budget` sets it to `ceil(budget/batch)×20`; the component's `BudgetExhausted` is what really ends a run. |
| `max_score` | 1.0 | Stop when mean score reaches it | Freeze at 1.0 — early stopping would break budget-matched comparison. |
| `min_steps` | 50 | Floor before termination is allowed | **Unreachable on lead** (16–31 steps at budget 1000). Harmless: `BudgetExhausted` bypasses it. |
| `termination` | `simple` | `SimpleTerminator` vs `PlateauTerminator` | Freeze. Budget, not convergence, must end the run. |
| `scoring` | — | The objective | Ours, frozen at GEAM for cross-method parity. |
| `diversity_filter` | None | Per-stage override | Only relevant to a curriculum run. |

**Multi-stage is a capability, not a hyperparameter.** It is the one thing no incumbent
method in this benchmark has (`04-experiment-plan.md` Phase 3b: cheap filters in stage 1,
docking in stage 2, matched total budget). It belongs in the ablations, not the grid.
Note the caveat already recorded: REINVENT4 rebuilds its scoring cache per stage, so a
molecule regenerated in stage 2 **is** re-scored and does consume budget.

---

## 6. Summary — what to sweep for hit and spec

Current grid, as of 2026-12-04: σ × `batch_size` × `bucket_size` = 12 combinations.
(It was σ × `batch_size` × DF *type* until the SI was read; see §4a.)

| Axis | Status | Reason |
|---|---|---|
| `batch_size` {16?, 32, 64} | **keep, consider adding 16** | Sets gradient-step count under a fixed budget; the sharpest lever |
| `sigma` {128, 256, 512} | **keep** | Brackets REINVENT4's default and Saturn's frozen choices |
| `diversity_filter.bucket_size` {25, 3000} | **DONE — added 2026-12-04** | Turns "which filter" into "a filter at all". SI Fig. S1a puts the DF's cost at ~45 % of inception's gain, and only when inception is on |
| `diversity_filter.minscore` {0.2, 0.4} | **add if affordable** | The gate that decides whether the DF fires; measured inert at 0.4 on the lead pilot |
| `diversity_filter.type` | **dropped from the grid** | Degenerate beside a non-filling bucket; only meaningful once "filter vs no filter" is settled, which is what the grid now measures |
| inception on/off | **ablation, not grid** | Pairs with the DF arm; 2×2 is the honest shape but it is a Phase 3 question |
| `learning_strategy.type`, `rate` | freeze | Breaks the Saturn ablation / co-varies with σ |
| `temperature`, `sample_strategy`, `distance_threshold` | **inert for RNNs** | Would buy a larger grid of identical runs |
| `unique_sequences` | freeze | Deprecated upstream |

**Cost reality.** Any axis added to spec costs 14.7× what it costs on hit (job `500291`),
so a 24-combination spec grid is ~46 GPU-days of docking at the pessimistic walltime
bound. If only one axis can be added to spec, it is `bucket_size`.

## Open

- [x] Read the paper SI the user referenced on inception × DF and either confirm or
      correct §4. **Done 2026-12-04** — both PDFs supplied by the user under
      `reinvent4/paper/` (gitignored). The SI **confirms** it, and §4a records the
      numbers, the two caveats on transferring them, and one correction to §4 (every
      scaffold filter also carries a global duplicate-SMILES memory).
- [ ] **Lead only:** the main paper recommends `PenalizeSameSmiles` for Mol2Mol; both
      lead configs use `IdenticalMurckoScaffold`. Decide before the lead sweep, not now.
- [ ] Nothing here is measured **on PMO-Dock**. The SI's ablation is a QSAR surrogate at
      30,000 molecules; ours is docking at 3,000. The `bucket_size` axis is in the grid
      so Phase 1 answers it for this benchmark — until it runs, §4a is the paper's
      result, not ours.
- [x] Decide the `bucket_size` / inception arms with the user before Phase 1 submits.
      **Decided 2026-12-04 in two steps. First: wait for the SI** — the recommendation
      stood as a recommendation and the grids were left alone, because §4 was a mechanism
      traced from code and nothing had been read that measured it.
      **Then, once the SI was read: taken, by replacement.** `bucket_size: [25, 3000]`
      is now an axis in `hit/hparams.yaml` and `spec/hparams.yaml`, the `type` axis is
      gone, the defaults in `hit.json` / `spec.json` are 3000, and both grids are still
      12 combinations. See the "Changed 2026-12-04" block in §4. The inception on/off arm
      is **not** taken: it stays a Phase 3 ablation, since the SI measures inception as
      the single largest positive effect in the figure and there is no case for sweeping
      it away under a 3,000-call budget.
