# Every REINVENT4 RL hyperparameter: role, value, and applicability here

Read off the v4.5.11 checkout (`reinvent/runmodes/RL/validation.py` and the modules it
drives), 2026-12-04. **Analysis from code, no run behind it** unless a job id is named.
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
harms"** is exactly the shape of result one would expect. It is consistent with the
user's reading of the paper SI (2026-12-04), **but it is not a replication of it** — the
SI has not been read into this notebook. If that finding is to be cited, cite the paper;
this section explains a mechanism, it does not measure an effect.

### What this means for our configs, concretely

`hit.json` and `spec.json` currently ship **both** mechanisms on:

```json
"diversity_filter": {"type": "IdenticalMurckoScaffold", "bucket_size": 25, "minscore": 0.4},
"inception":        {"memory_size": 100, "sample_size": 10}
```

That is precisely the combination reported as unhelpful-to-harmful, and the current grid
varies only *which* filter, never *whether*. We would tune within the bad quadrant and
report the winner as "REINVENT4 tuned".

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

Current grid: σ × `batch_size` × DF type = 12 combinations.

| Axis | Status | Reason |
|---|---|---|
| `batch_size` {16?, 32, 64} | **keep, consider adding 16** | Sets gradient-step count under a fixed budget; the sharpest lever |
| `sigma` {128, 256, 512} | **keep** | Brackets REINVENT4's default and Saturn's frozen choices |
| `diversity_filter.bucket_size` {25, 3000} | **ADD — highest value** | Turns "which filter" into "a filter at all"; the DF/inception interaction makes this the arm most likely to move the result |
| `diversity_filter.minscore` {0.2, 0.4} | **add if affordable** | The gate that decides whether the DF fires; measured inert at 0.4 on the lead pilot |
| `diversity_filter.type` | **keep, lowest priority** | Only meaningful once "filter vs no filter" is settled |
| inception on/off | **ablation, not grid** | Pairs with the DF arm; 2×2 is the honest shape but it is a Phase 3 question |
| `learning_strategy.type`, `rate` | freeze | Breaks the Saturn ablation / co-varies with σ |
| `temperature`, `sample_strategy`, `distance_threshold` | **inert for RNNs** | Would buy a larger grid of identical runs |
| `unique_sequences` | freeze | Deprecated upstream |

**Cost reality.** Any axis added to spec costs 14.7× what it costs on hit (job `500291`),
so a 24-combination spec grid is ~46 GPU-days of docking at the pessimistic walltime
bound. If only one axis can be added to spec, it is `bucket_size`.

## Open

- [ ] Read the paper SI the user referenced on inception × DF and either confirm or
      correct §4. **Not done — the SI has not been read.** Until then §4 is a mechanism,
      not a citation.
- [x] Decide the `bucket_size` / inception arms with the user before Phase 1 submits.
      **Decided 2026-12-04: wait for the SI.** The `bucket_size: [25, 3000]` arm is *not*
      added to `hit/hparams.yaml` or `spec/hparams.yaml` for now — the grids stay at 12
      combinations each, sweeping `sigma`, `batch_size` and `diversity_filter.type`. The
      recommendation above stands as a recommendation; the SI decides whether it is taken.
      Nothing is blocked by this: the arm can be added later without touching the runner,
      since `expand_hparams` reads the grid file at launch.
