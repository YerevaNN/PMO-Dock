# Generator modes per task, and what is worth tuning — 2026-12-04

**Status:** analysis only. **No SLURM job was submitted in this session**, and REINVENT4
has still never run. Everything below is read off the code on branch `reinvent4`
(`f2ebe22`), the upstream checkout at `/mnt/weka/gsimonyan/large-assets/reinvent4/src`
(v4.5.11), and the priors on disk. Claims that were *not* verified by execution are
marked as such.

## 0. The one piece of run history that changed since 2026-11-07

Phase 0 smoke job **374914 never ran**:

```
JobID    JobName          State       Elapsed  Start  End                  ReqMem  ExitCode
374914   reinvent4_smoke  CANCELLED+  00:00:00 None   2026-11-07T22:08:35  64G     0:0
```

`Start` is `None` and `Elapsed` is `00:00:00` — it was cancelled in the queue, before
allocation. There is no `reinvent4/` directory under `/mnt/weka/gsimonyan/results/`, and
no `reinvent4_*` job appears anywhere in `sacct` since 2026-11-01. So:

- **The Phase 0 gate is still open.** `04-experiment-plan.md` says do not launch
  hit/lead/spec until a smoke run shows `history.csv` with exactly 300 rows. That is
  still the next action.
- **`reinvent4/slurm/{hit,lead,spec}.slurm` remain unsized.** All three still carry
  `--time=4-00:00:00`, no `--mem`, `--cpus-per-task=10`, `--gres=gpu:1`. That was
  deliberate on 2026-11-07, pending 374914's measurements. Those measurements do not
  exist, so the sizing question is unchanged, not resolved. Do not use
  `.claude/skills/experiment-design/scripts/calibrate.sh` on the `reinvent4` pattern —
  there is no `COMPLETED` job for it to learn from, and its known `Elapsed`-across-all-
  states defect would read the cancelled 374914 as a zero-length success.

## 1. Which generator mode fits which task

REINVENT4 v4.5.11 ships four generative modes. The mapping below is forced by the task
definitions in `benchmark/tasks.py`, not by preference.

| Task | Budget | Mode | Prior | Why |
|---|---|---|---|---|
| **hit** | 3000 | **Reinvent** (de novo RNN) | `.reinvent` | No seed structure exists. The task is unconstrained de novo generation against a docking floor plus QED/SA windows. |
| **spec** | 3000 | **Reinvent** (de novo RNN) | `.reinvent` | Same shape as hit; only the reward differs (target-minus-antitarget margin). `reinvent4/configs/spec.json` is `hit.json` with a different target and the margin term. |
| **lead** | 1000 | **Mol2Mol** (primary), **LibInvent** (secondary) | `.m2m_high` / `.m2m_medium`, `.libinvent` | A seed active is given and the output must stay within a Tanimoto radius of it. Both modes take the seed as model input. |
| — | — | **LinkInvent** | `.linkinvent` | **Does not fit any current task.** |

### Why the others do not fit

- **LinkInvent is excluded by the task definition, not by performance.** It takes *two*
  fragments and designs the linker between them. No PMO-Dock task supplies a fragment
  pair; `benchmark/actives_loader.py:lead_seed_smiles` returns one whole molecule. There
  is no config for it on the branch and there should not be one. The `linkinvent.prior`
  is on disk only because `env/setup.sh` verifies all eight shipped priors as an
  integrity check.
- **Reinvent (de novo) does not fit lead** as the headline run, because it cannot express
  the constraint structurally — it would have to discover similarity-to-seed through the
  reward alone. That is exactly the comparison `04-experiment-plan.md` Phase 3c proposes
  as an *ablation* (seeded vs de novo on the same lead tasks). Worth running as an
  ablation; wrong as the headline.
- **Mol2Mol / LibInvent do not fit hit or spec**, and the repo enforces this:
  `reinvent4/tests/test_configs_validate.py:99` asserts `hit.json` and `spec.json` carry
  no `smiles_file`, and that the two lead configs do.

### How the lead task's similarity constraint drives the choice

The lead constraint is a similarity *floor*, and it enters in three places at once:

1. **Reward.** `comp_pmodock.py` multiplies the GEAM reward by the Tanimoto similarity to
   the lead (ECFP4, 2048 bits), and under `--reward_type hit` adds
   `constraints["similarity_score"] = [sim_thr, 1.0]` as a Gaussian-windowed term.
2. **Model.** Mol2Mol's prior is itself trained on similarity-paired molecules, so
   analogues come out near the seed without the reward having to push them there.
3. **Prior selection.** `reinvent_lead_runner.py:m2m_prior_for` picks `.m2m_high` for
   `sim_thr >= 0.5` and `.m2m_medium` below. The similarity threshold therefore *changes
   which model runs*, which is why the runner makes `sim_thr-T` the outermost sweep
   directory level — it changes the task, not just a hyperparameter.

LibInvent carries the constraint differently and more rigidly: it keeps the seed's
Bemis–Murcko scaffold fixed and decorates the R-group positions
(`reinvent_lead_runner.py:scaffold_with_attachment_points`). That guarantees a shared
core but cannot modify the core at all. It also **cannot cover the whole task**: the
`5ht1b` start molecule 2 is all scaffold with no R-groups, so the runner raises. Report
LibInvent on 14 of 15 seeds explicitly; do not average over a smaller set silently.

**Recommendation: Mol2Mol is the primary lead generator; LibInvent is a secondary run,
not a replacement.** This is what `slurm/lead.slurm` already defaults to.

## 2. Priors actually on disk — verified 2026-12-04

All ten files are present at
`/mnt/weka/gsimonyan/large-assets/reinvent4/src/priors` (~700 MB), from the v4.5.11
checkout. The dotted names in the configs are **upstream registry aliases**, not paths —
`reinvent/utils/prior_registry.py:19-27` resolves them against `$REINVENT_PRIOR_BASE`,
which every SLURM script exports.

| Alias | File | Model type (read from the checkpoint) | Used by |
|---|---|---|---|
| `.reinvent` | `reinvent.prior` (23 MB) | `Reinvent` | `configs/hit.json`, `configs/spec.json` |
| `.libinvent` | `libinvent.prior` (95 MB) | `Libinvent` | `configs/lead_libinvent.json` |
| `.m2m_high` | `mol2mol_high_similarity.prior` (80 MB) | `Mol2Mol` | `configs/lead_m2m.json`, `sim_thr >= 0.5` |
| `.m2m_medium` | `mol2mol_medium_similarity.prior` (80 MB) | `Mol2Mol` | `sim_thr < 0.5` |
| `.linkinvent` | `linkinvent.prior` (95 MB) | `Linkinvent` | nothing — no task fits |
| `.m2m_mmp`, `.m2m_scaffold`, `.m2m_scaffold_generic` | present | `Mol2Mol` | unused |

**Two naming traps.** The shipped `.libinvent` and `.linkinvent` priors are the **RNN**
models (`Libinvent`, `Linkinvent`), *not* the `LibinventTransformer` /
`LinkinventTransformer` variants upstream also knows about. This matters for tuning — see
§3. And the registry maps `.m2m_similarity` to
`pubchem_ecfp4_with_count_with_rank_reinvent4_dict_voc.prior`, while the file literally
named `mol2mol_similarity.prior` has **no alias at all**. Nothing in this repo uses either;
noted so nobody wires one up by guessing.

## 3. What is worth tuning, per mode

### 3a. The knobs that are real, and the ones that are silently inert

`setup_sampler.py:16` defines `TRANSFORMERS = ["Mol2Mol", "LinkinventTransformer",
"LibinventTransformer", "Pepinvent"]` and gates three parameters on membership. Combined
with the model types in §2, that gives:

| Parameter | `Reinvent` (hit/spec) | `Mol2Mol` (lead) | `Libinvent` (lead) |
|---|---|---|---|
| `temperature` | **ignored** | **live** (`setup_sampler.py:62`) | **ignored** |
| `sample_strategy` | ignored (forced `None`) | **live** | ignored |
| `randomize_smiles` | live | **forced to `False`** with a warning (`setup_sampler.py:37`) | live |

Two consequences for the shipped configs:

- `temperature` is a **Mol2Mol-only** lever. Putting it in `hit/hparams.yaml` or
  `spec/hparams.yaml` would burn a sweep axis on a parameter that does nothing.
- `configs/lead_m2m.json` sets `"randomize_smiles": true`, which upstream overrides to
  `false`. Harmless — Mol2Mol was trained on canonical SMILES and the override is correct
  — but the config line is misleading and should be set to `false` to match reality.

### 3b. Budget coupling — what is safe and what is not

The oracle budget is fixed per task (3000 hit/spec, 1000 lead) and is enforced by the
component, not by REINVENT4: `comp_pmodock.py` counts **one distinct canonical SMILES
actually scored** as one call, and raises `BudgetExhausted` at the ceiling. So *no*
hyperparameter can inflate the number of scored molecules — the count is pinned by
construction, and `test_budget_accounting.py` holds that invariant.

What hyperparameters *do* change is **how that fixed budget is spent**:

- **`batch_size` is the sharpest budget-coupled knob**, because it sets the number of
  gradient steps: `steps ≈ budget / batch_size`. At the shipped `batch_size: 64` the
  **lead task gets only ~16 gradient steps** on its 1000-molecule budget, and hit/spec get
  ~47. Sixteen policy updates is close to no RL at all. At `batch_size: 32` lead gets ~31.
  This is the one axis most likely to decide whether REINVENT4 is competitive at all, and
  it is already in all three grids.
  (Note `min_steps: 50` in every stage is unreachable on lead — budget exhausts first.
  Harmless, since `BudgetExhausted` terminates through REINVENT4's graceful path.)
- **`sample_strategy: beamsearch` is budget-coupled *and* breaks seeding.**
  `setup_sampler.py:63` sets the beam width to `batch_size`, and beam search is
  deterministic — all three seeds of a Mol2Mol run would produce the same molecules, and
  the seed-to-seed spread reported for the other four methods would be zero for this one.
  **Freeze at `multinomial`. Do not sweep this.**
- Anything that produces invalid or duplicate molecules costs no budget (by design,
  matching `saturn/oracles/oracle.py:148`). That is the agreed fair semantics, but it
  means a badly-tuned config buys extra *sampling* for free and so costs extra
  *wall-clock* at identical budget. Relevant to job sizing, not to comparability.

### 3c. Worth a sweep vs. leave at default

**hit and spec (`Reinvent`, budget 3000)** — current grid is σ × batch × DF type = 12.

| Knob | Verdict | Note |
|---|---|---|
| `batch_size` ∈ {32, 64} | **sweep** | The real lever (§3b). Consider adding 16. |
| `learning_strategy.sigma` | **sweep, but fix the range** | See the correction below. |
| `diversity_filter.type` | **sweep** | Murcko vs `ScaffoldSimilarity`. |
| `learning_strategy.rate` (1e-4) | **freeze** | Upstream default; co-varies with σ, and the grid cannot afford a third interacting axis. |
| `learning_strategy.type` (`dap`) | **freeze** | Changing it breaks the Saturn ablation, which is the point of having REINVENT4 at all. |
| `temperature` | **freeze** | Inert for `Reinvent` (§3a). |
| `diversity_filter.bucket_size` / `minscore` | **freeze on hit/spec**, but see §3d | 25 / 0.4 are upstream defaults and are defensible across 3000 molecules. |
| `inception.memory_size` / `sample_size` | **freeze** | 100 / 10. Note inception is Reinvent-only upstream (`setup/inception.py` guards on `model_type == "Reinvent"` with an explicit FIXME), so hit/spec get replay and lead does not — a real asymmetry against Saturn that belongs in the write-up, not in a sweep. |
| `reward_type` (`geam` / `hit`) | **freeze at `geam`** | It is the reward *definition*, not a hyperparameter. All four incumbent methods are tuned at `geam` per `BEST_HPARAMS.md`. |

> **Correction to the σ range.** Both `hit/hparams.yaml` and `spec/hparams.yaml` justify
> `sigma: [64, 128, 256]` with the comment *"saturn's best is 64 on hit"*, and
> `04-experiment-plan.md` repeats it. **That is wrong.** `BEST_HPARAMS.md` — the frozen
> source of truth — records Saturn's best as **σ=256 on hit, σ=512 on lead, σ=512 on
> spec**. The grid therefore brackets a value Saturn never chose and puts Saturn's actual
> hit optimum at the top edge of the range, with nothing above it. Change the hit/spec
> axis to **`[128, 256, 512]`**, which brackets the REINVENT4 default (128) and Saturn's
> frozen choice (256–512). Same count, no extra cost. The lead axis `[64, 128]` is worse
> still against a frozen σ=512 and should become **`[128, 512]`**.

**lead (`Mol2Mol`, budget 1000)** — current grid is σ × batch × distance_threshold = 8.

| Knob | Verdict | Note |
|---|---|---|
| `batch_size` ∈ {32, 64} | **sweep** | Sharpest here — 16 vs 31 gradient steps (§3b). |
| `sigma` | **sweep, range corrected to [128, 512]** | As above. |
| `distance_threshold` ∈ {100, 99999} | **sweep — keep** | Mol2Mol-specific. Damps molecules the prior finds unlikely in NLL terms; `99999` is the upstream default and effectively disables it. This is the model-side analogue of the similarity floor, so it is exactly the right axis for this task. |
| `temperature` | **add to the sweep** | Mol2Mol-only and live. It trades analogue diversity against staying near the seed — the lead task's central tension — and it is currently **not** in `lead/hparams.yaml`. Suggest {0.8, 1.0, 1.2} if the grid can afford it, or swap it in for the σ axis if not. |
| `sample_strategy` | **freeze at `multinomial`** | `beamsearch` is deterministic and destroys seed variance (§3b). |
| `sim_thr` (0.4 / 0.6) | **not a hyperparameter** | It changes the task *and* the prior (§1). Report per tier; never tune over it. |
| `m2m_prior` override | **freeze** | Let `m2m_prior_for` pick. |

**lead (`Libinvent`)** — no grid file exists. Carry over the hit grid's σ and
`batch_size` axes; `temperature` and `sample_strategy` are inert for this model (§3a).

### 3d. A concrete risk in the diversity filter on lead — flagged, not measured

`reinvent/runmodes/RL/memories/diversity_filter.py:score_scaffolds` does two things once
a molecule scores at or above `minscore`:

```python
if smiles in self.smiles_memory:
    scores[i] = 0.0
...
if scores[i] >= self.minscore:
    self.smiles_memory.add(smiles)
    self.scaffold_memory.add(scaffold)
    if self.scaffold_memory.bucket_full(scaffold):
        scores[i] = 0.0
```

So after `bucket_size` (25) molecules on one Murcko scaffold have scored ≥ `minscore`
(0.4), **every further molecule on that scaffold gets a training reward of 0**.

On hit and spec that is the intended anti-mode-collapse behaviour. **On lead it is
potentially destructive**, because Mol2Mol analogues of a single seed largely *share the
seed's Murcko scaffold* — which is the scaffold we are deliberately trying to keep.
Worst case, the run gets ~25 useful molecules of signal and then spends the remaining
~975 of its 1000-molecule budget receiving zero reward.

Two things keep this from invalidating results, and one does not:

- **Metrics are safe.** `comp_pmodock.py` writes its own reward to `history.csv` *before*
  REINVENT4's DF touches the score, so `benchmark/metrics/task_metrics.py` reads the true
  reward. The DF degrades *optimization*, not *measurement*.
- **`04-experiment-plan.md` already anticipated this** in prose ("scaffold bucketing
  mostly fires on the seed's own scaffold") and dropped the DF *axis* from the lead grid —
  but `configs/lead_m2m.json` and `configs/lead_libinvent.json` **still declare a
  top-level `IdenticalMurckoScaffold` filter with `bucket_size: 25`**, and
  `run_staged_learning.py:278` honours a top-level `diversity_filter`. So the filter is
  live on lead; it is just not swept. Dropping the axis did not drop the filter.
- **This is reasoning from the code, not a measurement.** Nothing has run. It could be
  that Mol2Mol drifts enough that scaffolds vary. Phase 0 cannot answer it either (it is
  a hit run); the first lead run can, by checking how many `history.csv` rows follow the
  25th distinct-scaffold hit.

**Recommended action:** make the lead DF an explicit decision rather than an inherited
default. Either remove the `diversity_filter` block from the two lead configs, or raise
`bucket_size` to something commensurate with a 1000 budget (e.g. 250), and add a lead
grid axis over that choice so the decision is measured rather than asserted.

## 4. What `best.yaml` pins, and what is still open

`BEST_HPARAMS.md` on `main` is the declared source of truth ("if a config file disagrees
with this table, use the table"). Commit `b5030d3` fixed the per-method/task best configs
and the spec budget and metric.

**Pinned — all four incumbent methods, all three tasks:**

| Algorithm | Hit | Lead | Spec |
|---|---|---|---|
| ChemLlama | exp 6 | exp 7 | exp 27 |
| Genetic GFN | exp 2 | exp 3 | exp 2 |
| GenMol | exp 117 | exp 19 | exp 20 |
| Saturn | exp 10, σ=256 | exp 15, σ=512 | exp 11, σ=512 |

with on-disk configs at `saturn/{hit/configs/hit_best.json, lead/config/lead_best.json,
spec/spec_best.json}`, `genmol/scripts/exps/*/configs/genmol_*_best.yaml`,
`genetic_gfn/multi_objective/genetic_gfn/hparams_best_*.yaml`, and
`genetic_chemllama/genetic/configs/best_*.yaml`.

**Open — everything for REINVENT4:**

- **There is no REINVENT4 row in `BEST_HPARAMS.md`, and no `best.*` config anywhere under
  `reinvent4/`.** The three `hparams.yaml` files are *sweep grids*, not frozen bests, and
  the `slurm/*.slurm` defaults are the headline grid, not a tuned configuration. This is
  correct — nothing has run, so nothing can be frozen — but it means REINVENT4 is not yet
  comparable to the other four on the leaderboard's own terms.
- Also open: the `## Grid → exp index` section at the end of `BEST_HPARAMS.md` is an
  empty stub (a heading and one sentence, no table), so no existing `exp-N` can actually
  be decoded from it. Worth filling in before a fifth method adds more `exp-N` directories.

## 5. Next actions, in order

1. **Fix the σ ranges** in `reinvent4/{hit,spec,lead}/hparams.yaml` and the stale "saturn's
   best is 64" rationale in those files and in `04-experiment-plan.md` (§3c).
2. **Decide the lead diversity filter** explicitly (§3d).
3. **Add `temperature` to `lead/hparams.yaml`**; set `randomize_smiles: false` in
   `configs/lead_m2m.json` to match what upstream does anyway (§3a).
4. **Re-submit Phase 0 smoke.** It is the gate for everything else, it is the only check
   of the budget invariant against the real sampling loop, and it is the only source of
   the walltime and GPU-memory numbers needed to size hit/lead/spec. 374914 never ran.
5. Only then size the sweep with the `experiment-design` skill and run Phase 1.

No `sbatch` was issued in this session.
