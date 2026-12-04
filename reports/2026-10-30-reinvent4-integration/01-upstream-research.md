# REINVENT4 upstream: what it is and what it actually does

Source-level reading of the REINVENT4 tree, not the paper. The 2024 *J. Cheminform.*
paper (Loeffler et al., [10.1186/s13321-024-00812-5](https://jcheminf.biomedcentral.com/articles/10.1186/s13321-024-00812-5))
describes v4.0/4.1; the tree has moved well past that. Where they disagree, the code wins.

Read at HEAD `3cf206e` (v4.8.24) and at tag `v4.5.11`, which is what we pin.

## Generators

| Prior | Architecture | Seed input | Output |
|---|---|---|---|
| **Reinvent** | SMILES LSTM, 3×512, embedding 256, max_seq 256 | none — de novo | SMILES + NLL |
| **LibInvent** | RNN encoder-decoder, 3×512 | scaffold with `*` attachment points | decorated molecule |
| **LinkInvent** | RNN encoder-decoder, 3×512 | two warheads, `A \| B` | linker |
| **Mol2Mol** | Transformer, 6 layers, 8 heads, d_model 256, ff 2048 | one compound per line | analogue |
| **Pepinvent** | Transformer | peptide SMILES | peptide variant |

Mol2Mol ships per similarity regime: `.m2m_high`, `.m2m_medium`, `.m2m_mmp`,
`.m2m_scaffold`, `.m2m_scaffold_generic`, `.m2m_similarity`. The registry mapping dot-keys
to filenames is `reinvent/utils/prior_registry.py`, resolved against
`$REINVENT_PRIOR_BASE`.

Only Reinvent, LibInvent and Mol2Mol matter here. LinkInvent needs two warheads, which no
PMO-Dock task provides; Pepinvent is peptides.

## The RL algorithm

`reinvent/runmodes/RL/reward.py`. DAP — Direct Augmented Prior — is the only
non-deprecated strategy:

```
log P_aug(T) = log P_prior(T) + σ · S(T)
L(T)         = (log P_aug − log P_agent)²
```

with `S ∈ [0,1]`, loss `.mean()`ed over the batch, Adam on the agent's parameters, prior
frozen. Defaults from `reinvent/runmodes/RL/validation.py` (authoritative; `configs/PARAMS.md`
is stale in places): `batch_size = 100`, `sigma = 128`, `rate = 1e-4`,
`randomize_smiles = true`.

This is unchanged since REINVENT 2 / the LibInvent paper
([10.1021/acs.jcim.1c00469](https://doi.org/10.1021/acs.jcim.1c00469)). REINVENT4's RL is
not a new algorithm — it is the same σ-regularised update in a rewritten codebase. What is
new in 4 is the unified CLI and config, all generators usable under all run modes, staged
learning as a first-class multi-stage loop, the rewritten scoring subsystem with its
plugin mechanism, per-component caching, and the filter-semantics change (filters are no
longer also scored as components, unlike REINVENT 3).

Deprecated and `FutureWarning`-emitting: `mascof`, `mauli`, `sdap`. Undocumented but
reachable via `getattr`: `dap_reinforce`, `mauli_reinforce`, `mascof_reinforce`.

### Diversity filters

`reinvent/runmodes/RL/memories/`. Four types, same four params. Core logic in
`score_scaffolds`: a SMILES already in the **global** SMILES memory scores `0.0`
unconditionally; otherwise, if `score >= minscore` it is memorised and its scaffold bucket
incremented; a full bucket also scores `0.0`. So the DF is simultaneously a global
duplicate-killer and a scaffold-saturation penalty.

| Type | Behaviour |
|---|---|
| `IdenticalMurckoScaffold` | exact Murcko scaffold buckets |
| `IdenticalTopologicalScaffold` | `MakeScaffoldGeneric` on the Murcko scaffold |
| `ScaffoldSimilarity` | atom-pair FP, **Dice** similarity — the docstring says Tanimoto, the code uses `BulkDiceSimilarity` |
| `PenalizeSameSmiles` | multiplies by `penalty_multiplier` on re-sight |

### Inception (experience replay)

`reinvent/runmodes/RL/memories/inception.py`. Top-`memory_size` list sorted by score,
`sample_size` drawn per step, agent NLLs recomputed, same DAP loss applied, concatenated
into the batch loss before `.mean()`. So the effective batch is `batch_size + sample_size`
and the replay term is diluted by `1/(B+S)`. Replayed molecules are **not** re-scored — no
extra oracle cost.

**Reinvent-RNN only.** `setup/inception.py` guards on `model_type == "Reinvent"` and
carries an explicit `FIXME: this won't work for Lib- and Linkinvent`. This is a real
asymmetry for our lead runs — see `02-integration-design.md`.

## Scoring and the plugin mechanism

`[scoring]` → aggregator (`arithmetic_mean` ≡ `custom_sum`, or `geometric_mean` ≡
`custom_product`; weights normalised, NaN masked out of both score and weight arrays) →
a list of components, each with endpoints carrying `name`, `weight`, `params.*`,
`transform.*`.

Three ways to plug in external scoring:

1. **Native namespace-package plugin.** A `comp_*.py` file under a
   `reinvent_plugins/components/` directory on `PYTHONPATH`, with **no `__init__.py`**
   anywhere in that path (it breaks native-namespace discovery). Class decorated
   `@add_tag("__component")`, params dataclass `@add_tag("__parameters")`. `__call__`
   must return exactly `len(smilies)` values per endpoint or REINVENT raises
   `RuntimeError`. **This is what we use.**
2. **`ExternalProcess`** — subprocess, SMILES on stdin, JSON on stdout.
3. **`REST`** — HTTP. ⚠️ Broken at HEAD: `NameError` on an undefined `smilies_list` in
   `REST.__call__`. Unusable without a patch.

## Oracle budget semantics — the part that matters most

**REINVENT4 has no budget concept.** The only stop condition is `max_steps` per stage.
There is no `max_oracle_calls`, no global counter, no exception on exhaustion.

And `batch_size × steps` badly overstates the real call count, for two reasons:

1. **Pre-scoring masking.** `validate_smiles` labels each sampled SMILES `VALID`,
   `INVALID` or `DUPLICATE` (duplicate = canonical form already seen *within this batch*).
   `Scorer.compute_results` ANDs those masks with the filter components' verdicts, and
   masked SMILES are **never passed to the component** — they get a hard-coded `0.0`. So
   invalids, in-batch duplicates and filter rejects cost nothing.
2. **Cross-step caching.** Every component gets a `cache = defaultdict(dict)` keyed on
   SMILES. `compute_component_scores` splits each batch into cache hits and new SMILES and
   calls the component only on the new ones. A component opts out with
   `self.no_cache = True`.

Two traps in that cache for a budgeted benchmark: it keys on the **raw** SMILES string,
which may be randomized (`randomize_smiles = true` by default), not the canonical form;
and it is **rebuilt per stage**, since `create_packages.py` constructs a fresh `Scorer`
for each `[[stage]]`. A molecule regenerated in stage 2 is re-scored.

Net: within a stage, oracle calls ≈ distinct valid filter-passing SMILES generated so far.
Any budgeted comparison has to define and enforce the accounting itself.

## The two risks, and how they resolved

### Risk 1 — are the priors obtainable? **Yes, from tag v4.5.11.**

HEAD has no `priors/` directory; the README points at
[Zenodo](https://doi.org/10.5281/zenodo.15641296). Checked the Zenodo API directly
(record `20701824`): it has exactly **one** version, holding `reinvent_pubchem.prior`,
`libinvent.prior`, `linkinvent.prior`, `pepinvent.prior`, the two `*_transformer_pubchem`
priors and `pubchem_ecfp4_...prior`. It has **neither `reinvent.prior` (the ChEMBL de-novo
prior) nor any `mol2mol_*.prior`**, despite `prior_registry.py` naming them.

Resolved by checking the git tags instead. `v4.0.35`, `v4.1.8` and `v4.5.11` all carry a
`priors/` directory with every prior as a **plain git blob** — not LFS, confirmed by
fetching one from `raw.githubusercontent.com` and getting a PyTorch zip archive rather
than a pointer file. `v4.5.11` is the richest: all nine, including both Mol2Mol tiers we
need and the PubChem pair prior.

So: `git clone --depth 1 --branch v4.5.11` gets the code and all priors in one step.

### Risk 2 — does Mol2Mol RL work seeded per-target? **Yes.**

This was the one that mattered: if Mol2Mol under RL only sampled from a fixed seed without
learning, the whole lead story collapses.

`reinvent/runmodes/RL/learning.py:130` — the optimisation loop is

```python
for step in range(self.max_steps):
    self.sampled = self.sampling_model.sample(self.input_smilies)
```

`input_smilies` comes from `parameters.smiles_file` and is **constant across steps**. And
`reinvent/runmodes/samplers/mol2mol.py` does `smilies = smilies * self.batch_size` under
the multinomial strategy. So one seed molecule yields `batch_size` analogues per step,
and the agent is fine-tuned to produce *better* analogues of that specific seed.

That is precisely the lead task's shape: one seed from `benchmark/actives.csv`, a
similarity constraint, and docking to maximise.

`Mol2MolLearning.score` additionally applies a distance penalty
(`runmodes/RL/distance_penalty.py`): `total_scores *= min(1, threshold / prior_nll)`,
which damps molecules the prior finds very unlikely. `distance_threshold` is therefore a
real lever on how far the agent may drift from the seed — it is in our lead hparam grid.

## Version pin consequence

We pin **`v4.5.11`**, not HEAD. Beyond the priors, the dependency sets differ sharply:

| | HEAD (4.8.24) | v4.5.11 |
|---|---|---|
| torch | `==2.12.0` exact | `==2.5.1+cu124` |
| numpy | `>=2,<3` | `>=1.21,<2` |
| pandas | `>=3,<4` | `>=2,<3` |
| rdkit | `>=2025.09.1` | `>=2021.0` |
| python | `>=3.11` | `>=3.10` |

v4.5.11's set coexists with the `benchmark` package; HEAD's does not without a fight.

One wart at v4.5.11: `openEye-toolkits` is a **hard** dependency in `[project].dependencies`
(HEAD moved it to an extra). It needs a commercial licence and a private index, and is
only reachable through optional scoring components. We filter it — and `chemprop` /
`descriptastorus`, same reasoning plus chemprop 1.5 constrains torch — out of the
requirements before installing. See `03-environment-setup.md`.
