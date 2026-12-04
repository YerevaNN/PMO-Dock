# How the bridge works, and why it is built this way

## Shape of the integration

```
reinvent4/
  plugins/reinvent_plugins/components/comp_pmodock.py   <- the whole bridge
  configs/{hit,spec,lead_m2m,lead_libinvent}.json
  {hit,lead,spec}/hparams.yaml
  runner_common.py
  reinvent_hit_runner.py          <- hit and spec (both de novo)
  reinvent_lead_runner.py         <- mol2mol and libinvent
  slurm/{setup,hit,lead,spec}.slurm
  env/setup.sh
  tests/{conftest.py,test_budget_accounting.py}
```

No upstream file is patched. The bridge is a single REINVENT4 scoring component
discovered through its native namespace-package plugin mechanism.

**`reinvent4/plugins/` must contain no `__init__.py` at any level.** It is a native
namespace package that merges with REINVENT4's own `reinvent_plugins.components`; an
`__init__.py` makes it a regular package and discovery silently stops finding our file.
`reinvent4/__init__.py` (one level up) is fine and unrelated.

## What the component computes

One endpoint returning the aggregated benchmark reward in `[0,1]`, with raw properties as
metadata. One endpoint rather than several because REINVENT4's own aggregator
(`arithmetic_mean` / `geometric_mean` over normalised weights) is *not* the benchmark's
aggregation, and mixing the two would make the reward incomparable to the other methods.
Our component does the aggregation; REINVENT4's aggregator sees a single value and passes
it through.

Both reward shapings from `benchmark/rewards.py` are supported, mirroring
`saturn/oracles/docking/geam_oracle.py` so numbers line up:

- **`geam`** — `clip(dock,0,20)/20 × QED × (10−SA)/9`, times similarity on lead, and on
  spec replaced by `margin × dock_norm × QED × SA` where
  `margin = clip(dock_norm − anti_norm, 0, 1)`.
- **`hit`** — product of Gaussian distance-to-constraint-window terms via
  `hit_reward(...)` with windows from `task_name2constraints(...)` and sigmas from
  `select_sigma(...)`.

Everything comes from `benchmark/`: `DockingOracleClient`, `hit_reward`, `select_sigma`,
`task_name2constraints`, `parse_geam_spec_target`, `sascorer`. Nothing is reimplemented,
so a change to the benchmark's oracles propagates to REINVENT4 automatically.

### Docking must be the HTTP service

The `reinvent4` env deliberately has no OpenBabel or QuickVina. Installing them would mean
fighting the torch/rdkit pins for no benefit, since the benchmark already has an HTTP
docking service designed for exactly this. Both runners refuse to start without
`--oracle_url` or `DOCKING_VINA_URL`, and the component raises in `__init__` rather than
failing halfway through a run.

## Budget accounting — the critical piece

REINVENT4 has no oracle budget (see `01-upstream-research.md`). The component owns it,
reproducing `saturn/oracles/oracle.py:148` semantics exactly:

- one oracle call == one **distinct canonical** SMILES actually scored;
- invalid, in-batch-duplicate and filter-rejected molecules cost nothing (REINVENT4 masks
  them before the component is called);
- repeats across steps are served from the component's own dict.

`no_cache = True` disables REINVENT4's per-component cache. This is deliberate and matters
for two reasons from the upstream reading:

1. REINVENT4's cache keys on the **raw** SMILES, which is randomized by default, not the
   canonical form. The benchmark counts canonical SMILES. Left alone, the two disagree.
2. The cache is **rebuilt at every `[[stage]]` boundary**, so a curriculum run would
   re-score molecules and overspend the budget invisibly.

Our dict is canonical-keyed and global across stages.

A `_in_flight` set guards the window between reserving a batch and recording its scores.
REINVENT4 scores serially by default so this is defensive, but it costs one set and makes
the invariant hold if `parallel` is ever set. (It should not be — see "Do not set
`parallel`" below.)

### Termination

When the budget is spent, the history is already flushed (written and `flush()`ed after
every batch, so a hard crash loses nothing) and `BudgetExhausted` is raised.

`BudgetExhausted` subclasses REINVENT4's **`StageInterruptedControlled`** — the exception
its `Handler` context manager and `Reinvent.py::main` already catch, normally used for
SIGUSR1. So the run ends through REINVENT4's own graceful path: agent checkpoint written,
summary CSVs flushed, exit status 0. No wrapper script, no special exit-code handling in
the runners.

The import is defensive (`try: from reinvent.runmodes.handler import ... except ImportError:
_StopBase = RuntimeError`) purely so the component stays importable in tests without a
REINVENT4 install.

`max_steps` is set by `set_budget()` to `ceil(budget / batch_size) × 20` — a safety net
only, in case the agent collapses onto molecules that are all cached or invalid and
therefore never consume budget.

## Output format

`history.csv` per run, columns chosen to match what Saturn writes so
`benchmark/metrics/task_metrics.py` works with no new code:

```
oracle_calls, smiles, scaffold, reward, raw_vina, qed, raw_sa, aggregated_reward
           [+ raw_vina_antitarget on spec]   [+ raw_similarity on lead]
```

Directory layout from `get_log_dir()`, matching the other methods:
`$OUT_DIR/reinvent4/<config>/<date>/exp-N/<target>/seed-K/` for hit and spec;
`.../exp-N/start_mol_idx-J/<target>/seed-K/` for lead, matching
`saturn_lead_runner.py`'s split of `--start_mol_idx` (which lead molecule) from `--seeds`
(RNG seed).

## Lead task mapping

The similarity floor is a **run parameter**, `--sim_thresholds` (one run per value,
default `0.6`), not a task constant. The benchmark's `lead.sim_04` / `lead.sim_06` table
names two points on a continuum; nothing in the method requires picking one of them, and
sweeping the threshold is a legitimate experiment. The component builds its window as
`[sim_thr, 1.0]` directly and never reads the tier table. The `sim_thr-<value>` directory
level and the float-list CLI follow `genmol/genmol_lead_runner.py`, which already had this
shape.

The Mol2Mol prior is *derived* from the threshold rather than fixed to a tier, because the
priors are trained per similarity regime:

| Threshold | Mol2Mol prior | Why |
|---|---|---|
| `>= 0.5` | `.m2m_high` | trained on high-similarity pairs |
| `< 0.5` | `.m2m_medium` | trained on the band below |

`--m2m_prior` overrides the pairing when a run wants to decouple the two.

The seed from `benchmark.actives_loader.lead_seed_smiles(target, idx)` is written to a
one-line `seed.smi` and handed to REINVENT4 as `parameters.smiles_file`. Because
`learning.py` holds `input_smilies` fixed across steps, the agent is fine-tuned for that
specific seed.

For LibInvent the seed's Bemis-Murcko scaffold is computed, and a dummy atom `*` is added
at each scaffold atom that carried a side chain in the parent — giving the explicit
attachment points LibInvent expects. The similarity reward is always measured against the
**lead molecule**, never the scaffold.

**Verified on all 15 lead seeds: 14 work, `5ht1b` index 2 fails.** That molecule is
entirely scaffold with no R-groups to decorate; the runner raises a clear error pointing
at `--generator mol2mol`. Mol2Mol covers all 15, which is why it is the primary lead
generator and LibInvent the secondary.

## Known divergences from Saturn, to report rather than hide

1. **No replay on lead.** Inception is Reinvent-RNN only upstream, so Mol2Mol and
   LibInvent runs have no experience replay while hit and spec do. Saturn replays
   everywhere. This is an upstream limitation, not a configuration choice.

2. **Lead similarity window on `--reward_type hit`.** Saturn's `HITOracle` hardcodes
   `similarity_range = [0.4, 1.0]` even for the 0.6 tier. We match neither that hardcoding
   nor the benchmark's tier table: the window is `[--sim_thresholds, 1.0]`, whatever the
   run asked for. **Resolved 2026-10-30 (user decision): the threshold is a run argument,
   defaulting to 0.6.** So a `hit`-reward lead run at 0.6 is deliberately *not*
   bit-identical to Saturn, and a run at 0.4 coincides with it. `geam` is unaffected, and
   the headline lead runs use `geam`. Worth one sentence in the paper rather than hiding.

3. **Per-protein windows on lead.** Docking/QED/SA windows come from `hit.<protein>`,
   following Saturn's convention, with similarity layered on top.

## Gotchas worth remembering

- **Seeding is broken upstream, not merely quirky.** `reinvent/Reinvent.py` reads the seed
  from the *config* but gates it on the *command-line* flag, and `ReinventConfig` forbids
  a `seed` key -- so the config route crashes and the CLI route silently passes `None`.
  `--seed N` does nothing at v4.5.11. Runs go through `reinvent4/reinvent_launch.py`,
  which applies the seed itself; never invoke `reinvent.Reinvent` directly, or the run is
  unseeded. See `05-phase0-smoke.md`. (An earlier note here said "pass both" -- that is
  wrong, and passing both is exactly what crashes.)
- **Do not set `parallel` in `[scoring]`.** The component is one HTTP call; parallel
  scoring moves it into subprocesses where neither the budget counter nor the
  `BudgetExhausted` stop propagates.
- **Config format is inferred from the file suffix.** We write `.json`, matching Saturn's
  convention in this repo, which also avoids needing a TOML writer.

## Tests

`reinvent4/tests/test_budget_accounting.py`, 9 tests, all passing. They pin the one thing
that would silently invalidate every number in the paper:

- distinct molecules each cost exactly one call;
- repeats across calls are free, and the docking service sees each molecule once;
- in-batch duplicates and non-canonical spellings (`CCO` / `OCC` / `C(C)O`) collapse to one;
- the budget is never exceeded, even when a single batch is larger than the whole budget;
- calls after exhaustion keep raising;
- scores align positionally with input, unparsable molecules give `NaN` (never a `0.0`
  that looks like a real score);
- lead mode logs similarity, and a seed scored against itself gives `1.0`;
- spec mode builds two docking clients and adds the antitarget column;
- missing docking service raises at construction.

`tests/conftest.py` stands in the two upstream symbols the component imports (`add_tag`,
`ComponentResults` — a 3-line decorator and a plain dataclass) when `reinvent` is not
importable, and steps aside when it is. So the tests run on any box with rdkit, without a
700 MB checkout and a torch install.

A second suite, `test_configs_validate.py`, runs only where REINVENT4 is installed
(`reinvent4/slurm/tests.slurm`) and checks the things that would otherwise be found by a
failed GPU job:

- every shipped config parses as upstream's pydantic `RLConfig`;
- PMODock is the *only* scoring component, so REINVENT4's own aggregator stays a no-op
  (a second component would silently change the reward);
- seeded configs declare a `smiles_file` and de novo ones do not;
- `inception` appears only on the de novo configs, since upstream guards it on
  `model_type == "Reinvent"`;
- every prior the configs name resolves on disk, and so does the Mol2Mol prior chosen for
  any similarity threshold in `[0, 1]` -- parameterised across the 0.5 cutoff rather than
  over two fixed tiers, since the threshold is now free.

## A note on failed docks

`DockingOracleClient.predict` maps the `99.9` failure sentinel to `0.0`, while the inline
`DockingOracle.predict` returns `99.9` unchanged. REINVENT4 always uses the HTTP client,
so a failed dock arrives as `0.0` and scores as the worst possible dock — reward ≈ 0 under
both shapings. The `DOCKING_FAILURE` branches in the component therefore never fire on
this path; they are retained (and now commented) so the code stays correct for raw
affinities or an inline oracle. `saturn`'s `geam_oracle.py` has exactly the same shape and
the same dead branches, so behaviour matches the incumbent.
