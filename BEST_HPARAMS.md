# Category-best hyperparameters

This table is the source of truth for the frozen validation-sweep configuration of each algorithm × task. Runner YAML/JSON files under each method are convenience copies of these values. If a config file disagrees with this table, **use the table**.


## Frozen values (test leaderboard)

| Algorithm | Task | exp | Tuned hyperparameters |
|-----------|------|-----|------------------------|
| ChemLlama | Hit | 6 | `pool_size=10`, `num_prompts=50`, `num_similars=3` |
| ChemLlama | Lead | **7** | `pool_size=10`, `num_prompts=50`, `num_similars=4` |
| ChemLlama | Spec | 27 | `pool_size=20`, `num_prompts=100`, `num_similars=4` |
| Genetic GFN | Hit | 2 | `rank_coefficient=0.01`, `kl_coefficient=0.0005` |
| Genetic GFN | Lead | 3 | `rank_coefficient=0.03`, `kl_coefficient=0.001` |
| Genetic GFN | Spec | 2 | `rank_coefficient=0.01`, `kl_coefficient=0.0005` |
| GenMol | Hit | 117 | `softmax_temp=1.5`, `randomness=1.2`, `gamma=0.5`, `pool=random`, `reward=original` |
| GenMol | Lead | 19 | `softmax_temp=1.5`, `randomness=3`, `gamma=0`, `pool=seed`, `reward=original` |
| GenMol | Spec | 20 | `softmax_temp=0.5`, `randomness=0.5`, `gamma=0.1`, `pool=random`, `reward=original` |
| Saturn | Hit | 10 | `sigma=256`, `execute_hallucinated_memory=false`, reward `geam` |
| Saturn | Lead | 15 | `sigma=512`, `execute_hallucinated_memory=true`, reward `geam` |
| Saturn | Spec | 11 | `sigma=512`, `execute_hallucinated_memory=false`, reward `geam` |
| REINVENT4 | Hit | — † | `sigma=128`, `batch_size=32`, `bucket_size=3000`, reward `geam` |
| REINVENT4 | Spec | — ‡ | `sigma=128`, `batch_size=32`, `bucket_size=3000`, reward `geam` |
| REINVENT4 | Lead | *pending* | validation sweep not yet run |

**† The REINVENT4 hit row is frozen on one supported axis out of three, and on 3 of the
paper's 10 seeds.** The seed shortfall was found on 2026-12-06: arXiv:2610.19011 section
2.1 fixes ten random seeds for hit tasks as part of the task definition, and the sweep ran
three (`reports/2026-12-04-arubani-port/07-validation-to-leaderboard.md`, "The hit sweep
ran three seeds where the paper fixes ten"). The 108 runs below are valid runs — they are
seeds 0–2 of the ten — but **this row is selected on a noisier statistic than the one the
leaderboard reports**, and may move when seeds 3–9 land. Selected
2026-12-05 over all three hit validation targets — `parp1` (`500294`+`500310`), `fa7`
(`500367`), `5ht1b` (`500382`): 12 combinations × 3 targets × 3 seeds = **108 runs**,
budget 3000, every run with exactly 3000 history rows.

The protocol selects on the mean over validation tasks, and on that mean the grid is
flat: best 10.79 %, worst 9.89 %, a 0.90-point spread inside a 1.38-point seed sd. But
that comparison is *unpaired*, and the design is strongly paired — on `5ht1b` every
combination scores ~26–27 % at seed 0 and ~19–21 % at seed 2, so nearly all of that sd is
a block effect common to all twelve. A **randomized complete block ANOVA on log hit
rate** (9 blocks = 3 targets × 3 seeds, 12 treatments) removes it, and the block term is
indeed overwhelming: SS 105.35 against 0.79 residual.

With the block removed, one axis has support:

| axis | F | p | effect |
|---|---|---|---|
| `sigma` | 0.30 | 0.741 | 1.004× — null |
| **`batch_size`** | **4.73** | **0.032** | **1.041× for 32 over 64** |
| `bucket_size` | 0.68 | 0.411 | 1.015× — null |

No interaction approached significance. **Read `batch_size` as weak:** p = 0.032 is
nominal across seven effects and would not survive a Bonferroni correction (0.0071). It
is acted on because the direction was predicted in advance — `reinvent4/hit/hparams.yaml`
names batch size "the sharpest knob under a tight budget", since a smaller batch buys
more gradient steps per oracle call — and because 32 costs nothing to choose. A 4 %
relative gain is not a result worth reporting on its own.

`sigma` and `bucket_size` are therefore frozen on *absence* of evidence, at the shipped
config's own values: `sigma=128` is REINVENT4's default, and `bucket_size=3000` equals
the budget, so the Murcko bucket can never fill and the diversity filter is inert by
construction — which is why a null on it is safe to act on. `reinvent4/tests/
test_frozen_hit_config.py` pins all three and fails if the configs and this table drift
apart, as they already did once.

The single-target parp1 analysis (one-way ANOVA F = 0.81, p = 0.63) is superseded by the
blocked analysis above; it is kept in
`reports/2026-12-04-arubani-port/06-phase1-hit-sweep-results.md` as the record of what
one target could and could not show.

**‡ The REINVENT4 spec row was inherited from hit, not validated.** Its own grid — the
same three axes — was deliberately not run: it costs 27–60 full-machine hours, more than
the entire test programme, to sweep axes of which only one measured at all on hit, and
that one at 1.041×. This is a
cost decision taken on 2026-12-05 with that evidence in hand, and it means **spec's
optimum is unmeasured**: if it differs from hit's, we would not know. Stated here so no
reader takes the spec row for a sweep result.


Untuned knobs stay at each method’s default config.

## Grid → exp index

Decode any `exp-N` with the product order below. First listed axis varies slowest.

The order is `itertools.product` over the axes in the YAML's own key order, flattened by
`runner_common.extract_hparam_combinations`. **Never read a configuration off a directory
name** — a sharded sweep writes shard-local `exp-N` directories, so `shard-9-11/exp-0` is
global combination 9, not 0. Every run has the authoritative values in the `config.json`
the runner writes beside its `history.csv`; this table is for reading reports, not for
deciding what ran.

### hit — `reinvent4/hit/hparams.yaml`, 12 combinations

`exp = 4*sigma_i + 2*batch_i + bucket_i`

| exp | sigma | batch_size | bucket_size |
|---|---|---|---|
| 0 | 128 | 32 | 25 |
| 1 | 128 | 32 | 3000 | **← frozen (see the hit/spec rows above)** |
| 2 | 128 | 64 | 25 |
| 3 | 128 | 64 | 3000 |
| 4 | 256 | 32 | 25 |
| 5 | 256 | 32 | 3000 |
| 6 | 256 | 64 | 25 |
| 7 | 256 | 64 | 3000 |
| 8 | 512 | 32 | 25 |
| 9 | 512 | 32 | 3000 |
| 10 | 512 | 64 | 25 |
| 11 | 512 | 64 | 3000 |

Note that the frozen configuration is **`exp-1`**, not `exp-0`. Reports written before
2026-12-05 call `exp-0` "the nominal best"; that was the per-target argmax on parp1 alone,
at `bucket_size: 25`, and it was superseded by the blocked ANOVA over all three validation
targets.

### lead — `reinvent4/lead/hparams.yaml`, 48 combinations

`exp = 24*sigma_i + 12*batch_i + 6*dist_i + 2*temp_i + bucket_i`

| axis | values | stride |
|---|---|---|
| `learning_strategy.sigma` | 128, 512 | 24 |
| `parameters.batch_size` | 32, 64 | 12 |
| `parameters.distance_threshold` | 100, 99999 | 6 |
| `parameters.temperature` | 0.8, 1.0, 1.2 | 2 |
| `diversity_filter.bucket_size` | 25, 1000 | 1 |

Worked examples, being the combinations actually screened:

| exp | sigma | batch | dist | temp | bucket | what it is |
|---|---|---|---|---|---|---|
| 0 | 128 | 32 | 100 | 0.8 | 25 | most duplication-prone corner; jobs `500401`, `500416` |
| 1 | 128 | 32 | 100 | 0.8 | 1000 | `exp-0` with the Murcko filter made inert; job `500428` |
| 11 | 128 | 32 | 99999 | 1.2 | 1000 | most diverse corner at this sigma/batch; job `500428` |

`sim_thr` is **not** in this table and is not a grid axis: it selects the prior
(`.m2m_high` at ≥ 0.5, `.m2m_medium` below) and therefore changes the task. Report per
tier; never tune over it.
