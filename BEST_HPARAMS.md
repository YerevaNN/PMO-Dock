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

**† The REINVENT4 hit row is frozen on one supported axis out of three.** Selected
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
