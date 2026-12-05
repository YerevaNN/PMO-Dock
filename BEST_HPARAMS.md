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
| REINVENT4 | Hit | 0 † | `sigma=128`, `batch_size=32`, `bucket_size=25`, reward `geam` |
| REINVENT4 | Spec | — ‡ | `sigma=128`, `batch_size=32`, `bucket_size=25`, reward `geam` |
| REINVENT4 | Lead | *pending* | validation sweep not yet run |

**† The REINVENT4 hit row is an arbitrary pick from an undifferentiated grid, not a
selection.** The validation sweep (12 combinations × 3 seeds, parp1, budget 3000, jobs
`500294` + `500310`) found **no configuration distinguishable from any other**: one-way
ANOVA F = 0.81, p = 0.63, and no individual axis significant (σ p=0.79, batch p=0.12,
bucket p=0.52). `exp-0` is the nominal best at 6.98 % against an overall 6.40 % ± 0.56,
inside the noise. Any of the twelve would have been as defensible. Full result and the
ANOVA in `reports/2026-12-04-arubani-port/06-phase1-hit-sweep-results.md`.

**‡ The REINVENT4 spec row was inherited from hit, not validated.** Its own grid — the
same three axes — was deliberately not run: it costs 27–60 full-machine hours, more than
the entire test programme, to sweep axes that had just measured flat on hit. This is a
cost decision taken on 2026-12-05 with that evidence in hand, and it means **spec's
optimum is unmeasured**: if it differs from hit's, we would not know. Stated here so no
reader takes the spec row for a sweep result.


Untuned knobs stay at each method’s default config.

## Grid → exp index

Decode any `exp-N` with the product order below. First listed axis varies slowest.
