# Frozen hyperparameters

The configuration each method is evaluated at, per task family. These are the values the
test leaderboard was produced with. The YAML and JSON files under each method directory
are convenience copies; **if a config file disagrees with this table, the table is
correct**.

Every value was selected on validation tasks only. Test scores take no part in any
selection — `reinvent4/tools/paper_tables.py` enforces this and refuses a test tree whose
`config.json` is not the configuration the validation grid chose.

## Frozen values

| Algorithm | Task | exp | Hyperparameters |
|---|---|---|---|
| ChemLlama | Hit | 6 | `pool_size=10`, `num_prompts=50`, `num_similars=3` |
| ChemLlama | Lead | 7 | `pool_size=10`, `num_prompts=50`, `num_similars=4` |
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
| REINVENT4 | Hit | 1 | `sigma=128`, `batch_size=32`, `bucket_size=3000`, reward `geam` |
| REINVENT4 | Spec | 1 | `sigma=128`, `batch_size=32`, `bucket_size=3000`, reward `geam` |
| REINVENT4 | Lead | 11 | `sigma=512`, `batch_size=64`, `bucket_size=1000`, reward `geam` |

Hyperparameters not listed stay at each method's own default.

## What the REINVENT4 selections rest on

All three REINVENT4 grids are statistically flat. The rows below record which
configuration was run, not one shown to be better than its alternatives. Stated here so
that no reader takes a frozen value for a measured optimum.

**Hit — no axis moves the hit rate.** Validation sweep of 12 combinations × 3 targets ×
10 seeds = 360 runs at budget 3000. A randomised complete block ANOVA on log hit rate (30
blocks, 12 treatments) removes the target and seed effect, which is overwhelming — SS
376.86 against 2.88 residual. With the block removed nothing clears p = 0.05:

| axis | F | p | effect |
|---|---|---|---|
| `sigma` | 0.48 | 0.618 | 1.011× — null |
| `batch_size` | 3.49 | 0.0625 | 1.019× for 64 over 32 — not significant |
| `bucket_size` | 0.93 | 0.336 | 1.010× — null |

No interaction approached significance, and the per-target argmaxes disagree on every
axis. The values are therefore the shipped config's own defaults: `sigma=128` is
REINVENT4's default, and `bucket_size=3000` equals the budget, so the Murcko bucket can
never fill and the diversity filter is inert by construction.

An earlier 3-seed sweep did find `batch_size` significant (p = 0.032) in the direction
predicted in advance — a smaller batch buys more gradient steps at a fixed budget. At ten
seeds that effect reversed sign and lost significance. The prediction was the safeguard
against selecting on noise, and it is the safeguard that failed.

**Spec — measured, and flat.** Its own grid was run: 12 combinations × 2 antitargets × 3
seeds = 72 runs at budget 3000, analysed as a blocked design on the top-10 margin. No
axis is significant (`sigma` p = 0.835, `batch_size` p = 0.431, `bucket_size` p = 0.590),
and no interaction falls below p = 0.138. The grid's argmax is the frozen row itself, but
the gap to second place is 0.0167 kcal/mol against a 95 % least-significant difference of
0.2390, so that agreement is not evidence.

**Lead — the selection is made on noise, and the column that would show otherwise reads
zero.** The 24-arm validation grid spreads 6.717 to 6.750. First to second is **0.011**
(`512/64/1000` at 6.750 ± 1.169 against `512/8/1000` at 6.739 ± 1.154) against a per-run
standard deviation of 1.169.

Both arms have **`earned = 0`**: not one run reported a score from a molecule the model
generated. A lead run holds its own starting molecule in inception's replay memory and
resamples it, and the docking oracle is not deterministic, so a re-dock of the seed can
land above its stored reference and register as an improvement. Every recorded
improvement on this grid was exactly that. The protocol selects on the headline metric,
so `512/64/1000` is the row; it is not a configuration shown to be better.

## Reading `exp-N`

`exp-N` is an index into `itertools.product` over the axes **in the YAML's own key
order**, first axis varying slowest, flattened by
`runner_common.extract_hparam_combinations`.

**Never read a configuration off a directory name.** A sharded sweep writes shard-local
`exp-N` directories, so `shard-9-11/exp-0` is global combination 9, not 0. Every run
records its real values in the `config.json` the runner writes beside its `history.csv`.
This section is for reading reports, not for deciding what ran.

### hit and spec — 12 combinations

Both use `sigma: [128, 256, 512]`, `batch_size: [32, 64]`, `bucket_size: [25, 3000]`, so
`exp = 4·sigma_i + 2·batch_i + bucket_i`.

| exp | sigma | batch_size | bucket_size |
|---|---|---|---|
| 0 | 128 | 32 | 25 |
| **1** | **128** | **32** | **3000** |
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

Row 1 is the frozen hit and spec configuration.

### lead — 12 combinations per bucket size

`reinvent4/lead/rnn_hparams.yaml` sweeps `sigma: [128, 256, 512]` against
`batch_size: [8, 16, 32, 64]` at `bucket_size=1000`, so `exp = 4·sigma_i + batch_i`.
`rnn_hparams_bucket.yaml` is the same 12 combinations at `bucket_size=25`; together they
are the full 24.

| exp | sigma | batch_size | | exp | sigma | batch_size |
|---|---|---|---|---|---|---|
| 0 | 128 | 8 | | 6 | 256 | 32 |
| 1 | 128 | 16 | | 7 | 256 | 64 |
| 2 | 128 | 32 | | 8 | 512 | 8 |
| 3 | 128 | 64 | | 9 | 512 | 16 |
| 4 | 256 | 8 | | 10 | 512 | 32 |
| 5 | 256 | 16 | | **11** | **512** | **64** |

Row 11 is the frozen lead configuration. The lead grid extends `batch_size` below the
hit and spec range because at a budget of 1000 the batch size *is* the gradient-step
count: 1000/64 is about 16 steps, 1000/8 about 125.

`sim_thr` is not a hyperparameter and is not swept. It defines the task, not the
configuration.
