# The lead validation metric, restated and re-scored — and why it cannot select

**Machine:** `yerevann-cluster`. **Status:** done — 2026-12-10.

## Goal

The user restated the lead evaluation metric on 2026-12-10 and asked for the whole
validation grid under it, plus the configuration it selects for the test tasks:

> For each run, take its CSV results file and find the molecule with the highest docking
> score, but at the same time satisfying all other property constraints, and check
> whether that value of docking score is **higher** than the seed molecule which it
> optimized with respect to. If it's not higher, fall back to the docking score of the
> seed molecule and report it. Otherwise report the top-1 docking score.

Two details in that wording differ from what `score_run` had been doing, and both were
implemented rather than glossed:

1. **"all *other* property constraints"** — the docking bar is the **seed's own score**,
   not the hit-derived per-target floor. That is `--floor seed`, added on 2026-12-09 and
   measured in `15-`.
2. **"higher than"** — a strict comparison. `score_run` tested `best < seed_ds`, so a tie
   counted as a win. The new `strict=True` tests `best <= seed_ds`, so a tie falls back.

## `strict`, and the property that makes it safe

`analyze_lead_screen.score_run` grew `strict: bool = False`. **It cannot move a reported
score.** When `best == seed_ds` both branches report `seed_ds`; only the fallback *count*
changes. That is what makes it safe to enable in a report that cites older numbers, and
it is pinned by `test_strict_changes_the_fallback_flag_but_never_the_score`.

It also closes the artefact of `15-` by a second, independent route. Under `--floor seed`
the lead sits in the passer set at exactly the floor — its docking score *is* the floor,
its self-similarity is 1.0 — and ties with itself, which the old loose comparison scored
as a successful optimisation (109 of 432 runs, job `437532`). `--exclude-lead` removes it
by recognising its SMILES; `--strict` removes it by arithmetic. **The two guards do not
share a failure mode**: a lead spelled in a canonical form `lead_forms` does not generate
would defeat the first and not the second. Four tests in `test_lead_seed_floor.py`.

## Results — the metric as stated

**Job `439033`**, `select_lead_config.slurm 435534 436257` with
`FLOOR=seed EXCLUDE_LEAD=1 STRICT=1`. Both halves of the grid pooled:
3 `sigma` × 4 `batch_size` × 2 `bucket_size` = **24 combinations × 6 validation tasks ×
3 seeds = 432 runs × 1000 calls**.

| | |
|---|---|
| Runs | 432 |
| Short (budget unspent) | 0 |
| **Fell back to the seed's score** | **432 / 432** |
| H-passers per run | 0.00, every combination |
| **Lead score, every combination** | **6.717 ± 1.136** |

All twenty-four rows are identical to three decimals, and identical to each other:

| `sigma` | `batch` | `bucket` | runs | fallback | lead score | sd |
|---|---|---|---|---|---|---|
| 128 / 256 / 512 | 8 / 16 / 32 / 64 | 25 / 1000 | 18 each | 18 / 18 | **6.717** | 1.136 |

**Job `439034`** ran the same pooling under the benchmark's own hit-derived floor
(`STRICT=1`, default floor) and produced **the same table**. Under either docking rule,
every run reports its seed.

### What 6.717 is made of

Pooled over all 24 combinations and 3 seeds, 72 runs per task:

| task | seed DS | runs | fallback | H-passers | mean score |
|---|---|---|---|---|---|
| `5ht1b` mol 0 | 4.500 | 72 | 72 | 0 | 4.500 |
| `5ht1b` mol 1 | 7.600 | 72 | 72 | 0 | 7.600 |
| `fa7` mol 0 | 6.400 | 72 | 72 | 0 | 6.400 |
| `fa7` mol 1 | 6.700 | 72 | 72 | 0 | 6.700 |
| `parp1` mol 0 | 7.300 | 72 | 72 | 0 | 7.300 |
| `parp1` mol 1 | 7.800 | 72 | 72 | 0 | 7.800 |
| **ALL** | | **432** | **432** | **0** | **6.717** |

Every task's mean equals its seed's docking score exactly and its within-task sd is
zero. **6.717 is the mean docking score of the six validation lead molecules**, read out
of `actives.csv`. It contains no information from the generator at all.

## Why: the constraint attribution

`reinvent4/tools/lead_near_misses.py` (new) answers the question the aggregate tables
cannot: *is this "nothing good was made" or "good things were made that missed H on one
axis"?* Those are different findings and both report `H-passers: 0`.

**Job `439035`**, 431,712 generated molecules, the lead itself excluded:

| constraints failed | molecules | share |
|---|---|---|
| 0 — satisfies H | **0** | 0.000 % |
| 1 | 28,610 | 6.627 % |
| 2 | 241,334 | 55.902 % |
| 3 | 143,890 | 33.330 % |
| 4 | 17,878 | 4.141 % |

| constraint | failed | sole reason for failing |
|---|---|---|
| QED ∈ [0.60, 1.00] | 198,666 (46.018 %) | **0** |
| SA ∈ [1.00, 4.00] | 35,836 (8.301 %) | **0** |
| docking ≥ hit floor | 348,247 (80.667 %) | **1** |
| **similarity ≥ 0.60** | **431,711 (100.000 %)** | **28,609 (6.627 %)** |

**Similarity failed for every molecule but one**, and it is the only constraint that is
ever the sole reason for failure at scale. QED and SA are never the sole reason. This
independently reproduces `14-`'s cascade (28,609 molecules pass QED + SA + docking and
none clears similarity) from a different tool and a different direction, and the two
agree to the molecule.

### The one molecule that cleared similarity

| sim | task | docking | QED | SA | also failed |
|---|---|---|---|---|---|
| **0.657** | `5ht1b` mol 1 | **7.500** | 0.736 | 1.817 | docking only |

One molecule in 431,712 cleared δ = 0.6. It is drug-like (QED 0.736), easy to make
(SA 1.817), and it failed **only** on docking — by 1.28 against the hit floor of 8.7845.

And under the user's rule, the one that matters: its target's seed, `5ht1b` mol 1, docks
at **7.600**. The molecule docks at **7.500**. **The entire 24-combination,
432,000-call grid came within 0.10 kcal/mol, once, of producing a single non-fallback
score.** Verified directly by job `439039`, which re-ran the attribution under
`--floor seed`: the molecule still appears with `docking_score` as its remaining failure,
i.e. 7.500 does not clear its own seed's 7.600.

That job also reproduces `15-`'s headline from a different direction. Swapping the hit
floor for the seed floor takes the molecules that fail **only** on similarity from 28,609
to **165,027** — a factor of **5.768**, against the 5.77x `15-` measured by counting
docking passers. More than a third of everything generated is drug-like, synthesisable
and docks better than the molecule it was asked to improve. **None of it is similar to
that molecule.**

## The answer to the selection question

**No configuration can be selected on this metric, under either docking rule.** All 24
report 6.717 by construction, because all 432 runs report their seed. An argmax over that
column is the index of a tie.

This is not a defect of the tool — `select_lead_config.py` detects the condition and
refuses rather than naming a winner. It is the measured result.

**If a configuration must be named anyway**, it is selected on the secondary diagnostic
(mean Tanimoto to the lead), and the row must be footnoted as such — which
`BEST_HPARAMS.md` already does with its **§**:

- ANOVA over the 432 runs, job `436625`: `batch_size` F = 132.83 (p < 0.0001),
  `sigma` F = 24.96 (p < 0.0001), `bucket_size` F = 0.10 (**p = 0.754, not significant**).
- Argmax: **`sigma=512, batch_size=8, bucket_size=25`**, mean Tanimoto 0.118, drift
  +0.023 over the run, the largest in the grid.
- Second: the same at `bucket_size=1000`. Gap 0.0010 against a 95 % LSD of 0.0011 — **the
  two are not distinguishable.**

The frozen row already used for the test phase (job `436089`) is
`sigma=512, batch_size=8, bucket_size=1000`: identical on both significant axes, and
indistinguishable on the one that is not significant. **Re-running the test tasks at
`bucket_size=25` would be expected to return the same leaderboard number, 8.811, and for
the same reason — 27/27 fallback.** No test re-run is warranted.

**Decided 2026-12-10: the test tasks are not re-run and the leaderboard row keeps
8.811.** The user was asked directly and chose to keep the existing number. Nothing about
the grid changes the row: `bucket_size` is the only axis on which the argmax and the
frozen row differ, it is not significant, and its 0.0010 preference sits under the 95 %
LSD of 0.0011.

## Open items

- [ ] The ~30× budget extrapolation (drift +0.016/run against the ~0.49 needed) is a
      linear read of a 1000-call trend and is untested.
- [ ] `exclude_lead` and `strict` both default to `False`. `15-` recommends flipping
      `exclude_lead`; `strict` is the cheaper flip, since it provably cannot move a score.
      Neither is decided.
- [ ] The near-miss attribution has no unit test; it is cross-checked against `14-`'s
      cascade only by agreement of two independent tools on the same tree.
