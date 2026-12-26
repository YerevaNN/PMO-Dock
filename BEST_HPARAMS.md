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
| REINVENT4 | Spec | 1 ‡ | `sigma=128`, `batch_size=32`, `bucket_size=3000`, reward `geam` |
| REINVENT4 | Lead | 11 § | `sigma=512`, `batch_size=64`, `bucket_size=1000`, reward `geam`, generator **Reinvent (RNN)** |
| REINVENT4 | Lead | 1 ¶ | `sigma=512`, `batch_size=32`, `distance_threshold=99999`, `temperature=1.0`, `bucket_size=1000`, reward `geam`, generator **Mol2Mol** |

**† The REINVENT4 hit row is frozen on *absence* of evidence on all three axes.**
No axis of the hit grid measurably moves the hit rate. Selected 2026-12-09 from the
completed validation sweep: 12 combinations x 3 targets (`parp1` `426193`, `fa7` `426194`,
`5ht1b` `426195`) x **seeds 0-9** = **360 runs**, budget 3000, every run with exactly 3000
history rows. Analysed as job `428498`; see
`reports/2026-12-08-yerevann-port/07-hit-sweep-at-ten-seeds.md`.

The protocol selects on the mean over validation tasks, and on that mean the grid is flat.
A **randomized complete block ANOVA on log hit rate** (30 blocks = 3 targets x 10 seeds,
12 treatments, 360 runs) removes the target-and-seed effect, which is overwhelming:
SS 376.86 against 2.88 residual. With the block removed, **nothing clears p = 0.05**:

| axis | F | p | effect |
|---|---|---|---|
| `sigma` | 0.48 | 0.618 | 1.011× — null |
| `batch_size` | 3.49 | 0.0625 | 1.019× for 64 over 32 — not significant |
| `bucket_size` | 0.93 | 0.336 | 1.010× — null |

No interaction approached significance. The per-target argmaxes disagree on every axis
(parp1 `512/32/3000`, fa7 `128/64/25`, 5ht1b `128/32/3000`), and on each target separately
the best-worst gap is smaller than twice the within-combination seed noise.

**All three values are therefore frozen at the shipped config's own defaults**, not at a
measured optimum: `sigma=128` is REINVENT4's default; `bucket_size=3000` equals the budget,
so the Murcko bucket can never fill and the diversity filter is inert by construction;
`batch_size=32` is retained because there is no evidence to move it and churning a
leaderboard-gating config costs more than it buys. `reinvent4/tests/
test_frozen_hit_config.py` pins all three and fails if the configs and this table drift
apart, as they already did once.

**Retracted 2026-12-09: the `batch_size` = 32 selection.** The 3-seed arubani sweep
(`500294`+`500310`, `500367`, `500382` — 108 runs) found `batch_size` the one axis with
support, F = 4.73, p = 0.032, worth 1.041× **for 32 over 64**. It was acted on because the
direction had been predicted in advance — `reinvent4/hit/hparams.yaml` names batch size
"the key knob under a tight budget", since a smaller batch buys more gradient steps per
oracle call — and because 32 cost nothing to choose. At ten seeds that effect **reversed
sign** (1.019× for 64 over 32) while losing significance. The a-priori prediction was the
safeguard against selecting on noise, and it is what failed; the earlier caveat that
p = 0.032 would not survive a Bonferroni correction across seven effects (0.0071) was
correct. 32 is kept, but it is no longer claimed to be better than 64 — the two are
indistinguishable.

The superseded 3-seed analyses are kept as the record of what less data could and could
not show: the single-target parp1 one-way ANOVA (F = 0.81, p = 0.63) in
`reports/2026-12-04-arubani-port/06-phase1-hit-sweep-results.md`, and the 9-block
analysis in `reports/2026-12-04-arubani-port/07-validation-to-leaderboard.md`.

**‡ The REINVENT4 spec row was inherited from hit, not validated.** Its own grid — the
same three axes — was deliberately not run: it costs 27–60 full-machine hours, more than
the entire test programme, to sweep axes of which only one measured at all on hit, and
that one at 1.041×. This was a
cost decision taken on 2026-12-05 with that evidence in hand, and it means **spec's
optimum is unmeasured**: if it differs from hit's, we would not know. Stated here so no
reader takes the spec row for a sweep result.

**Updated 2026-12-09.** The cost argument is now stronger and the inheritance weaker.
Stronger, because the axis that justified sweeping anything at all — `batch_size` at
1.041× — did not survive ten seeds, so a spec grid over these three axes would be
expected to return nothing. Weaker, because spec no longer inherits a *selection* from
hit; it inherits a *default*. The values are unchanged and the conclusion is unchanged,
but the reason the spec row holds these numbers is now "nothing has been measured
anywhere on these axes", not "hit measured one and spec borrowed it".

**Superseded 2026-12-10 — the spec grid was run, and the row is now measured.** Jobs
`429068` (`6nzp_7uyt`) and `429069` (`6nzp_5ut5`), 12 combinations x 2 antitargets x 3
seeds = 72 runs at budget 3000, all COMPLETED; analysed by job `435095`
(`reinvent4/tools/anova_sweep.py`, randomized complete block design on the top-10 margin,
6 blocks). **No axis is significant at 0.05** — `sigma` p=0.835, `batch_size` p=0.431,
`bucket_size` p=0.590, and no interaction below p=0.138. The grid's argmax is
`sigma=128, batch_size=32, bucket_size=3000` — **the frozen row itself**, so the switch
rule decided 2026-12-09 fires no change. The gap to the second-best combination is
0.0167 kcal/mol against a 95 % least-significant difference of 0.2390, so the winner is
not distinguishable from its runner-up and the argmax agreeing with the frozen row is
not itself evidence. The claim above therefore changes from **"spec's optimum is
unmeasured"** to **"spec's optimum is measured and flat"**: the values are unchanged, but
they are now a sweep result over these three axes rather than an inherited default. See
`reports/2026-12-08-yerevann-port/09-spec-hyperparameter-grid.md`.


**§ The REINVENT4 lead row was selected on a SECONDARY diagnostic, because the headline
metric could not distinguish any of the twelve combinations.** Read this before citing the
lead row for anything.

The validation grid ran in full: job `435534`, `lead/rnn_hparams.yaml`, 12 combinations x
6 validation tasks x 3 seeds = 216 runs x 1000 calls, every history complete, analysed by
job `436064`. The result is a **measured null**:

* **0 of 215,856 generated molecules cleared the delta = 0.6 similarity floor.** Not a
  small number -- zero.
* All 216 runs therefore fell back to the seed's own docking score, and every one of the
  twelve combinations reports *exactly* the same lead score, 6.717 +/- 1.136. The argmax
  over that table is the index of a tie.

So nothing was selected on the leaderboard metric, and `select_lead_config.py` refuses to
pretend otherwise. The values above come from the only axis that discriminated at all --
the mean similarity the agent reached, and its drift between the first and last 50
molecules of a run, which is monotone in `batch_size` across all three `sigma` levels:

| `batch_size` | mean drift over 3 sigmas | best single molecule |
|---|---|---|
| 8 | **+0.016** | 0.500 |
| 16 | +0.006 | 0.539 |
| 32 | +0.004 | 0.474 |
| 64 | +0.001 | 0.557 |

That is the predicted direction -- smaller batches buy gradient steps at a fixed budget --
but the magnitude is roughly 30x too small: ~0.016 of movement per run against the ~0.49
still needed to reach 0.6 from a mean of ~0.113.

**What this row therefore means.** The lead test number will be 100 % fallback: every task
will report its own seed molecule's docking score, measuring nothing about the generator.
The row records which configuration was run, not a configuration that was shown to be
better, and `sigma=128, batch_size=32` would be expected to give the identical number.
See `reports/2026-12-08-yerevann-port/13-lead-rnn-validation-grid.md`.

**Updated 2026-12-10 — the grid was completed to 24 combinations and the row is
unchanged.** The missing `bucket_size = 25` half (job `436257`) was run and pooled with
`435534` by job `436591`: **432 runs, 432 fallbacks, 1 of 431,712 molecules above
delta = 0.6** (and it produced no passer). All 24 combinations still report 6.717 +/-
1.136. `bucket_size = 25` wins on drift in 5 of 12 arm pairs, loses in 4 and ties in 3 --
a coin flip -- so the row keeps `bucket_size = 1000`, which is what the test run
(job `436089`) used. The only axis that moves anything across all 432 runs remains
`batch_size`, monotone at +0.0168 / +0.0065 / +0.0047 / +0.0010 for 8 / 16 / 32 / 64.

**Updated 2026-12-10 (second) — the row is now selected by an F test, not by eye.** Job
`436625` ran the same blocked factorial ANOVA hit and spec were selected with, over all
432 runs (18 blocks = 6 validation tasks x 3 seeds, 24 treatments). It cannot run on the
leaderboard score, which is a per-block constant with zero variance, so it runs on **mean
Tanimoto to the lead**, the constraint that actually binds. **`batch_size` F=132.83 and
`sigma` F=24.96, both p < 0.0001**, both monotone, argmax `sigma=512, batch_size=8` --
the row above. **`bucket_size` is not significant (F=0.10, p=0.754)** and the argmax's
0.0010 preference for 25 sits under the 95 % LSD of 0.0011, so 1000 stands. Significance
is not importance: the whole `batch_size` effect is 0.0044 of Tanimoto against the ~0.49
needed to reach the 0.6 floor.

**Updated 2026-12-10 (third) — decided: the row stands and the test tasks are NOT
re-run.** The validation grid was re-scored under the metric restated by the user that
day -- the seed's own docking score as the floor, and a strict "higher than" comparison
for the fallback (jobs `439033`, `439034`). It produced the same table: **432/432
fallback, all 24 combinations at 6.717 +/- 1.136**, under both the seed floor and the
benchmark's. The user was asked whether to re-run the test phase at `bucket_size = 25`,
the 24-combination argmax, and chose to keep the existing leaderboard number. The reason
the question was closeable: 25 and 1000 are identical on both significant axes and
indistinguishable on the third, so a re-run is predicted to return **8.811** again, by
27/27 fallback, as `436089` did. See
`reports/2026-12-08-yerevann-port/16-lead-validation-metric.md`.



**AMENDED 2026-12-26: the row is now `batch_size=64`, exp index 11, and the reason the
secondary diagnostic was needed has gone away.** Everything above describes the grid
under the SUPERSEDED lead rule, which applied the per-target hit docking floor. That rule
forced every validation run to fall back, which is why all twelve combinations tied
*exactly* and why a secondary diagnostic had to break the tie.

The 2026-12-21 metric change removed the floor. Rescored under the current rule (job
488956), the 24-arm grid no longer ties: it spreads 6.717 to 6.750, and its argmax over
all six validation tasks is **`sigma=512`, `batch_size=64`, `bucket_size=1000`**. The
protocol selects on the headline metric, so that is the row.

**Two things must be said whenever this row is cited.**

1. **The selection is made on noise.** First to second is 0.011 -- `512/64/1000` at
   6.750 +- 1.169 against `512/8/1000` at 6.739 +- 1.154 -- against a per-run standard
   deviation of 1.169. Both arms have `earned = 0` and four seed-wins each; they differ
   only in how far the oracle's noise moved the seed re-docks. The grid still cannot
   select a configuration in any meaningful sense; it merely no longer ties to the last
   bit, and the Section 3.3 check in `paper_tables.py` is not satisfied by "close
   enough".
2. **The new selection contradicts the old secondary diagnostic**, which favoured
   `batch_size=8` on similarity drift. That diagnostic is not retracted -- the drift
   table above still stands -- but it was only ever consulted because the headline
   metric was degenerate, and it no longer is.

The earlier row, `sigma=512 / batch_size=8`, is what job `436089` ran; that tree keeps
its own `config.json` and remains a valid measurement of a configuration nobody now
selects. See `reports/2026-12-08-yerevann-port/41-fixing-the-leaderboard-lead-scorer.md`.
**¶ The REINVENT4 lead Mol2Mol row, frozen 2026-12-19.** This is a SECOND lead row, not a
replacement for § above: that one is the Reinvent RNN generator, which is a measured null
on this task (432 runs, 432 fallbacks, 1 of 431,712 molecules above delta = 0.6). Mol2Mol
generates near the seed by construction and does clear the similarity floor, so it is the
generator that can produce a lead number at all.

**Updated 2026-12-21: this IS the leaderboard lead row.** Under the lead metric as it now
stands the RNN is still a null -- 8.848 and 8.833 on the two Phase 2 variants, with 24 of
27 and 25 of 27 runs failing to improve on their seed, and the only molecules clearing
the filter being the seed itself resampled (job `471656`). Mol2Mol scores **9.770** on the
same 9 held-out tasks. Dropping the docking floor did not rescue the RNN, because the RNN
never failed on the floor -- it failed on similarity.

Selected from the complete 48-combination grid: `reinvent4/lead/hparams.yaml`, jobs
`453185` + `461750` + `461916`, 48 combinations x 6 validation tasks x 3 seeds =
**864 runs** at budget 1000, scored by job `463949`.

**Read all four of these before citing this row.**

1. **The scoring rule IS the lead metric, as of 2026-12-21.** Job `463949` filters on QED
   [0.60, 1.00], SA [1.00, 4.00] and similarity >= 0.60, and takes top-1 docking with the
   seed's score as a floor. The per-target hit docking floor is absent because the user
   removed it from the lead task that day. When this row was frozen the rule was still an
   alternative, which is what the rest of this note was written against; selection and
   reporting now agree, so the row was chosen under the metric it is reported under.
   Two further facts, both measured after the freeze: the `geam` reward every lead run
   optimised (`comp_pmodock.py:401`) never contained a docking floor either, so the runs
   were already optimising what is now measured and none needs rerunning; and
   `analyze_lead_screen.score_run(floor="seed")` computes the same number, agreeing on all
   81 Phase 2 runs (job `471684`). Under the superseded rule (job `462971`) 53 % of runs
   report their seed's score and the metric separates nothing; this rule brings that to
   10 %. The choice of rule was the
   user's, on 2026-12-19.
2. **Seventeen of the 48 arms tie with this one** at one standard error of the
   difference. Its centred mean is +0.550 +- 1.031 over 18 runs, SE 0.243. The row
   records a configuration consistent with the data, not one shown to be better than the
   other sixteen.
3. **The ranking is not robust to the scoring rule.** Scored without the similarity
   constraint (job `463926`) arms move a mean of 12.6 places of 48, and this arm's
   `bucket_size` flips: that table's winner is the same row with `bucket_size=25`.
4. **`sigma=512` is chosen on feasibility, not score.** With similarity in the filter
   `sigma` is null (marginal gap 0.012). It is pinned because at `sigma=128` /
   `batch_size=32` the budget fails in 59.7 % of runs; at `sigma=512` / `batch_size=32`
   it fails in 3.2 %. `temperature=1.0` is the one axis-level claim that survives both
   scoring rules (best under each, with 0.8 worst under each).
   `distance_threshold` is null under both and is set to 99999 only because the top arm
   has it.

See `reports/2026-12-08-yerevann-port/28-the-complete-grid.md` and `29-`.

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
