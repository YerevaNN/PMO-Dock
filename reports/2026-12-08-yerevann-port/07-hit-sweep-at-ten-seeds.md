# The hit sweep at ten seeds: the grid is flat, and `batch_size` did not replicate

**Machine:** `yerevann-cluster` (see `reports/MACHINES.md`). Partition `research` for the
sweep, `research_cpu` for the analysis.

**Status:** analysed 2026-12-09. The numbers below are verified on job `428498`. The
decision they force — what `BEST_HPARAMS.md` should say now — is **not taken**; see
"What this means for the frozen row".

## What was run

| | |
|---|---|
| Sweep jobs | `426193` (parp1), `426194` (fa7), `426195` (5ht1b) — 12 array shards each, all COMPLETED |
| Grid | `reinvent4/hit/hparams.yaml`, 12 combinations: `sigma` ∈ {128, 256, 512} × `batch_size` ∈ {32, 64} × `bucket_size` ∈ {25, 3000} |
| Seeds | **0–9**, the ten that arXiv:2610.19011 §2.1 fixes |
| Budget | 3000 oracle calls per run |
| Runs | 12 × 3 × 10 = **360**, every one with exactly 3000 history rows |
| Results | `/mnt/weka/$USER/results/sweeps/hit-4261{93,94,95}/shard-N-N/reinvent4/hit/2026-12-08-hparam/` |
| Analysis | job `428498`, `reinvent4/slurm/analyze_hit_sweep.slurm 426193 426194 426195` |
| Log | `/mnt/weka/$USER/results/slurm_logs/rv4_analyze_hit/428498.out` |

This supersedes the arubani sweep (`500294`+`500310`, `500367`, `500382` — 108 runs,
seeds 0–2) that `BEST_HPARAMS.md`'s REINVENT4 hit row is frozen on. That row carried its
own warning: *"this row is selected on a noisier statistic than the one the leaderboard
reports, and may move when seeds 3–9 land."* They have landed.

**Why the previous analysis job was not enough.** `426368` (`rv4_analyze_hit`) ran at
12:56:28 on 2026-12-08; the last sweep shard, `426195_11`, finished at 17:29:07. It
scored a partial tree, and the `report.html` figures built from it are stale. It was not
wrong — `analyze_hit_sweep.slurm` excludes shards whose `history.csv` is short, so it
reported honestly on what existed — it simply saw a fraction of the data.

## Result: no axis has support

Blocked factorial ANOVA on log hit rate, 30 blocks (3 targets × 10 seeds) × 12
treatments, 360 runs:

| source | df | SS | MS | F | p |
|---|---|---|---|---|---|
| block (target × seed) | 29 | 376.8616 | 12.9952 | | |
| `sigma` | 2 | 0.0087 | 0.0044 | 0.48 | 0.6179 |
| `batch_size` | 1 | 0.0315 | 0.0315 | 3.49 | **0.0625** |
| `bucket_size` | 1 | 0.0084 | 0.0084 | 0.93 | 0.3362 |
| `sigma` × `batch_size` | 2 | 0.0006 | 0.0003 | 0.03 | 0.9658 |
| `sigma` × `bucket_size` | 2 | 0.0121 | 0.0061 | 0.67 | 0.5121 |
| `batch_size` × `bucket_size` | 1 | 0.0003 | 0.0003 | 0.03 | 0.8592 |
| three-way | 2 | 0.0002 | 0.0001 | 0.01 | 0.9887 |
| residual | 319 | 2.8804 | 0.0090 | | |

**Nothing clears 0.05.** The block term is again overwhelming (SS 376.86 against 2.88
residual), which is the design working as intended: the target-and-seed effect is two
orders of magnitude larger than anything the grid does.

Effect sizes, geometric mean ratio with blocks removed:

| axis | levels | ratio |
|---|---|---|
| `sigma` | 128: 6.735 % · 256: 6.669 % · 512: 6.662 % | 1.011× |
| `batch_size` | 32: 6.627 % · **64: 6.752 %** | 1.019× |
| `bucket_size` | 25: 6.657 % · 3000: 6.721 % | 1.010× |

## The finding that matters: `batch_size` reversed

This is the part that is not just "more of the same".

| | 3 seeds (108 runs) | 10 seeds (360 runs) |
|---|---|---|
| F | 4.73 | 3.49 |
| p | **0.032** | **0.0625** |
| winner | **`batch_size` = 32** | **`batch_size` = 64** |
| effect | 1.041× for 32 over 64 | 1.019× for 64 over 32 |

The effect did not merely weaken. **It changed sign**, and it did so while losing
significance. At 3 seeds, 32 looked 4.1 % better than 64; at 10 seeds, 64 looks 1.9 %
better than 32, and neither claim is statistically distinguishable from zero.

This retires the one piece of evidence the frozen row rested on. `BEST_HPARAMS.md`
records the reasoning explicitly:

> It is acted on because the direction was predicted in advance — `reinvent4/hit/hparams.yaml`
> names batch size "the sharpest knob under a tight budget", since a smaller batch buys
> more gradient steps per oracle call — and because 32 costs nothing to choose.

The a-priori prediction was the safeguard against selecting on noise, and it is the thing
that failed. A predicted direction that reverses when the sample triples was not evidence
of a mechanism; it was a coin that landed the way we guessed. Note that the earlier
analysis already said p = 0.032 would not survive a Bonferroni correction across seven
effects (0.0071) — that caveat was correct and is now vindicated.

## Per-target argmaxes disagree, which is what a flat grid looks like

| target | best combination | best % | worst % | spread | mean within-combination seed sd |
|---|---|---|---|---|---|
| parp1 | `sigma=512 batch=32 bucket=3000` | 6.77 | 6.19 | 0.58 | 0.55 |
| fa7 | `sigma=128 batch=64 bucket=25` | 2.14 | 1.84 | 0.30 | 0.27 |
| 5ht1b | `sigma=128 batch=32 bucket=3000` | 24.62 | 23.71 | 0.90 | 4.04 |

Three targets, three different winners, no two sharing a single axis setting. On every
target `analyze_sweep.py` reports the same verdict in its own words: *"The best-worst gap
is smaller than twice the within-combination noise. On this evidence no configuration is
distinguishable from another."*

At 3 seeds that verdict was arguably underpowered — which is exactly why
`anova_hit_sweep.py` exists, and its module docstring says so: *"An axis can be real and
still fail it."* At 10 seeds the blocked test, which is the powered one, agrees with it.
That is a much stronger null than the unpaired comparison alone.

## What this means for the frozen row

The honest summary is: **REINVENT4's hit grid does not move the hit rate on any of its
three axes, and the benchmark's own seed-to-seed variation dwarfs all of them.**

That leaves three ways to write the row, and the choice is a judgement call, not a
reading of the data:

1. **Keep `sigma=128, batch_size=32, bucket_size=3000`, rewrite the justification.** No
   config churn, `test_frozen_hit_config.py` keeps passing unchanged, and the values stay
   at REINVENT4's own defaults for `sigma` and at an inert diversity filter for
   `bucket_size`. The honesty cost is that the table must stop claiming weak evidence for
   32 and say plainly that all three axes are frozen on absence of evidence.
2. **Switch to `batch_size=64`.** Follows the new point estimate. **Rejected on its
   face:** chasing a p = 0.0625 effect that has already flipped once is precisely the
   failure mode that produced this situation. It would also mean editing
   `reinvent4/configs/{hit,spec}.json` and the test, for 1.9 % of a quantity whose seed sd
   on 5ht1b is 4 points.
3. **Re-open the grid on other axes.** The three swept axes are exhausted. Whether
   anything else in REINVENT4 moves hit rate is untested, and a new grid costs what the
   last one cost.

**Decided 2026-12-09: option 1.** The values are unchanged —
`sigma=128, batch_size=32, bucket_size=3000` — and the justification is rewritten. Four
files now say the same thing:

| File | What changed |
|---|---|
| `BEST_HPARAMS.md` | † footnote replaced: the 10-seed ANOVA table, "frozen on absence of evidence on all three axes", and an explicit **retraction** of the `batch_size` = 32 selection |
| `BEST_HPARAMS.md` | ‡ footnote extended: spec now inherits a *default*, not a selection |
| `reinvent4/tests/test_frozen_hit_config.py` | module docstring rewritten; `FROZEN` untouched, so the test still pins the same three values |
| `reinvent4/hit/hparams.yaml` | dated OUTCOME note under the `batch_size` rationale recording that the predicted direction reversed |

The point of the retraction is that 32 is now kept for a *different reason* than it was
chosen for. It was chosen because it looked 4.1 % better; it is kept because nothing
distinguishes it from 64 and churning a leaderboard-gating config has a cost. The
distinction matters to anyone who later reads the table and wonders whether 32 was
measured.

**Spec inherits this.** The REINVENT4 spec row was copied from hit, not swept — a cost
decision recorded in `test_frozen_hit_config.py` and `BEST_HPARAMS.md`. Its justification
was always "hit's selection, transplanted"; now hit has no selection to transplant, only a
default. The spec row's footnote needs the same correction, and spec's optimum remains
unmeasured.

## Why no test caught the stale analysis

Nothing was broken, so nothing failed. `analyze_hit_sweep.slurm` filters incomplete
shards by row count and prints the ones it used — the mechanism designed for exactly this
— so job `426368` produced a correct analysis of 12 complete shards that happened to be a
small fraction of the eventual 36. The gap is procedural, not technical: **no artefact
records which sweep jobs an analysis covered**, so a reader of `report.html` cannot tell
that it predates two thirds of the data. A `provenance.json` beside the analysis output,
naming the sweep job ids and the shard count, would make the staleness visible. Not
implemented.

## Open items

- [x] **Frozen hit row decided 2026-12-09: option 1**, values unchanged, justification
      rewritten across the four files tabled above. `FROZEN` needed no edit.
- [x] **`report.html` regenerated 2026-12-09.** Figures 1–3 and §4 are now built from all 360
      runs by `reinvent4/tools/render_hit_figures.py` (job `428505`, submitted through
      `reinvent4/slurm/render_hit_figures.slurm`), which also writes the `provenance.json`
      copied beside the page as `figure-provenance.json`. §5's lead material was updated with
      426560's second failure, §6's coverage threat retired, and §7's conclusions rewritten.
      The page's SS table was checked against job `428498`'s independent implementation and
      agrees to four decimal places.
- [ ] Phase 2 hit (`reinvent4/slurm/phase2_hit.slurm`) has never been submitted — no job of
      that name exists in `sacct` back to 2026-11-01. It stays gated until the row above is settled.
- [ ] Consider writing a `provenance.json` beside each analysis output (see above).
