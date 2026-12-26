# The lead RNN validation grid: making the lead family run at all

**Machine:** `yerevann-cluster`. **Status:** done — 2026-12-10. Validation → selection (ANOVA) → test complete; the result is a measured null.

## Goal

Put lead on the same validation → test footing as hit and spec, using the **Reinvent
RNN** — the same de-novo model that produces the hit and spec leaderboard rows — as the
user directed on 2026-12-09. Before this file there was no lead validation grid for
either generator, so "validation → test" had nothing to select from.

## What was actually there, and what it was not

`12-` established the starting position; it is repeated here in one line because every
decision below follows from it. The three existing lead result trees (`426164`, `426165`,
`426560`) are the **warm-up mechanism screen**, all Mol2Mol, mostly failed. The only RNN
lead evidence is a 1-config, 1-seed, 3-task pilot (`427588`), re-derived independently as
job `432679`: 2997 molecules, best Tanimoto-to-lead **0.300** against a threshold of
**0.6**, zero passers, and a mean that does not move between the first 50 molecules
(0.114) and the last 50 (0.113).

## The blocker nobody had named: 3 of 6 validation tasks could not start

The pilot ran three validation tasks, not six. That was not a sampling decision — **the
other three could not start.**

`--generator reinvent` is de novo, so the lead reaches the model only through
`inception`'s experience-replay memory. REINVENT4 tokenizes every inception SMILES
against the prior's vocabulary and **raises** when a token is missing
(`inception.py:129` — it does not skip the entry). The `.reinvent` prior has a 34-token
vocabulary with no stereocentre tokens and only `[N+] [N-] [O-] [S+] [n+] [nH]` for
charge.

Measured by `reinvent4/tools/lead_vocab_feasibility.py`, **job `435135`**:

| Split | Tokenizes as-is | After stereo-stripping |
|---|---|---|
| validation (6 tasks) | 3/6 | **4/6** |
| test, held out (9 tasks) | 7/9 | **8/9** |

| Task | Verdict | Missing | Tanimoto after stereo-strip | after neutralising |
|---|---|---|---|---|
| `parp1` 0 | OK | — | — | — |
| `parp1` 1 | OK | — | — | — |
| `fa7` 0 | OK | — | — | — |
| `fa7` 1 | REFUSED | `[C@H]` | **1.0000** | 1.0000 |
| `5ht1b` 0 | REFUSED | `[C@]`, `[N@H+]` | 1.0000 | **0.8472** |
| `5ht1b` 1 | REFUSED | `[NH2+]` | 1.0000 | **0.6571** |
| `parp1` 2 *(test)* | REFUSED | `/` | **1.0000** | 1.0000 |
| `5ht1b` 2 *(test)* | REFUSED | `[C@H]`, `[NH+]` | 1.0000 | **0.7931** |

This also **partly retracts `06-`'s vocabulary argument**, which concluded the RNN was
disqualified on vocabulary grounds and never checked the held-out split. The test split —
the one the leaderboard row actually comes from — is 7/9 as-is and 8/9 after a free
repair. The vocabulary is not the blocker. The similarity gap is.

## The rule implemented, and the two alternatives rejected

`reinvent4/inception_seed.py`, in order:

1. **As-is** when the lead tokenizes.
2. **Stereo-stripped** when that is enough. This is *free*, and the word is exact: the
   reward's similarity is `GetMorganFingerprintAsBitVect(mol, 2, 2048)`
   (`comp_pmodock.py:188`) with RDKit's default `useChirality=False`, so stereochemistry
   sets no bit. Job `435135` measured `Tanimoto(real, stereo-stripped) = 1.0000` for
   every refused lead in both splits. By the benchmark's own metric the stripped molecule
   **is** the lead.
3. **Omitted** when only neutralising would do it. The run proceeds without inception and
   the lead reaches the agent through the reward alone.

**Rejected: neutralise anyway.** Formal charge changes Morgan invariants, so this is not
free — 0.8472, 0.7931 and 0.6571 for the three charged leads. Seeding the memory with a
0.657-similar molecule trains the agent toward something the benchmark does not score as
the lead, while the run still reports itself as seeded. That is a silent metric
corruption, which is worse than no seed.

**Rejected: let it crash.** This is the status quo and the reason 2 of 6 validation tasks
and 1 of 9 test tasks have no number at all. A missing row is not the conservative
choice: it removes exactly the tasks the RNN finds hardest and biases the lead row
*upward*.

Every run writes `inception_seed.json` beside its config recording the lead, the
disposition, the missing tokens and what was actually seeded, so no later analysis can
assume a run was seeded when it was not.

## The grid

`reinvent4/lead/rnn_hparams.yaml` — 3 × 4 = **12 combinations**, deliberately the same
size as the spec grid, so the cost is a known quantity: 12 × 6 validation tasks × 3 seeds
= 216 runs × 1000 calls = **216,000 calls**, exactly what the spec grid spent.

| Axis | Levels | Why |
|---|---|---|
| `sigma` | 128, 256, 512 | The same three levels hit and spec swept, so lead is selected over the same space. Measured flat on both (hit job `428498`; spec job `435095`, p = 0.835). |
| `batch_size` | **8, 16,** 32, 64 | See below. |

**`batch_size` is the deviation, and it is recorded as one.** Hit and spec swept [32, 64].
At lead's budget of 1000 the batch size *is* the gradient-step count: 1000/64 ≈ 16 steps,
1000/8 ≈ 125. The pilot's diagnosis is that ~31 steps is not enough signal to pull a
de-novo RNN into a similarity basin, and step count is the only axis in this grid that
addresses it. The sanctioned corner (32, 64) stays inside the grid, so if it wins, the
deviation cost two extra levels and changed no conclusion.

**Dropped: `bucket_size`.** Frozen at 1000, which makes the `IdenticalMurckoScaffold`
filter inert. It measured flat on spec (p = 0.590) and on hit, and the argument that made
it interesting for Mol2Mol does not transfer — that argument is that Mol2Mol analogues
*share* the seed's Murcko scaffold so a bucket of 25 fills at once, whereas the RNN is de
novo and its scaffolds vary freely. Including it would have made this a 24-combination,
432,000-call grid — twice the spec grid — to re-measure something already measured flat
twice.

## Launcher: one script, not a fork

`lead_sweep_array.slurm` gained a `GENERATOR` variable rather than being copied. The split
guard it carries is safety-critical — the lead split is **by (target, start molecule)
pair**, which is the easiest thing in this benchmark to get wrong — and a second copy
would be free to drift.

Two new guards, because the failure they prevent is silent rather than loud:

- **`GENERATOR` must be one of the three known generators.**
- **Generator and grid must be a sanctioned pairing.** The RNN against `lead/hparams.yaml`
  would sweep `temperature` and `distance_threshold`, both inert for an RNN, at 6× the
  cost — and it would not fail. It would produce a full, plausible, meaningless table.

The sweep tree is now `lead-<generator>-<jobid>`. Without the generator in the name an RNN
sweep and a Mol2Mol sweep differ only by job id, and any tool globbing `lead-*` would pool
two different algorithms into one table. `analyze_lead_screen.slurm` resolves both the old
and the new shape, and now fails loudly on a job id that names no tree.

## Tests

`reinvent4/tests/test_lead_rnn_grid.py`, 15 tests, all passing (job `435261`; the two
`saturn` failures in that run are pre-existing and unrelated):

- the grid never acquires Mol2Mol's inert axes, and its index order is the one its own
  comment table claims — the launcher's `--array` indices are read off that table by hand;
- `batch_size` still reaches below the hit/spec range *and* still contains it;
- the inception rule strips stereo, never neutralises, and omits rather than
  half-repairing a lead that is both charged and stereo-rich;
- Morgan(2, 2048) really is chirality-blind — the claim that makes step 2 free, and one
  that a future RDKit or a change to `comp_pmodock.py` could quietly break;
- the launcher's generator/grid guard, **extracted from the launcher rather than copied**,
  so the test cannot pass against a guard that has since changed.

**One of these tests failed first and was right to.** The guard tests originally executed
the launcher itself. For a *sanctioned* pairing the launcher proceeds past the guard and
starts a real docking oracle — on whatever node the test lands on — and the test then
died on its own timeout. Extracting the guard fixed both the failure and the hazard.

---

## Results — the validation grid is a measured null

**Job `435534`**, `lead/rnn_hparams.yaml`, 12 combinations × 6 validation tasks × 3 seeds
= **216 runs × 1000 calls**. All 12 shards COMPLETED in 21–28 min each; **all 216
histories complete at exactly 1000 calls**, so no run was truncated. Peak RSS 26.8 GiB
against 48 G reserved. Analysed by job **`436064`** (`select_lead_config.py`).

### The screen first

**Job `435270`** ran grid index 2 (`sigma=128, batch_size=32` — the frozen hit/spec row
and the pilot's corner), all 6 validation tasks, all 3 seeds: **18 successful, 0 failed.**
That is the first time the two `5ht1b` validation tasks have ever run, and it is what the
inception rule was written for. Each run's `inception_seed.json` records what happened —
`as-is` for `parp1` 0/1 and `fa7` 0, `stereo-stripped` for `fa7` 1, `omitted` for both
`5ht1b` tasks — and the two omitted runs' configs contain no `inception` key at all.

The screen also repriced the grid: **0.0782 s/call** at 18 workers on 64 CPUs, against the
0.1826 s/call the hit sweep measured at 9 workers on 32. The 12-combination grid cost
**~27 min per shard**, not the ~10 h the pre-screen estimate implied.

### The headline metric cannot select, and the tool says so

| | |
|---|---|
| Runs | 216 |
| Short (budget unspent) | 0 |
| **Fell back to the seed's own score** | **216 / 216** |
| **Molecules clearing δ = 0.6** | **0 of 215,856** |
| Lead score, every combination | **6.717 ± 1.136** |
| H-passers per run, every combination | 0.00 |

Every one of the twelve combinations reports *the same number*, because every run reported
its seed molecule. `select_lead_config.py` refuses to name a winner: an argmax over that
table is the index of a tie.

### The similarity table, which does discriminate

Lead molecule excluded (see the correction below), 17,988 molecules per combination:

| `sigma` | `batch` | best | mean | n ≥ 0.4 | first 50 | last 50 | drift |
|---|---|---|---|---|---|---|---|
| 128 | 8 | 0.500 | 0.113 | 6 | 0.106 | 0.116 | **+0.010** |
| 128 | 16 | 0.451 | 0.112 | 3 | 0.110 | 0.112 | +0.002 |
| 128 | 32 | 0.426 | 0.111 | 1 | 0.108 | 0.114 | +0.005 |
| 128 | 64 | 0.513 | 0.111 | 3 | 0.111 | 0.112 | +0.001 |
| 256 | 8 | 0.500 | 0.115 | 4 | 0.106 | 0.124 | **+0.017** |
| 256 | 16 | 0.539 | 0.113 | 3 | 0.110 | 0.117 | +0.008 |
| 256 | 32 | 0.426 | 0.112 | 1 | 0.108 | 0.112 | +0.003 |
| 256 | 64 | 0.500 | 0.111 | 4 | 0.111 | 0.113 | +0.002 |
| 512 | 8 | 0.500 | **0.117** | 4 | 0.106 | **0.127** | **+0.021** |
| 512 | 16 | 0.474 | 0.113 | 4 | 0.110 | 0.119 | +0.009 |
| 512 | 32 | 0.474 | 0.112 | 3 | 0.108 | 0.112 | +0.004 |
| 512 | 64 | **0.557** | 0.111 | 4 | 0.111 | 0.112 | +0.001 |

**The `batch_size` hypothesis is confirmed in direction and refuted in magnitude.** Drift
averaged over the three `sigma` levels is monotone: **+0.016** at batch 8, +0.006 at 16,
+0.004 at 32, **+0.001** at 64. Smaller batches do buy gradient steps and the agent does
move. It moves about 0.016 per run, against the ~0.49 it would need to climb from a mean
of 0.113 to the 0.6 floor — short by a factor of roughly 30.

That is a much more useful negative than the pilot's. The pilot said "it does not move at
all" (0.114 → 0.113 at batch 32, which this grid reproduces as +0.005). The grid says it
*does* move, in the predicted direction, at a rate that would need ~30× the budget.

### A correction made before these numbers were reported

The first analysis (job `436060`) printed `best 1.000` and `n ≥ 0.6 = 12` for every
combination. Twelve of eighteen runs per arm — and twelve is exactly the number of runs
that **have** inception. The "passers" were the lead molecule itself, resampled out of
inception's replay memory and re-scored at similarity 1.0.

The exclusion was matching raw SMILES strings; the history stores REINVENT's canonical
form. Fixed to compare canonical SMILES, and to treat the stereo-stripped form as the
lead too, since that is what a stripped run is seeded with. The corrected count is **0**.

Had this gone unnoticed it would have been the worst kind of error available here: it
appeared *only* in inception-seeded runs, so it would have read as a treatment effect of
inception seeding — the very mechanism this work added. Pinned by two tests in
`test_select_lead_config.py`.

## What was selected, and on what basis

`BEST_HPARAMS.md`'s REINVENT4 lead row is now **`sigma=512, batch_size=8,
bucket_size=1000`, generator Reinvent (RNN)**, with a **§ footnote** stating plainly that
it was chosen on a secondary diagnostic because the headline metric could not
discriminate. `sigma=128, batch_size=32` would be expected to give the identical
leaderboard number.

> **Confirmed, 2026-12-11.** The expectation in the sentence above was tested: job
> `442598` ran the nine held-out tasks at `sigma=128, batch_size=32, bucket_size=1000`
> and job `442620` scored it at **8.811**, 27/27 fallback, identical in every digit. The
> similarity diagnostic that picked the row also held out-of-sample — the frozen row
> leads on 9/9 test tasks by 0.0059, against 0.0053 predicted from the marginals below
> (job `442621`). See `20-`.

Test runs: **job `436089`**, `phase2_lead_reinvent.slurm --array=0-4`, the 9 held-out
(target, start molecule) pairs × 3 seeds = 27 runs × 1000 calls. The frozen-config gate is
deliberately still required: `PHASE2_LEAD_CONFIG_FROZEN=1` is now the acknowledgement that
a leaderboard number is being minted from a null validation result, rather than that no
configuration exists.

**The predicted outcome is 100 % fallback**, recorded here before the job lands.

## Results — the test phase

**Job `436089`**, `phase2_lead_reinvent.slurm --array=0-4`: the 9 held-out (target, start
molecule) pairs × 3 seeds = **27 runs × 1000 calls**. All 5 shards COMPLETED (11–20 min),
`p2_verify` PASS on every one, all 27 histories full at 1000. Scored by job **`436243`**
(`score_lead_phase2.py`).

| target | mol | runs | fallback | score | sd | H-pass/run | inception |
|---|---|---|---|---|---|---|---|
| `5ht1b` | 2 | 3 | 3 | 9.800 | 0.000 | 0.00 | **omitted** |
| `braf` | 0 | 3 | 3 | 9.300 | 0.000 | 0.00 | as-is |
| `braf` | 1 | 3 | 3 | 9.400 | 0.000 | 0.00 | as-is |
| `braf` | 2 | 3 | 3 | 9.800 | 0.000 | 0.00 | as-is |
| `fa7` | 2 | 3 | 3 | 8.500 | 0.000 | 0.00 | as-is |
| `jak2` | 0 | 3 | 3 | 7.700 | 0.000 | 0.00 | as-is |
| `jak2` | 1 | 3 | 3 | 8.000 | 0.000 | 0.00 | as-is |
| `jak2` | 2 | 3 | 3 | 8.600 | 0.000 | 0.00 | as-is |
| `parp1` | 2 | 3 | 3 | 8.200 | 0.000 | 0.00 | **stereo-stripped** |

**27 of 27 runs fell back.** The leaderboard number is **8.811** (sd across tasks 0.787),
and the within-task sd is exactly **0.000** everywhere — the signature of a pure fallback
table, because every run reports the same constant, its own seed molecule's docking
score. **8.811 is the mean docking score of the nine held-out lead molecules.** It
measures that the RNN never cleared the similarity floor on any held-out task. It is not
a measurement of lead optimisation and must not be compared with a method that did clear
the floor.

The prediction recorded before the job landed — 100 % fallback — held exactly.

The inception dispositions came out as the vocabulary check (job `435135`) said they
would: 21 runs `as-is`, 3 `stereo-stripped` (`parp1` mol 2), 3 `omitted` (`5ht1b` mol 2).

## The second half: `bucket_size = 25` (job `436257`)

Added on 2026-12-10 after the user pointed out that hit and spec both sweep
`[25, budget]` and lead's analogue, `[25, 1000]`, had been dropped. The two reasons I
gave for dropping it did not both survive:

* *"The Mol2Mol rationale — analogues share the seed's Murcko scaffold, so a bucket of
  25 fills at once — does not transfer to a de-novo model."* **Weak.** Hit is also de
  novo and sweeps the axis anyway, so "de novo" cannot be the reason.
* *"It would double the grid to 24 combinations / 432,000 calls."* **Expired.** That was
  written before the screen measured 0.0782 s/call. At that price the missing half is
  twelve shards and about an hour.

The honest reason was the self-imposed 12-combination budget, which the two extra
`batch_size` levels had already spent.

Job `436257`: 12 combinations × 6 validation tasks × 3 seeds = 216 runs, all COMPLETED,
all histories full. Pooled with `435534` by job `436591` into the full
**3 × 4 × 2 = 24-combination grid, 432 runs**.

`select_lead_config.arm_of` was extended to include `bucket_size` first. Without it the
two halves pool into the same twelve arms and the axis being measured disappears into the
average — the same class of mistake as grouping this grid by the mechanism screen's axes.

### The prediction recorded in advance was wrong

I wrote, before the runs: *"`bucket_size = 25` should be NEUTRAL or slightly WORSE for
lead... if that is right, freezing at 1000 was the favourable setting."* The reasoning was
that the diversity filter pushes the agent away from whatever scaffold it has found,
including the lead's.

It is not worse. If anything it is marginally better:

| | `bucket_size = 25` | `bucket_size = 1000` |
|---|---|---|
| mean drift over 12 arms | **+0.0076** | +0.0069 |
| molecules ≥ 0.4 (of 215,856 each) | **54** | 40 |
| molecules ≥ 0.6 | **1** | 0 |
| best single molecule | **0.657** | 0.557 |

**But this is not a bucket effect, and it should not be reported as one.** Arm by arm,
25 beats 1000 on drift in 5 of 12 pairs, loses in 4 and ties in 3 — a coin flip. The
`n ≥ 0.4` gap is 54 against 40 out of 215,856 molecules each, i.e. 0.025 % against
0.019 %: 14 molecules. The single sub-threshold passer at 0.657 (`sigma=512,
batch_size=32, bucket_size=25`) is one molecule out of 431,712 and still failed H on the
other constraints, so it produced no passer and no non-fallback run.

What the second half actually establishes is that **the frozen row does not change.**
Switching `bucket_size` on a 5–4–3 split would be precisely the noise-chasing the hit and
spec analyses each refused. `bucket_size = 1000` stays, which is what the test runs
(job `436089`) already used — so the validation → selection → test pipeline is closed on
the complete grid, and no test re-run is needed.

### The one clean effect in the whole grid, now on 432 runs

Pooling over both `sigma` and `bucket_size`, drift remains monotone in `batch_size`:

| `batch_size` | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| mean drift | **+0.0168** | +0.0065 | +0.0047 | **+0.0010** |

That is the only axis in 24 combinations that moves anything, it moves in the predicted
direction, and it is still ~30× too slow to matter.

### The headline metric on the full grid

**432 of 432 runs fell back. 1 of 431,712 molecules cleared δ = 0.6, and it produced no
passer.** All 24 combinations report 6.717 ± 1.136. The null is unchanged by doubling the
grid.

## The selection, made properly: a blocked ANOVA on all 432 runs (job `436625`)

Everything above selected the lead row by reading a monotone table by eye. Hit and spec
were each selected against an F test, and lead should be too — that was a real gap, and
`anova_sweep.py` now has a `lead` category to close it.

**What is analysed, and what is not.** The leaderboard score cannot be analysed at all:
every lead run falls back to its seed molecule's docking score, so the response is a
per-block constant with exactly zero within-block variance and the F statistics are 0/0.
That degeneracy is the result, not a reason to substitute a different headline. So the
ANOVA runs on **mean Tanimoto to the lead** — the constraint that actually binds — with
the lead molecule excluded. An axis significant here moved the agent *toward the lead*;
it did not improve the leaderboard number, because nothing did.

Randomized complete block design, **18 blocks** (6 validation tasks × 3 seeds),
**24 treatments**, **432 runs**:

| source | df | F | p | |
|---|---|---|---|---|
| block (task × seed) | 17 | | | |
| `sigma` | 2 | 24.96 | **< 0.0001** | significant |
| `batch_size` | 3 | **132.83** | **< 0.0001** | significant |
| `bucket_size` | 1 | 0.10 | 0.754 | — |
| `sigma` × `batch_size` | 6 | 8.31 | **< 0.0001** | significant |
| `sigma` × `bucket_size` | 2 | 0.90 | 0.406 | — |
| `batch_size` × `bucket_size` | 3 | 0.95 | 0.414 | — |
| three-way | 6 | 0.52 | 0.794 | — |
| residual | 391 | | | |

Effect sizes (blocks removed), both monotone in the predicted direction:

| axis | levels |
|---|---|
| `batch_size` | **8: 0.1154** · 16: 0.1127 · 32: 0.1116 · 64: 0.1110 |
| `sigma` | 128: 0.1119 · 256: 0.1127 · **512: 0.1134** |
| `bucket_size` | 25: 0.1127 · 1000: 0.1126 |

**This is the first measured selection in the lead family.** `batch_size` and `sigma`
both move the agent toward the lead at p < 0.0001, and the argmax is
`sigma=512, batch_size=8` — which is the frozen row. `bucket_size` is **not** significant
(p = 0.754), and the argmax's preference for 25 over 1000 is a gap of 0.0010 against a
95 % LSD of **0.0011**, so the two are not distinguishable. The row keeps
`bucket_size = 1000`, and the earlier refusal to switch it on a 5–4–3 coin flip is now
backed by an F test rather than a count.

**Significance is not importance, and the gap is the point.** The whole `batch_size`
effect is 0.1154 − 0.1110 = **0.0044** of Tanimoto. It reaches F = 132.83 because the
within-block variance is tiny, not because the effect is large. The agent needs to climb
from ~0.113 to 0.6, about **0.49**. So the axis is real, measured, monotone — and roughly
two orders of magnitude short of mattering. That is the honest shape of this result.

**A defect this run exposed.** The argmax block printed the lead gap as
"0.0010 kcal/mol of top-10 margin". The numbers were right and only the unit label was
wrong — inherited from the spec path — but that is exactly the kind of error that gets
copied into a report and then into a paper. Fixed, and pinned by a test.

## Conclusion

Lead now has the same validation → test pipeline as hit and spec, and every step of it is
measured:

1. **Validation**, 24 combinations × 6 tasks × 3 seeds = **432 runs** (jobs `435534`,
   `436257`).
2. **Selection**, by blocked ANOVA (job `436625`): `sigma=512, batch_size=8`, both axes
   significant at p < 0.0001; `bucket_size` not significant, left at 1000.
3. **Test**, the 9 held-out pairs × 3 seeds = **27 runs** (job `436089`), scored at
   **8.811** (job `436243`) — **27/27 fallback**.

The leaderboard answer is a **measured null**: the Reinvent RNN does not clear the lead
similarity constraint on any held-out task, and 8.811 is the mean docking score of the
nine held-out lead molecules rather than a generator result.

## Open items

- [ ] Decide how `5ht1b` mol 2 — the one held-out task that ran without inception — is
      reported. It is not the same experiment as a seeded task.
- [ ] The grid measures drift at a 1000-call budget only. Whether the ~0.0044-per-level
      `batch_size` effect compounds or saturates with budget is untested, and the "~30x
      more budget" figure assumes it compounds linearly, which it most likely does not.
- [ ] `anova_sweep.py`'s lead path is exercised by no differential test, unlike its hit
      path, which is pinned against `anova_hit_sweep.py`.
- [ ] `06-`'s recommendation (lead stays Mol2Mol, rows labelled by variant) is **not**
      settled by this work. This shows the RNN does not clear the lead constraint; it does
      not show Mol2Mol does, because no Mol2Mol lead validation grid has ever run.
- [ ] Nothing in this report is committed.
