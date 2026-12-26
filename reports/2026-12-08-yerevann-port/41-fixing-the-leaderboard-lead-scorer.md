# Fixing the leaderboard's lead scorer

**Machine:** `yerevann-cluster`. **Status:** done — 2026-12-26. The fix is in and tested.
It uncovered one thing that needs a decision; see "What it exposed".

## What was wrong

`paper_tables.py` is the only file that produces a REINVENT4 leaderboard row. It scored
lead through `analyze_lead_screen.score_run`, whose default `floor="hit"` applies the
**per-target hit docking floor** — `parp1` 10.00, `fa7` 8.50, `5ht1b` 8.7845 — on top of
QED, SA and similarity.

The 2026-12-21 metric change removed that floor at the user's instruction, because 13 of
the 15 lead seeds sit **below** their own target's floor: the old rule asked every run to
beat a bar its own starting molecule fails, then reported the starting molecule when it
could not. `paper_tables.py` had not followed the change.

Job **504826** measured what that cost (`40-both-lead-rules-504826.txt`):

| root | old rule (emitted) | current rule | runs differing |
|---|---|---|---|
| RNN `436089` | 8.8111 | **8.8481** | 3 of 27 |
| RNN `442598` | 8.8111 | 8.8333 | 2 of 27 |
| **Mol2Mol `463967`** | **9.5000** | **9.7704** | **7 of 27** |

`parp1` [2] lost about 1.5 kcal/mol on all three Mol2Mol seeds, its 9.8 / 9.7 / 9.5
reported as the seed's 8.2.

## The change

`reinvent4/tools/paper_tables.py`:

1. **Lead is scored by `score_lead_qedsa.score_run_qedsa`**, the current rule.
2. **`attribution_{validation,test}`** replaces the two-element fallback count: every run
   is now `earned` / `seed_win` / `no_improve`, which partition the runs. `fallback_*`
   is kept under its old name and old meaning (`[no_improve, runs]`) so a reader
   comparing against an earlier `rows.json` finds the field rather than a gap.
3. **`paper_rule_test`** reports the SUPERSEDED rule beside the current one. The rows in
   `benchmark/paper_figure_rows.json` were transcribed from the paper and produced with
   the floor in, so that is the only number comparable with them. It is reported and
   **never selected on** — nothing argmaxes it and it is absent from `paper_rows`.
4. **A row may cover one family.** A category with no roots at all is now absent from the
   output instead of refused, so `REINVENT4-Mol2Mol` can be a lead-only row. A category
   whose grid is *incomplete* is still a refusal — that distinction is the point.
5. The printed output gained a **LEAD ATTRIBUTION** block, with the zero-earned banner.

`reinvent4/slurm/paper_tables.slurm` gained `METHOD`, `ROW`, `LEAD_TEST_DIR` and
`LEAD_SWEEP_PREFIX`, so the same launcher emits either row. **The default `METHOD` is now
`REINVENT4-RNN`**, per the 2026-12-26 two-row decision.

## Tests

Five new tests in `reinvent4/tests/test_paper_tables.py` (15 → 20 → 22 in that file):

| Test | What it pins |
|---|---|
| `test_the_lead_cell_is_scored_without_the_hit_docking_floor` | a molecule beating its seed but not the hit floor is REPORTED, and the superseded rule still floors it |
| `test_the_lead_attribution_counts_partition_the_runs` | one run of each kind gives `(1, 1, 1, 3)` |
| `test_a_seed_redocking_above_its_reference_is_not_counted_as_earned` | the failure the attribution exists for |
| `test_the_emitted_row_carries_the_attribution_and_the_superseded_rule` | both fields present; no `paper_rule` column leaks into `paper_rows` |
| `test_the_two_lead_scorers_agree_on_the_score` | `score_run_qedsa` == `score_run(floor="seed")` over five cases — **this closes the open item** that job 471684's one-off comparison left |

The fixtures derive the bracket from `lead_seed_ds("parp1", 2)` and
`HIT_DOCKING_THRESHOLDS["parp1"]` rather than restating a threshold, and assert the
premise (seed below floor) so the test fails loudly if that stops being true.

**Job 504876:** `test_paper_tables.py` **22 of 22 passed**. Full suite **435 passed,
1 skipped, 2 failed, 4 errors**:

- The 2 failures are the long-standing pre-existing ones (`saturn/run_saturn_hit.slurm:30`;
  hardcoded seed lists). Unchanged.
- The 4 errors are **not from this change and not from this workstream**:
  `genetic_chemllama/oracles/oracle.py:12` does `from logging_ import logger` and
  `logging_` is not importable, so `test_similarity_handles_bad_fingerprints.py` cannot
  import `genetic_chemllama.oracles.property_computers`. That file is modified in the
  working tree by the `genetic_chemllama` workstream, which this session has not touched.

Verbatim in `41-scorer-tests-504876.txt`.

## What it exposed

Re-emitting the RNN row (job **504889**) was **REFUSED**, and the refusal is correct:

```
lead: the test runs were made at [(512, 8, 1000)], which the validation grid does not
select (it selects [[512, 64, 1000]], mean 6.7500).
```

**Why this is new.** Under the old rule all 24 lead arms were *bit-identical* at
6.716666…, because every validation run fell back to its seed and every arm therefore
reported the same set of seed scores. Job 446754's output records `n_tied: 24` of
`n_configs: 24`. A 24-way tie contains the frozen arm, so the Section 3.3 check passed
**vacuously**.

Under the current rule the tie breaks:

| rank | arm | mean | earned | seed-win |
|---|---|---|---|---|
| 1 | `512 / 64 / 1000` | **6.750 ± 1.169** | 0 | 4 |
| 2 | `512 / 8 / 1000` (frozen, and what `436089` ran) | 6.739 ± 1.154 | 0 | 4 |

**The gap is 0.011 against a per-run sd of 1.169.** Both arms have `earned 0` and the
same seed-win count; they differ only in the *magnitude* of the oracle's noise on the
seed re-docks. So the tie is broken by docking noise, not by the model — and the
protocol nonetheless now points at an arm no test run was ever made at.

Neither RNN lead Phase 2 tree is at the argmax: `436089` is `512/8/1000` and `442598` is
`128/32/1000`.

Verbatim in `41-row-refused-504889.txt`.

## The decision this forces

Two defensible answers, and it is the user's call:

1. **Run the 27 RNN lead test runs at `512/64/1000`.** Job 436089 cost **1.2 GPU-hours**
   over 5 array tasks, so this is about the same. It makes the row protocol-correct with
   no argument attached. It will not change the conclusion — the cell will still read
   roughly 8.8 with `earned 0`.
2. **Leave the frozen arm and do not emit a Figure 3 lead cell for the RNN**, recording
   that the current rule's argmax is a 0.011 selection over a 1.169 sd and that
   re-running at it would be chasing noise.

Option 1 is recommended: 1.2 GPU-hours removes an asterisk, and refusing to follow the
protocol because we dislike the selection is the kind of deviation that is hard to
defend later. The noise caveat is reported either way.

## Decided: option 1, and submitted

**2026-12-26, the user chose to re-run.** Three files moved with the frozen row, because
the row the protocol selects has changed and the repo's rule is that
`reinvent4/configs/lead_reinvent.json` IS the frozen lead row's configuration:

| File | Change |
|---|---|
| `reinvent4/configs/lead_reinvent.json` | `batch_size` 8 -> **64** (sigma 512 and bucket 1000 unchanged) |
| `BEST_HPARAMS.md` | the REINVENT4 Lead (RNN) row becomes exp **11**, `sigma=512 batch_size=64 bucket_size=1000`; the § footnote gains a dated amendment rather than a rewrite |
| `reinvent4/slurm/phase2_lead_reinvent.slurm` | `LEAD_BATCH` default 8 -> 64, the refusal text, the walltime note, and a dated amendment to the header |

The § footnote's amendment says the two things that must travel with the row: the
selection is made on 0.011 against a per-run sd of 1.169 and both arms have `earned 0`,
so it is a choice between two noise draws; and it **contradicts the old secondary
diagnostic**, which favoured `batch_size=8` on similarity drift. That diagnostic is not
retracted -- it was only ever consulted because the headline metric was degenerate, and
it no longer is.

Job **504911** re-ran the full suite after the config change: **435 passed, 1 skipped,
2 failed, 4 errors** -- identical to before the change, so nothing moved. It also printed
the config as it now stands: sigma 512, batch_size 64, bucket_size 1000, prior
`.reinvent`.

**Job 504915 submitted** -- `--array=0-4`, partition `research`, 27 runs at budget 1000,
`PHASE2_LEAD_CONFIG_FROZEN=1`, output root `phase2/lead_reinvent-504915`. **PENDING** at
submission behind 93 queued jobs with 20 running. Not yet verified; the row cannot be
re-emitted until it lands and `p2_verify` confirms 27 runs at budget.

**Prediction, recorded before the result.** The cell should land near 8.8 with
`earned 0`. `batch_size=64` gives ~16 gradient steps per run against `batch_size=8`'s
~125, and the validation grid says the difference between them is 0.011; the RNN fails
on similarity, which neither batch size touches. If the new cell differs from 8.848 by
more than the ~0.7 per-run sd of the test split, something other than the configuration
changed and it needs explaining before it is reported.

## What is not settled

- **The Mol2Mol row still cannot be emitted**, for the same Section 3.3 reason plus a
  larger one: its arm selection over the repaired grid has not been recomputed. The
  launcher now carries the exact invocation, documented as refusing until the re-rank
  runs.
- **`analyze_lead_screen.score_run` is unchanged** and still defaults to the hit floor.
  Six other tools call it; most pass `floor` explicitly. `score_lead_phase2.py` does not,
  and would report the superseded number. Not touched here, because those tools are not
  the leaderboard and some deliberately report the old rule.

## The result — jobs 504915 and 505342

**Job 504915 COMPLETED**, all five shards, 2026-12-26. Wall-clock 9:18 / 9:15 / 9:18 /
24:15 / 20:03 — about **1.2 GPU-hours** in total, as predicted from job 436089.

**Verified, not assumed** (job 505342, part 1):

| Check | Result |
|---|---|
| histories | **27** |
| row counts | `{1000: 27}` — every run spent its budget, none over |
| configs seen | `{(512, 64, 1000, '.reinvent'): 27}` — one config, the new frozen row |
| tasks x seeds | 9 tasks, 3 seeds each |
| matches `LEAD_TEST_TASKS` | **True** |

**The row emitted without a refusal** (job 505342, part 2). The Section 3.3 check now
passes on its merits rather than vacuously: selected `sigma=512 batch_size=64
bucket_size=1000`, validation mean **6.7500**, which is the tree that was run.

### REINVENT4-RNN, lead

| | |
|---|---|
| **current rule (no docking floor)** | **8.8370** |
| superseded rule (floor in) | 8.8111 |
| earned / seed-win / no-improve, test | **0 / 4 / 23** |
| earned / seed-win / no-improve, validation (432 runs) | **0 / 36 / 396** |

`rows.json` at `/mnt/weka/gsimonyan/results/paper-tables/505342/`. Verbatim output in
`41-rnn-row-505342.txt`.

### The prediction held, and it held in the direction that matters

The prediction recorded before the run was "near 8.8 with `earned 0`", with anything
beyond the test split's ~0.7 per-run sd needing an explanation. The cell is **8.8370**
with **`earned 0`** on all 27 runs. No explanation needed.

**The re-run moved the cell by −0.011.** The old tree `436089` (`512/8/1000`) scored
8.8481 under the same rule; the protocol-correct tree scores 8.8370. So the arm that won
the validation grid by 0.011 **lost** on the test split by 0.011.

That is the clearest possible demonstration that the selection was made on noise, and it
is worth stating in the paper exactly that way. It does not undo the re-run: the row is
now the configuration the protocol selects, which is what was wrong before. It does mean
the 0.011 should never be presented as a finding about `batch_size`.

### What the row actually measures

`earned 0` on all 27 test runs and all 432 validation runs. **No reported score came from
a molecule the RNN generated.** Seven of the nine test tasks report their seed's docking
score with sd 0.000 across three seeds; only `jak2` [0] and [1] move at all (sd 0.100 and
0.153), and that movement is oracle noise on re-docking the seed, not optimisation.

The REINVENT4-RNN lead row is a measurement that the de novo RNN cannot satisfy a
similarity-0.60 constraint, not a measurement of its lead optimisation. That claim is
unchanged by this re-run — it is now simply attached to the right configuration.
