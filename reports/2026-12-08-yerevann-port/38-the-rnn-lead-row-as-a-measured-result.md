# The RNN lead row, reported as measured

**Machine:** `yerevann-cluster`. **Status:** done — 2026-12-24.

## The decision

`37-` established that the REINVENT RNN's lead numbers are its seeds' docking scores and
put two readings to the user: report it as a measured result, or mark the row
not-attempted. **The user chose "report as measured" on 2026-12-24.** This file is that
report, and the change that makes the number carry its own meaning wherever it is
printed.

## The result

> **A de-novo RNN cannot attempt the PMO-Dock lead task at similarity 0.60.** Over 432
> validation runs and 54 held-out runs, across 24 hyperparameter configurations, **not
> one reported score came from a molecule the model generated.** The RNN produces ~500
> molecules per 1000-call run that satisfy QED and SA; the similarity constraint removes
> all of them. The reported scores are the starting molecules', recovered from inception's
> replay memory.

Scored with `score_lead_qedsa.py` under the metric of 2026-12-21 — top-1 docking among
molecules passing QED [0.60, 1.00], SA [1.00, 4.00] and similarity >= 0.60, seed-score
fallback — job **488956**:

| root | runs | mean | **earned** | seed-win | no-improve | passers/run |
|---|---|---|---|---|---|---|
| validation grid, 24 arms | 432 | 6.717–6.750 | **0** | 36 | 396 | 0.3 |
| test `436089` (512/8/1000) | 27 | **8.848** | **0** | 3 | 24 | 0.3 |
| test `442598` (128/32/1000) | 27 | **8.833** | **0** | 2 | 25 | 0.2 |
| *control:* Mol2Mol test `463967` | 27 | 9.770 | **21** | 0 | 6 | 261.4 |

The Mol2Mol row is a **control, not a comparison**: it is there because `earned = 0` on
three independent RNN roots would be equally consistent with the new column being broken.
It reads 21, so it is not.

Two further signatures of the same fact, both in `38-rnn-as-measured-488956.txt`:

- **Per-task sd is exactly 0.000 on 7 of the 9 test tasks.** Three seeds, three identical
  numbers, because all three report the same seed molecule. The two exceptions are
  `jak2` [0] and [1] — the only two test tasks whose seed passes the filter, so the only
  two where re-dock noise can move the number.
- **The 24-arm validation grid spans 0.033** against a per-run sd of ~1.15. Every
  per-axis marginal is within ±0.004 of zero. There is nothing to select between, so the
  `20-` argmax and the never-run `512/64/1000` row are selections over noise.

## Why "measured" and not "failed"

The runs did what they were asked. They spent their budget — 432 of 432 validation runs
and 54 of 54 test runs are full-budget, with no truncation anywhere (contrast the
Mol2Mol grid's 21.2 %). The generator worked, the oracle worked, the reward was the one
specified. What the result says is about the **task definition meeting a de-novo model**:
the lead task asks for a molecule within Tanimoto 0.60 of a given seed, and an RNN
sampling from a general prior reaches a median best of 0.290 over 450 runs (job 487245).
This is a property of the pairing, measured over 486 budgeted runs at 24 configurations,
not a defect in any of them.

The grid was in fact designed to test the obvious remedy. `rnn_hparams.yaml` extended
`batch_size` **down** to 8 and 16 — below the sanctioned [32, 64] — precisely to buy
~125 gradient steps instead of ~16, on the hypothesis that step count was what kept the
RNN out of the similarity basin. The deviation is recorded in that file's header. It
bought nothing: the `batch_size` marginal spans 0.007.

## What changed in the code

`score_lead_qedsa.py` printed one count, `no-improve`. Its complement reads as "the model
found something better" and, for the RNN, never meant that: job 487250 attributed all 42
recorded improvements to the **seed re-docking above its own stored reference score**,
the oracle being non-deterministic (`27-`). A reader of the old table would have seen
`14/18 no-improve` and concluded that 4 runs improved.

The scorer now partitions every run three ways — `runs = earned + seed-win + no-improve`:

- **`earned`** — the reported score came from a molecule the generator produced, and it
  beat the seed. The only count that distinguishes measuring a model from measuring its
  starting material.
- **`seed-win`** — the run cleared the bar only because the seed itself was resampled and
  re-docked higher.
- **`no-improve`** — the fallback, as before.

When `earned` is zero over every run the table says so in three lines rather than leaving
it to be inferred from a column of zeros. `score_run_qedsa` returns a sixth field,
`winner_is_seed`, which is `None` on a fallback — not `False`, because `False` would
assert that a generated molecule won.

**Rejected:** threading the same attribution through `analyze_lead_screen.score_run`,
which `paper_tables.py` uses for the leaderboard. That function returns a 4-tuple
consumed in four places and implements the *old* rule; widening it is a larger change
than this result needs. Recorded as an open item instead — `paper_tables.py` already
reports per-task fallback counts and inception dispositions, so it is not currently
silent, but it cannot yet separate a seed-win from an earned one.

## Verification

| Job | What | Result |
|---|---|---|
| **488920** | full suite, `reinvent4/tests` + `benchmark/tests` | **423 passed**, 2 failed — both pre-existing (`saturn/run_saturn_hit.slurm:30`; hardcoded seed lists), neither touched here |
| **488939** | `test_score_lead_qedsa.py` verbose | **20 passed**, including the 5 new ones. Verbatim in `38-attribution-tests-488939.txt` |
| **488956** | the four roots rescored with the instrumented scorer | COMPLETED 11 s. Verbatim in `38-rnn-as-measured-488956.txt` |

The five new tests pin the distinction the column exists for: a generated win counts as
`earned`; a win by the seed does not; the three counts partition the runs; a seed-win is
never silently an improvement; a fallback attributes to nobody.

## What this does not settle

- **The similarity threshold of 0.4 is still untested for the RNN.** 69 of 450 runs
  reached 0.40 at least once, 23 reached 0.50 (job 487245). Whether the appendix F.3
  transfer setting makes the RNN measurable is **not run**.

  **Decided 2026-12-24 by the user: leave the row here — the 0.4 grid is not to be
  run.** This closes the work item, not the question. The benchmark's lead threshold is
  0.60 (`benchmark/splits.py`, `LEAD_SIM_THRESHOLD`), the row reported above is the row
  at 0.60, and nothing in this file depends on 0.4. What stays unanswered is whether the
  RNN's failure is specific to 0.60 or holds at any similarity constraint; the 69/450
  and 23/450 counts are the only evidence either way, and they are suggestive, not a
  measurement. Anyone re-opening this should re-read `37-` first: at 0.4 the de-novo
  prior would still be matching a seed it cannot spell in 150 of 450 runs.
- **`paper_tables.py` cannot yet separate a seed-win from an earned win** — see above.
- **The row's placement in the leaderboard is not decided here.** The number 8.848 is now
  accompanied, everywhere this scorer prints it, by `earned 0`. How the paper-figure row
  presents that alongside methods whose scores were earned is a presentation question
  this file does not answer.
