# The paper's Figures 2, 3 and 4, with a REINVENT4 row

**Machine:** `yerevann-cluster`. **Date:** 2026-12-14.
**Page:** `21-paper-figures.html` (rendered beside this file).
**Jobs:** 446669 (figure crops), 446722 / 446755 (tests), 446723 / 446754 (the tables).

## What was asked

Reproduce the three tables of arXiv:2610.19011 — Figure 2, Figure 3 and Figure 4 — with
REINVENT4 added as a fifth row. The four published rows are other people's numbers and
had to be transcribed; the REINVENT4 row had to be *computed*, and computed under each
figure's own hyperparameter-selection rule rather than filled in with whichever number
was nearest to hand.

## The three rules are three different questions

This is the part that is easy to get wrong silently, because all three figures have the
same shape and the same columns.

| Figure | Split | How the configuration is chosen |
|---|---|---|
| 2 | validation | for task *t*, the configuration maximising the mean over the **other** validation tasks in *t*'s category |
| 3 | **test** | one configuration per category, maximising the mean over **all** validation tasks in the category, applied to every test task |
| 4 | validation | for task *t*, the configuration maximising ***t*'s own** score |

Figures 2 and 4 differ only in which tasks choose the configuration. Implement one where
the other belongs and every cell still looks plausible, so
`reinvent4/tests/test_paper_tables.py` builds a grid in which the two rules **must**
disagree — a hit grid where configuration A wins `parp1` and configuration B wins the
other two — and asserts that `parp1`'s Figure 2 cell comes from B and its Figure 4 cell
from A.

On this project's grids the rules do visibly separate. `Hit 5ht1b`'s Figure 2 cell is
taken at `sigma=512, batch_size=32`, because `parp1` and `fa7` prefer that row, while its
own argmax (Figure 4) is `sigma=128, batch_size=32`. Both spec cells move too.

## The one claim that is not arithmetic

Everything above is means and argmaxes over numbers `score_phase2.score_run` and
`analyze_lead_screen.score_run` already produce. Figure 3 is different: it asserts that
the test runs were made **at the configuration the validation grid selects**. Nothing in
this repo had ever checked that. `paper_tables.py` now reads each Phase 2 run's own
`config.json` and refuses the whole table if it is not in the grid's argmax set.

It passes, for all three categories, and the check is what makes the row a Figure 3 row
rather than "the numbers we happened to have":

| category | grid argmax | the Phase 2 tree ran at | verdict |
|---|---|---|---|
| hit | `128 / 32 / 3000`, validation mean 10.9611, unique | `128 / 32 / 3000` (job 428510) | matches |
| spec | `128 / 32 / 3000`, validation mean 2.3333, unique | `128 / 32 / 3000` (job 428512) | matches |
| lead | **24-way tie** at 6.7167 | `512 / 8 / 1000` (job 436089) | inside the tied set |

The lead line is the honest one. Every configuration ties, so the argmax selects nothing;
`512 / 8 / 1000` was picked on a secondary diagnostic (`20-`). The tool reports the tie
width beside every lead cell rather than printing an argmax that was never made, and —
because all 24 cells are identical — it also reports that the tie-break cannot have
changed the number.

## Figure 2 — validation, leave-one-out selection

Hit is a fraction of the budget; lead and spec are kcal/mol. Higher is better.

| Method | Hit 5ht1b | Hit fa7 | Hit parp1 | Lead 5ht1b s0 | Lead 5ht1b s1 | Lead fa7 s0 | Lead fa7 s1 | Lead parp1 s0 | Lead parp1 s1 | Spec 5ut5 | Spec 7uyt | **Hit Avg** | **Lead Avg** | **Spec Avg** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GenMol | 0.260 | 0.100 | 0.080 | 12.10 | 9.17 | 7.47 | 7.53 | 11.57 | 11.03 | 2.59 | 2.13 | 0.150 | 9.81 | 2.36 |
| Genetic GFN | 0.390 | 0.020 | 0.110 | 4.50 | 11.50 | 7.97 | 6.77 | 11.33 | 10.77 | 2.34 | 1.82 | 0.170 | 8.81 | 2.08 |
| Saturn | 0.900 | 0.290 | 0.720 | 4.50 | 11.10 | 8.50 | 6.70 | 12.27 | 10.10 | 5.82 | 2.41 | 0.630 | 8.86 | 4.11 |
| ChemLlama | 0.440 | 0.340 | 0.470 | 12.83 | 11.60 | 8.77 | 7.33 | 9.37 | 12.27 | 4.92 | 3.75 | 0.420 | 10.36 | 4.33 |
| **REINVENT4** | 0.241 | 0.019 | 0.064 | 4.50 | 7.60 | 6.40 | 6.70 | 7.30 | 7.80 | 2.66 | 1.72 | **0.108** | **6.72** | **2.19** |

## Figure 3 — the test leaderboard

| Method | Hit braf | Hit jak2 | Lead 5ht1b s2 | Lead braf s0 | Lead braf s1 | Lead braf s2 | Lead fa7 s2 | Lead jak2 s0 | Lead jak2 s1 | Lead jak2 s2 | Lead parp1 s2 | Spec 4l00 | Spec 5khw | Spec 7uyw | **Hit Avg** | **Lead Avg** | **Spec Avg** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GenMol | 0.200 | 0.290 | 12.67 | 10.73 | 11.30 | 11.43 | 8.57 | 11.20 | 10.93 | 10.77 | 11.10 | 3.19 | 2.60 | 2.26 | 0.240 | 10.97 | 2.68 |
| Genetic GFN | 0.010 | 0.020 | 10.30 | 9.53 | 10.03 | 9.80 | 8.50 | 9.80 | 9.47 | 8.63 | 11.43 | 2.39 | 1.91 | 2.01 | 0.010 | 9.72 | 2.10 |
| Saturn | 0.360 | 0.580 | 12.13 | 9.07 | 10.13 | 10.40 | 8.50 | 9.53 | 9.63 | 10.37 | 11.50 | 3.73 | 2.52 | 1.42 | 0.470 | 10.14 | 2.56 |
| ChemLlama | 0.360 | 0.440 | 12.37 | 10.43 | 11.97 | 11.27 | 8.57 | 11.07 | 10.77 | 11.03 | 12.43 | 4.94 | 4.45 | 3.74 | 0.400 | 11.10 | 4.38 |
| **REINVENT4** | 0.026 | 0.103 | 9.80 | 9.30 | 9.40 | 9.80 | 8.50 | 7.70 | 8.00 | 8.60 | 8.20 | 2.98 | 2.14 | 2.14 | **0.064** | **8.81** | **2.42** |

## Figure 4 — validation, per-task best

| Method | Hit 5ht1b | Hit fa7 | Hit parp1 | Lead 5ht1b s0 | Lead 5ht1b s1 | Lead fa7 s0 | Lead fa7 s1 | Lead parp1 s0 | Lead parp1 s1 | Spec 5ut5 | Spec 7uyt | **Hit Avg** | **Lead Avg** | **Spec Avg** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GenMol | 0.290 | 0.140 | 0.140 | 12.63 | 12.97 | 8.43 | 8.20 | 12.07 | 11.57 | 4.00 | 2.80 | 0.190 | 10.98 | 3.40 |
| Genetic GFN | 0.410 | 0.020 | 0.170 | 7.27 | 12.60 | 8.23 | 7.43 | 11.80 | 11.37 | 2.80 | 2.19 | 0.200 | 9.78 | 2.50 |
| Saturn | 0.900 | 0.340 | 0.720 | 4.50 | 11.10 | 8.50 | 6.70 | 12.30 | 10.33 | 5.82 | 2.41 | 0.650 | 8.91 | 4.11 |
| ChemLlama | 0.540 | 0.400 | 0.520 | 13.30 | 11.60 | 9.13 | 7.77 | 11.23 | 13.30 | 7.69 | 4.29 | 0.480 | 11.06 | 5.99 |
| **REINVENT4** | 0.246 | 0.021 | 0.068 | 4.50 | 7.60 | 6.40 | 6.70 | 7.30 | 7.80 | 2.84 | 2.01 | **0.112** | **6.72** | **2.42** |

## What the row says

**Placement, among five rows.**

| | hit | lead | spec |
|---|---|---|---|
| Figure 2 (validation, leave-one-out) | 5 / 5 | 5 / 5 | 4 / 5 |
| **Figure 3 (test leaderboard)** | **4 / 5** | **5 / 5** | **4 / 5** |
| Figure 4 (validation, per-task best) | 5 / 5 | 5 / 5 | 5 / 5 |

**Spec is where REINVENT4 is competitive.** 2.42 on the test split against Saturn's 2.56
and GenMol's 2.68 — 0.14 behind third place and 0.26 behind second, in a column whose
full spread is 2.28 (ChemLlama 4.38 to Genetic GFN 2.10). On
`6nzp 7uyw` specifically, REINVENT4's 2.14 beats Saturn's 1.42 and Genetic GFN's 2.01 and
places third of five.

**Hit improves from last to fourth between validation and test**, not because REINVENT4
improved but because Genetic GFN collapsed: its hit average falls from 0.170 on
validation to 0.010 on test, while REINVENT4's falls from 0.108 to 0.064. That is a
reminder of what these two tables are: 0.108 and 0.064 are different tasks, not a
before and after.

**Lead is last, and the row is not a measurement of lead optimisation.** 27 of 27
held-out runs reported their seed molecule's own docking score (`20-`), so the lead row
is the mean docking score of nine seed molecules.

### The lead column is partly measuring seed molecules for everyone

Worth recording, because it changes how the lead columns should be read. The paper's
fallback rule — report the seed's score when nothing satisfies the constraints — leaves a
visible signature: a cell exactly equal to the seed's recorded docking score in
`benchmark/actives.csv`. Scanning the transcribed rows for it:

| figure | cells | exactly the seed's own DS |
|---|---|---|
| 2 (validation) | 24 | 3 — Genetic GFN and Saturn on `5ht1b` seed0 (4.50), Saturn on `fa7` seed1 (6.70) |
| 3 (test) | 36 | 3 — Genetic GFN on `braf` seed2 (9.80) and on `fa7` seed2 (8.50), Saturn on `fa7` seed2 (8.50) |
| 4 (validation) | 24 | 2 — Saturn on `5ht1b` seed0 (4.50) and on `fa7` seed1 (6.70) |

So REINVENT4 is not alone in falling back; what is unique is falling back on **all** of
them. On `Lead fa7 seed2`, the one task where two published methods also fell back,
REINVENT4's 8.50 equals Genetic GFN's and Saturn's exactly, and the two methods that did
clear the constraint there reached only 8.57.

One cell does not fit the rule and is worth a second look: Saturn's `Lead braf seed0`
reads **9.07**, below `braf` seed 0's recorded docking score of **9.30**, which the stated
fallback should have floored. Its printed interval is `[8.90, 9.30]`, whose upper bound is
exactly the seed score. This is read off a transcription of someone else's figure and
their docking values need not match `actives.csv`'s `DS` column, so it is an observation
to check, not a finding.

### The Figure 2 → Figure 4 gap is this project's ANOVA result, restated

Figure 4 minus Figure 2 is what an unrestricted hyperparameter budget buys a method. For
REINVENT4 it buys almost nothing, which is what `07-`, `09-` and `16-` have been saying
with F statistics:

| | hit | lead | spec |
|---|---|---|---|
| GenMol (120 configs) | +0.04 | +1.17 | +1.04 |
| Genetic GFN (9) | +0.03 | +0.97 | +0.42 |
| Saturn (16) | +0.02 | +0.05 | 0.00 |
| ChemLlama (64) | +0.06 | +0.70 | +1.66 |
| **REINVENT4 (12 / 24 / 12)** | **+0.004** | **0.00** | **+0.24** |

The grid sizes are from `reports/2026-12-04-arubani-port/07-validation-to-leaderboard.md`
and they matter: a per-task maximum over 120 configurations is larger than one over 12 by
chance alone, so GenMol's +1.04 is not comparable with REINVENT4's +0.24. The comparable
row is **Saturn at 16 configurations**, whose gaps (+0.02 / +0.05 / 0.00) are as small as
REINVENT4's. Two methods with grids of about this size both show a flat response surface;
the two with grids five to ten times larger show a steep one. Which of those two facts is
about the method and which is about the grid size is not settled by this table.

## Where the numbers come from

**The REINVENT4 row** is computed by `reinvent4/tools/paper_tables.py` from this project's
own trees, through the same two scoring functions the leaderboard uses. It chooses no
metric of its own; the only arithmetic it adds is the mean over seeds, the mean over
tasks, and the argmax.

| category | validation grid | test tree |
|---|---|---|
| hit | 12 configurations x 3 tasks x 10 seeds, budget 3000 (jobs 426193/4/5) | 2 tasks x 10 seeds (job 428510) |
| lead | 24 x 6 x 3, budget 1000 (jobs 435534, 436257) | 9 tasks x 3 seeds (job 436089) |
| spec | 12 x 2 x 3, budget 3000 (jobs 429068, 429069) | 3 tasks x 3 seeds (job 428512) |

That is **920 histories**, every one of them exactly its category's budget — the tool
refuses the whole table otherwise. The cells it surfaces for hit and spec agree with jobs
442557 and 442558 to the last digit printed (`parp1` 6.3500 %, `fa7` 1.9167 %, `5ht1b`
24.6167 %, `6nzp_7uyt` 2.0100, `6nzp_5ut5` 2.6567), which is the differential check
against `18-` and `19-`. Only the cells a figure reports were compared, not all 36.

**The four published rows** are in `benchmark/paper_figure_rows.json`, transcribed by eye
on 2026-12-14 from screenshots of the paper's pages 5 and 7, cropped and upscaled 4x (job
446669) so every cell is legible. The figures are rendered heatmaps, not LaTeX tables, so
there is no machine-readable copy to take instead.

The transcription carries one executed check rather than an assurance: the renderer
recomputes each published row's three category averages from that row's own per-task
cells and compares them with the printed average — 36 comparisons. The largest
disagreement is **0.0067** (ChemLlama's Figure 4 hit average, 0.4867 recomputed against
0.48 printed), consistent with rounding throughout. A misread digit in a cell moves its
category mean, so this catches most slips; it cannot catch one that leaves the mean
unchanged, and it says nothing about whether the paper is right.

The bracketed intervals under every published cell are **not** transcribed. They are the
smallest text in the figure and a misread interval would be worse than an absent one.

## Why this is not a like-for-like comparison

Stated once, plainly, because the table invites the opposite reading:

- The published numbers were produced on the authors' hardware with their docking setup.
  This project's oracle does not reproduce at a fixed seed
  (`reports/2026-12-05-oracle-determinism/`), and docking scores are not comparable across
  Open Babel versions (`reports/MACHINES.md`). **Rank order is the safe reading; a gap of
  a few hundredths is not.**
- REINVENT4 is not one of the paper's four methods, so nothing here is a reproduction of
  a published row — it is a fifth row measured under the published protocol.
- The lead row uses the de-novo Reinvent RNN, not Mol2Mol. `06-` recommends labelling the
  rows by variant for exactly this reason, and that naming decision is still open.

## Open items

- [ ] **Saturn's `Lead braf seed0` 9.07 sits below the seed molecule's 9.30.** Either the
      transcription is wrong, their `braf` seed-0 docking score differs from
      `actives.csv`'s, or the fallback is not applied as a floor in the published numbers.
      Checkable against the paper's own text, not from here.
- [ ] **No Mol2Mol lead row exists.** The lead columns are the RNN's. Until a Mol2Mol
      validation grid is run, the REINVENT4 lead row is a row for one of its two
      generators.
- [ ] **The intervals are missing from the published rows.** Adding them would let the
      page say whether a gap is inside seed noise. They would have to be transcribed with
      the same care as the cells, and checked the same way.
- [ ] The page is regenerated, not hand-edited: `sbatch reinvent4/slurm/paper_tables.slurm`
      then copy `figures.html` beside this file. If a number here and a number there ever
      disagree, the page is right.
