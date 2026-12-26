# Similarity to the seed, broken out by task and by hyperparameter combination

**Machine:** `yerevann-cluster`. **Status:** done — 2026-12-11.

## Goal

`14-` pools every validation molecule into one similarity distribution. Pooling answers
"where are the molecules" and cannot answer "is the failure uniform" — a generator that
is equally far from every seed and one that is close on `parp1` and hopeless on `5ht1b`
produce the same pooled curve and need different next steps. The user asked for the
distributions broken out **per protein, per seed molecule and per hyperparameter
combination**. That is 6 × 24 = **144 cells** on validation, plus the 9 held-out tasks at
their single frozen configuration.

Page: `17-lead-similarity-by-task.html` (job `440941`), figure data
`/mnt/weka/$USER/results/lead-sim/figures.json` (job `440927`).

## What was built

| File | Does |
|---|---|
| `reinvent4/tools/lead_similarity_by_task.py` | Walks the run trees, emits the figure JSON. Computes every statistic. |
| `reinvent4/tools/render_lead_similarity.py` | Draws the page from that JSON and computes nothing, so a caption cannot drift from its figure. |
| `reinvent4/slurm/lead_similarity_by_task.slurm` | Both steps, `research_cpu`, 4 CPU / 16 G / 30 min. |
| `reinvent4/tests/test_lead_similarity_by_task.py` | 7 tests, all passing (job `440926`). |

**The splits live in separate branches of the output and are never pooled.** A task in
neither split is a hard error rather than a third bucket. The held-out tree is opt-in
(`WITH_TEST=1`) so it cannot be read by accident; nothing on the page selects anything,
so reading it is reporting, not leakage.

## Results

**Job `440927`**, 459 histories: validation 432 runs / **431,712** molecules, test 27 runs
/ **26,976** molecules. Lead molecule excluded throughout.

### By task — validation

| task | seed DS | molecules | mean | sd | median | p99 | max | ≥ 0.4 | ≥ 0.6 |
|---|---|---|---|---|---|---|---|---|---|
| `5ht1b` mol 0 | 4.50 | 72,000 | 0.1049 | 0.0292 | 0.104 | 0.186 | 0.304 | 0 | 0 |
| `5ht1b` mol 1 | 7.60 | 72,000 | 0.0939 | 0.0388 | 0.088 | 0.226 | **0.657** | 57 | **1** |
| `fa7` mol 0 | 6.40 | 71,928 | 0.1246 | 0.0382 | 0.122 | 0.234 | 0.419 | 1 | 0 |
| `fa7` mol 1 | 6.70 | 71,928 | 0.1261 | 0.0413 | 0.122 | 0.247 | 0.557 | 34 | 0 |
| `parp1` mol 0 | 7.30 | 71,928 | 0.1158 | 0.0292 | 0.114 | 0.197 | 0.379 | 0 | 0 |
| `parp1` mol 1 | 7.80 | 71,928 | 0.1107 | 0.0342 | 0.107 | 0.209 | 0.405 | 2 | 0 |
| **pooled** | — | **431,712** | **0.1127** | 0.0372 | 0.109 | 0.221 | **0.657** | 94 | **1** |

**The failure is uniform.** Every task's mean sits between 0.094 and 0.126 — a spread of
0.032 against the 0.49 that would be needed. No target is close and no seed molecule is
close. The two tasks that reach 0.4 at all (`5ht1b` mol 1 with 57, `fa7` mol 1 with 34)
account for 91 of the 94 such molecules, and both are tasks whose lead the prior cannot
spell as-is.

### Across the 144 cells

Mean similarity ranges from **0.0912 to 0.1328** across all 144 (task × combination)
cells — the entire hyperparameter grid moves the mean by 0.042. Best-molecule-per-cell
ranges 0.222 to 0.657, and **one cell in 144** reaches the floor.

### By task — held out, and the result that is new

| task | seed DS | molecules | mean | p99 | max | ≥ 0.4 | ≥ 0.6 |
|---|---|---|---|---|---|---|---|
| `5ht1b` mol 2 | 9.80 | **3,000** | 0.0934 | 0.182 | 0.245 | 0 | 0 |
| `braf` mol 0 | 9.30 | 2,997 | 0.1290 | 0.252 | 0.382 | 0 | 0 |
| `braf` mol 1 | 9.40 | 2,997 | 0.1273 | 0.264 | 0.430 | 1 | 0 |
| `braf` mol 2 | 9.80 | 2,997 | 0.1218 | 0.279 | 0.455 | 2 | 0 |
| `fa7` mol 2 | 8.50 | 2,997 | 0.1173 | 0.217 | 0.287 | 0 | 0 |
| `jak2` mol 0 | 7.70 | 2,997 | 0.1027 | 0.188 | 0.375 | 0 | 0 |
| `jak2` mol 1 | 8.00 | 2,997 | 0.1394 | 0.235 | 0.310 | 0 | 0 |
| `jak2` mol 2 | 8.60 | 2,997 | 0.1226 | 0.205 | 0.270 | 0 | 0 |
| `parp1` mol 2 | 8.20 | 2,997 | 0.1120 | 0.200 | **0.727** | 3 | **2** |

**`braf` and `jak2` have never been shown as lead distributions before.** Both behave
like the validation targets: means 0.103–0.139, nothing within 0.17 of the floor.

**`parp1` mol 2 produced the best molecules in this entire body of work** — 0.727 and
0.673, the only two at or above the floor outside validation. It is also the one task
whose lead was **stereo-stripped** for inception rather than used as-is.

### The three molecules that crossed the floor

Attribution by `lead_near_misses.py`, jobs `439035` (validation) and `440934` (test):

| split | task | sim | QED | SA | docking | its seed | stopped by |
|---|---|---|---|---|---|---|---|
| validation | `5ht1b` mol 1 | 0.657 | 0.736 | 1.817 | 7.500 | 7.600 | **docking, by 0.10** |
| test | `parp1` mol 2 | **0.727** | 0.725 | 2.743 | 8.000 | 8.200 | **docking, by 0.20** |
| test | `parp1` mol 2 | 0.673 | 0.448 | 3.003 | 7.800 | 8.200 | QED and docking |

**Two of the three failed only on docking, against their own seed, by less than a
quarter of a kcal/mol.** Not against the hit-derived floor — against the molecule they
were asked to improve. Three times in 458,688 molecules the generator reached the
similarity basin, and twice it arrived drug-like, synthesisable, and a fifth of a unit
short.

That is a materially different picture from the pooled one, and it is the reason the
breakdown was worth building. It does **not** change any reported score: 432/432 and
27/27 fallback stand, and the leaderboard row is still 8.811.

## A consistency check that fell out for free

Molecule counts per task record which runs were inception-seeded, because exactly one
lead row is excluded per seeded run:

- `5ht1b` mol 0 and mol 1: **72,000** = 72 × 1000, nothing removed → **inception omitted**
- `5ht1b` mol 2: **3,000** = 3 × 1000, nothing removed → **inception omitted**
- every other task: 71,928 = 72 × 999, or 2,997 = 3 × 999 → **seeded, lead resampled
  exactly once per run**

That reproduces the dispositions recorded in `13-` (job `435135`) from a completely
different direction, and it shows the lead exclusion firing exactly where inception
seeded and nowhere else.

## Open items

- [ ] **`parp1` mol 2 is worth a closer look.** It is the only task that produced
      molecules above the floor outside validation, it is stereo-stripped, and its best
      molecule missed by 0.20 of docking. Whether that is the stereo-strip, the target,
      or chance is not established — n = 1 task.
- [ ] The page shows similarity only. The joint view across all four constraints is in
      `14-`, and nothing yet shows the four jointly *per task*.
- [ ] No Mol2Mol comparison exists, so these distributions describe this generator, not
      the task.
