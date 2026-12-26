# The Mol2Mol lead grid, re-ranked over the repaired roots

**Status:** done — 2026-12-26
**Machine:** `yerevann-cluster` (see `reports/MACHINES.md`)

## Why

Two things invalidated the Mol2Mol ranking in `33-`: the repair job `479206` added 33
cells to the grid, and the 2026-12-21 metric change removed the docking floor. The arm
order, the marginals and the frozen row `¶` were all computed before both.

This is the re-rank, plus what it turned up when the row was actually emitted.

## Can this run while the RNN job is queued?

Yes. Job `504915` is a GPU job pending on `research`; everything here is CPU analysis on
`research_cpu` over histories that already exist. Different partition, different data,
no shared writes.

**One discipline applies.** `sbatch` snapshots the batch script but NOT the files it
reads at run time, so while `504915` is queued these must not be edited:
`reinvent4/configs/lead_reinvent.json`, `reinvent4/reinvent_lead_runner.py`,
`reinvent4/slurm/_phase2_common.sh`, `_machine.sh`, and the `comp_pmodock.py` plugin.
Nothing in this report touches any of them.

## The roots

`924` runs over four roots, confirmed against job `479706`'s census:

| Root | Runs |
|---|---|
| `lead-mol2mol-453185` | 432 |
| `lead-mol2mol-461750` | 405 |
| `lead-mol2mol-461916` | 54 |
| `lead-mol2mol-rerun-479206` | 33 |

`461819` (36) and `461820` (18) are **not** in the grid; `479706` excluded them and this
re-rank keeps that exclusion.

## 1. The re-rank — job 505020

`42-m2m-rerank-505020.txt`. Full 48-arm table, per-task table, and the ANOVA.

**The frozen arm `¶` is still rank 1.** `sigma=512, batch_size=32,
distance_threshold=99999, temperature=1.0, bucket_size=1000` → **9.511 ± 1.628**, 18 of
18 cells full, `earned 17`.

| # | arm | mean ± sd | earned | seed-win |
|---|---|---|---|---|
| 1 | **512 / 32 / 99999 / 1.0 / 1000** (frozen `¶`) | **9.511 ± 1.628** | 17 | 0 |
| 2 | 128 / 64 / 99999 / 1.0 / 1000 | 9.505 ± 1.652 | 19 | 0 |
| 3 | 512 / 32 / 100 / 1.0 / 1000 | 9.478 ± 1.644 | 17 | 0 |
| … | | | | |
| 48 | 128 / 32 / 99999 / 0.8 / 25 | 7.994 ± 1.950 | 15 | 0 |

**`seed-win` is 0 on all 48 arms, and `earned` is 14–22 everywhere.** Mol2Mol's numbers
come from molecules it generated. This is the sharpest contrast with the RNN, whose lead
arms are `earned 0` — there, every reported score is a re-docked seed.

### The grid is NOT null

Unlike all three RNN grids, this one discriminates. ANOVA on 735 full-budget runs,
`floor=seed` (equivalent to the current rule, pinned by
`test_the_two_lead_scorers_agree_on_the_score`):

| term | F | p | |
|---|---|---|---|
| task (block) | 120.28 | 0.0000 | |
| **`batch_size`** | **9.41** | **0.0022** | significant |
| **`sigma` × `batch_size`** | **12.80** | **0.0004** | significant |
| `temperature` | 2.64 | 0.0718 | near |
| `bucket_size` | 2.58 | 0.1085 | |
| `distance_threshold` | 0.83 | 0.3634 | |
| `sigma` | 0.16 | 0.6910 | |

Marginals on the centred score:

| axis | levels |
|---|---|
| `batch_size` | 32: **−0.159** · 64: **+0.161** |
| `temperature` | 0.8: −0.198 · 1.0: **+0.266** · 1.2: −0.062 |
| `bucket_size` | 25: −0.118 · 1000: +0.117 |
| `distance_threshold` | 100: +0.054 · 99999: −0.051 |
| `sigma` | 128: −0.001 · 512: +0.001 |

`batch_size=64` beats 32 by 0.32 — yet the rank-1 arm is a `batch_size=32`. The
significant `sigma × batch_size` interaction is why: the better batch depends on sigma.

**The F statistics are approximate.** Cells hold 3–18 runs, so the sums of squares are
not orthogonal. That is a consequence of the short runs, not of the design.

## 2. Emitting the row — job 505068 REFUSED

`42-row-refused-505068.txt`. `paper_tables.py` exited 2:

```
REFUSING: 162 run(s) did not spend their budget
```

A correct refusal, and a different one from `504889`'s. Not a selection problem — a data
problem in the validation grid.

## 3. What the short runs are — job 505105

`42-short-run-census-505105.txt`. The refusal does not say whether a short run is missing
data or a superseded duplicate, so this counted them:

| | |
|---|---|
| cells | 864 |
| runs | 924 (so **60 duplicate runs**) |
| short runs | 189 |
| …**superseded** (the same cell has a full-budget run) | **50** |
| …**orphan** (no full-budget run for that cell) | **139** |
| short runs inside the `128/32` corner | 156 |
| short runs anywhere else | 33 |
| **orphan cells outside the corner** | **0** |

Every one of the 139 orphans is in the `128/32` corner. The 33 short runs outside it are
all superseded leftovers from the cancelled `461750` shards.

So the two halves of the refusal have different cures:

* **33 superseded duplicates** — should be dropped, not refused on. Nothing is missing.
* **139 orphans in the `128/32` corner** — genuinely absent. This is the open corner
  decision, unchanged.

### A soundness defect this exposed in `score_lead_qedsa.py`

The two tools disagree about a short run. `paper_tables.py` refuses; `score_lead_qedsa.py`
folds it into the arm mean. **Folding it in is wrong**: a run that stopped at 777 of 1000
calls had fewer draws at the top-1, so its score is biased low, and nothing rescales it.

It changes the published order. Re-scored on full-budget cells only, duplicates dropped
(job 505107):

| arm | with short runs | full-budget only |
|---|---|---|
| 512/32/99999/1.0/1000 | **9.511**, rank 1 | **9.511**, rank 1 |
| 128/64/99999/1.0/1000 | 9.505, rank 2 | 9.406, **rank 4** |
| 128/64/100/1.0/1000 | 9.474, rank 5 | 9.422, **rank 3** |

The frozen arm is rank 1 under both, so the selection survives — but the order behind it
does not, and the table in `33-` is affected the same way.

## 4. Could the missing corner hold the argmax? — job 505107

`42-corner-full-only-505107.txt`. The corner ranks low, but its runs are mostly short,
and a short run scores low by construction. So the question was asked on full-budget runs
only, task-centred, duplicates dropped — 735 cells.

**The corner is not excluded.**

| | |
|---|---|
| best corner arm | `128/32/100/0.8/25`, **rank 7 of 48**, centred **+0.328**, mean 9.600, **n = 3** |
| best non-corner arm | `512/32/99999/1.0/1000`, centred +0.484, mean 9.511, n = 18 |
| gap, centred | **0.156** |
| all corner runs | n = 87, centred −0.163 ± 0.577 |
| all other runs | n = 648, centred +0.022 ± 1.442 |

Pooled, the corner is worse. Its best arm is not. With n = 3 the standard error on that
arm is roughly $1.2/\sqrt{3} \approx 0.7$, which is four times the 0.156 gap it would
have to close.

**And the surviving corner runs are a biased subset.** Their sd is 0.577 against 1.442
everywhere else. The corner's cells did not fail at random — the runs that finished are
the ones that ran fast, and run time varies by task. So the corner's full-budget sample
is not representative of the corner, and the pooled −0.163 cannot be read as its true
mean either.

**The honest statement: the corner is probably worse, and it is not ruled out.**

## Where this leaves the Mol2Mol row

The Phase 2 test tree `lead_m2m-463967` is complete — 27 of 27 histories — and the arm it
ran is still the grid's rank 1. The row is blocked only by the validation grid's state,
not by the test runs or by the selection.

## Open items

- [ ] **DECIDE: complete the `128/32` corner (≈342 GPU-hours) or declare it unrun and
      report a 36-arm grid.** `505107` says the corner is probably worse but not
      excluded, on n = 3 for its best arm and a biased surviving sample.
- [ ] **Teach `paper_tables.py` to drop superseded duplicates.** 33 of the 162 runs it
      refuses on are partial attempts whose cell was later re-run to completion. They
      should not be counted, and they should not block a row either.
- [ ] **Fix `score_lead_qedsa.py` to exclude short runs from the arm mean**, or state the
      bias where its table is cited. The order behind rank 1 changes when it is fixed.
- [ ] Re-check `33-`'s ranking table, which has the same short-run contamination.
- [ ] Mol2Mol on hit and spec is still untouched new work — the input-molecule question
      and the vocabulary check (`m2m_seed.py` deletes out-of-vocabulary tokens silently).
