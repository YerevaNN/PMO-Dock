# Lead: what exists, what the RNN can actually do, and the decision that gates a grid

**Machine:** yerevann-cluster (see `reports/MACHINES.md`)
**Date:** 2026-12-10
**Status:** investigation complete. **No lead validation grid has ever been run, for
either generator.** Two new measurements below; one corrects `06-`.

## Goal

Put lead on the same validation → test footing as hit and spec, using the de-novo
Reinvent RNN rather than the Mol2Mol transformer.

## 1. There are no lead validation runs to analyse

The three lead result trees are **not a hyperparameter grid**. They are the warm-up
*mechanism* screen, and they are mostly failures:

| Job | What it is | Generator | Outcome |
|---|---|---|---|
| 426164 | mechanism screen | `lead_m2m` | 1 FAILED, 1 TIMEOUT |
| 426165 | mechanism screen | `lead_m2m` | **2 COMPLETED**, 6 FAILED |
| 426560 | arms 4–7 resubmitted after `e655f4d` | `lead_m2m` | 4 FAILED (the `05-` warm-up cliff) |

Every one is `lead_m2m` — the transformer. **No Reinvent-RNN lead sweep exists**, and no
lead hyperparameter grid exists for either generator. The only lead numbers that exist at
all are 426165's two completed control arms (warm-up off).

So "do validation on validation runs" currently has **nothing to analyse**. A lead
validation grid has to be run before it can be scored, for whichever generator is chosen.

## 2. The RNN lead pilot's central claim, independently re-derived

`06-` ran one configuration, one seed, on the six lead validation tasks (job 427588) and
recommended against a Reinvent-RNN lead grid. Rather than take the write-up's word for it,
**job 432679** recomputes the similarity distribution from 427588's own `history.csv`
files, excluding the lead molecule itself (which inception scores once, at similarity 1.0):

| Task | Generated | Best | Mean | ≥0.3 | ≥0.4 | ≥0.5 | ≥0.6 | mean first 50 | mean last 50 |
|---|---|---|---|---|---|---|---|---|---|
| `parp1` mol 0 | 999 | 0.220 | 0.115 | 0 | 0 | 0 | 0 | 0.114 | 0.113 |
| `parp1` mol 1 | 999 | 0.241 | 0.108 | 0 | 0 | 0 | 0 | 0.103 | 0.105 |
| `fa7` mol 0 | 999 | 0.300 | 0.122 | 1 | 0 | 0 | 0 | 0.116 | 0.127 |

**Confirmed exactly.** 2997 generated molecules, best Tanimoto **0.300** against a
threshold of **0.6**, zero passers, and the mean of the last 50 molecules is the mean of
the first 50 — **the agent does not move toward the lead at all** over its ~31 gradient
steps. This is the load-bearing finding and it survives independent recomputation.

## 3. NEW: the vocabulary objection is mostly repairable, and the test split is far better

`06-` also argued the prior's 34-token vocabulary disqualifies the variant, since it
refused 3 of the 6 validation leads. That was never checked on the held-out tasks — it was
left as open decision 2. **Job 432675** (`reinvent4/tools/lead_vocab_feasibility.py`, new)
checks all 15 lead tasks:

| Split | Representable as-is | After free stereo-stripping |
|---|---|---|
| validation (6) | **3/6** | **4/6** |
| test, held out (9) | **7/9** | **8/9** |

| Refused task | Missing tokens | Repair | Tanimoto to the real lead |
|---|---|---|---|
| `fa7` mol 1 (val) | `[C@H]` | stereo only | **1.0000** |
| `parp1` mol 2 (test) | `/` | stereo only | **1.0000** |
| `5ht1b` mol 0 (val) | `[C@]`, `[N@H+]` | needs neutralising | 0.8472 |
| `5ht1b` mol 2 (test) | `[C@H]`, `[NH+]` | needs neutralising | 0.7931 |
| `5ht1b` mol 1 (val) | `[NH2+]` | needs neutralising | **0.6571** |

Stereo stripping is free *by the benchmark's own measure* — the reward's fingerprint is
`GetMorganFingerprintAsBitVect(mol, 2, 2048)` with RDKit's default `useChirality=False`
(`comp_pmodock.py:188`), so it changes no bit. Only the three `5ht1b` leads carry formal
charge, which the RNN cannot emit at all.

**This corrects `06-`.** Its line *"a variant that cannot represent half its own
validation set is already disqualified"* overstates the case: with the free repair the
variant represents 4/6 of validation and **8/9 of the test split**, and the test split —
the one the leaderboard row comes from — was never the problem. The vocabulary is **not**
the blocker.

**What does not change:** the similarity gap in §2. The three tasks that actually ran had
no vocabulary problem at all, so repairing the other three adds coverage and nothing else.
A ceiling of 0.657 on `5ht1b` mol 1 is moot when the generator reaches 0.300 on tasks with
no ceiling.

## 4. The existing lead grid is Mol2Mol-shaped

`reinvent4/lead/hparams.yaml` is 2 × 2 × 2 × 3 × 2 = **48 combinations**, and two of its
axes are inert for the Reinvent RNN:

- `temperature` — `setup_sampler.py` gates it on `TRANSFORMERS`, which `.reinvent` is not.
  The hit grid excludes it for exactly this reason.
- `parameters.distance_threshold` — a Mol2Mol sampling parameter.

An RNN lead grid would therefore be a **different and smaller** grid (sigma × batch_size ×
bucket_size, as hit and spec are), not this one. 48 combinations × 6 validation tasks × 3
seeds × 1000 calls = 864,000 oracle calls; the RNN grid would be 12 × 6 × 3 × 1000 =
216,000, the same size as the spec grid that took ~10 h.

## 5. The `05-` warm-up blocker does not block a plain grid

`00-overview.md` records "nothing is resubmitted until this is decided". That applies to
the **warm-up mechanism screen**, whose stage ends on `max_steps` and terminates the run.
A lead hyperparameter grid with the warm-up **off** is unaffected — 426165's two completed
runs are exactly that configuration. So the warm-up decision is not on the critical path
for a lead grid, as long as the grid does not include a warm-up arm.

## The decision this needs

The evidence says a Reinvent-RNN lead grid will produce a row of **100% fallback** — every
task scoring its own seed molecule, measuring nothing about the generator. The gap is
0.300 against 0.6, it does not close over the run, and the binding constraint is gradient
steps (~31 at budget 1000, batch 32), which no axis of an RNN grid addresses: the grid's
`batch_size` axis runs 32 → 64, i.e. the wrong way, and halving to 16 buys 62 steps.

Three ways forward, and this is a research judgement rather than a technical one:

1. **Run the RNN lead grid anyway**, as the honest negative result for the paper — one
   algorithm across all three families, with lead reported as the fallback floor. ~216,000
   oracle calls, ~10 h. The outcome is predictable; its value is that it is measured.
2. **Lead stays Mol2Mol**, and the row is labelled `REINVENT4-Mol2Mol` against
   `REINVENT4-Reinvent` for hit and spec. This is `06-`'s recommendation, and it is the
   only path with a plausible non-fallback lead number — but it needs its own validation
   grid run first, which does not exist either.
3. **Run the RNN grid with `batch_size` pushed DOWN** (8/16/32 rather than 32/64) to buy
   gradient steps, which is the only axis the diagnosis says could matter. This is not a
   sanctioned axis range and would be a deviation to record, but it is the only version of
   option 1 with a mechanism behind it.

**Not decided here.** Whatever is chosen, the first compute step is the same: a lead
validation grid must be run, because none exists.

## Artifacts

| Path | What |
|---|---|
| `reinvent4/tools/lead_vocab_feasibility.py` | new — vocabulary and repair-cost check over all 15 lead tasks |
| `reinvent4/slurm/lead_vocab_feasibility.slurm` | new — CPU-only launcher, job 432675 |
| Job 432679 | independent re-derivation of the pilot's similarity distribution |
