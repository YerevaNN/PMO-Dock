# Does the 2026-12-21 metric change affect the RNN lead runs?

**Machine:** `yerevann-cluster`. **Status:** done — 2026-12-23.

## The question

On 2026-12-21 the lead metric lost its per-target hit docking floor. It now reads:

> among the molecules of a run satisfying QED [0.60, 1.00], SA [1.00, 4.00] and
> similarity-to-seed >= 0.60, report the top-1 docking score; if that does not beat the
> seed molecule's own docking score, report the seed's score instead.

`32-` established for **Mol2Mol** that this needed only rescoring. The user asked on
2026-12-23 whether the same holds for the **de-novo RNN** — are its validation or test
runs affected, and does anything need re-running?

## Short answer

**Nothing needs re-running, and the reason is stronger than "it worked for Mol2Mol".**
But the rescored RNN grid does not measure the RNN. Over **450 validation runs, exactly
one molecule the RNN generated passed the filter, and zero runs improved on their seed**
(job 487245). Every "improvement" the metric records on the RNN — 37 in validation, 3
and 2 on the two test roots — is the **seed molecule re-docking above its own stored
reference score** (job 487250). The numbers 8.848 and 8.833 are the seeds' docking
scores, not the model's output.

## Why no re-run: the floor was never in the objective

The lead runs optimise `reward_type: geam`, set in `configs/lead_reinvent.json` and
passed explicitly by every lead launcher (`phase2_lead_reinvent.slurm:142`,
`lead_sweep_array.slurm:268`, `lead_pilot_reinvent.slurm:123`). That reward is
`comp_pmodock.py:401`:

    reward = clip(dock, 0, 20)/20 * qed * (10 - sa)/9 * similarity

A smooth product. **No hard floor on docking, QED, SA or similarity appears anywhere in
it.** The constraints have only ever lived in the metric applied afterwards to
`history.csv`. Dropping one of them therefore changes how a finished run is *read*, not
what the agent was pulled toward while it ran.

This argument is generator-independent — it is the same component, the same
`reward_type`, and `reinvent_lead_runner.py:400` sets `params["lead_smiles"] = lead`
unconditionally, so the similarity factor is in the RNN's reward exactly as it is in
Mol2Mol's. **Rejected alternative:** that the RNN might have used `reward_type: hit`,
whose `_hit_rewards` path *does* read `self.constraints["docking_score"]` and would have
made the change an objective change. Checked: no lead launcher passes `hit`.

## What the rescored runs actually contain

Job **487245**, `research_cpu`, 2 m 06 s. Reads `history.csv` only; re-runs nothing.

| | validation (450 runs) | test 436089 (27) | test 442598 (27) |
|---|---|---|---|
| molecules passing QED+SA+sim | 151 | 7 | 6 |
| …that **are the seed itself** | **150 (99.3 %)** | 6 (85.7 %) | **6 (100 %)** |
| …that the RNN **generated** | **1** | 1 | **0** |
| runs with >=1 generated passer | **1 / 450** | 1 / 27 | 0 / 27 |
| runs a generated molecule improved | **0 / 450** | **0 / 27** | **0 / 27** |
| generated mols passing QED+SA **only** | 229,117 (median 508/run) | 14,760 | 13,217 |

The last row is the whole story: the RNN produces ~500 drug-like, synthesisable
molecules per 1000-call run. **The similarity constraint removes all but one of them,
across the entire grid.** Best similarity a generated molecule ever reached, per run:
median 0.290, p90 0.426, max 0.657 over 450 runs; **1 run of 450 ever touched 0.60**,
23 reached 0.50, 69 reached 0.40. On test root 442598 the maximum over 27 runs is 0.427.

This confirms the RNN pilot's finding (jobs 427588, 432679) at grid scale: mean Tanimoto
to the lead 0.113–0.114, best single molecule 0.300. The grid was run to test whether
more gradient steps — batch sizes down to 8, giving ~125 steps instead of ~16 — would
pull the RNN into the similarity basin. **It does not.** `batch_size` marginals on the
centred score span 0.007 (job 471713).

## The recorded "improvements" are re-dock noise on the seed

Job **487250**, `research_cpu`, 13 s. The metric calls 37 of 450 validation runs improved
and 3/27 and 2/27 on the test roots. For every one of those 42 runs the molecule earning
the score is the seed, at similarity 1.000:

    parp1 1 seed0 | reported 8.100  ref seed 7.800  +0.300 | YES -- re-dock noise
    jak2  1 seed1 | reported 8.500  ref seed 8.000  +0.500 | YES -- re-dock noise

Mechanism: inception replays the seed, the oracle re-docks it, and a re-dock landing
above the value stored in `benchmark.actives_loader` trips the scorer's `best > seed_ds`
test. The deltas are +0.1 to +0.5 kcal/mol, the scale `27-` measured for oracle
non-determinism. **0 of 42 are a molecule the RNN produced.**

## A third of the validation runs had no seed at all

`inception_seed.json` dispositions over the 450 runs: **as-is 225, stereo-stripped 75,
omitted 150**. The prior's 34-token vocabulary cannot spell a third of the leads even
after stereo-stripping (`13-`), so those runs carry no replay memory of the seed. The
passer scan corroborates it independently: the seed appears in history in exactly
**300 of 450** runs.

Those 150 runs cannot resample the seed, so they cannot produce a passer at all — their
score is the fallback by construction, with nothing in the run contributing to it.

## Run count: 450 here, 432 in job 471713

The config census in `487250` resolves it: `(128, 32, 1000)` holds 36 runs, every other
arm 18. `lead-reinvent-435270` is the 18-run **screen** at the frozen hit/spec corner,
not part of the grid; the grid proper is `435534` (216) + `436257` (216) = 432, which is
what `471713` scored. The screen lands on an existing arm key, so including it changes
no conclusion — but the two counts are not the same population and should not be quoted
interchangeably.

## What this does and does not settle

- **Settled:** no RNN lead run needs re-running on account of the metric change. The
  change is a rescoring, and the rescoring has already been done (jobs 471656, 471713,
  471729).
- **Settled:** under the current filter the RNN lead numbers are seed scores. The 24-arm
  validation grid spans 6.717–6.750 — a range of 0.033 against a per-run sd of ~1.15 —
  and cannot select a configuration, because there is nothing to select between.
- **Not settled:** what to report. The honest readings are (a) the RNN scores its seed on
  lead, as a measured result about de-novo generation under a similarity constraint, or
  (b) the lead task as specified is not a task a de-novo model can attempt, and the RNN
  row should be marked as such rather than carrying a number that looks comparable to
  Mol2Mol's 9.770. This is the user's call and is recorded as an open item.

  *2026-12-24: settled — the user chose (a). See `38-`.*
- **Not settled:** whether a lower similarity threshold would make the RNN measurable.
  The appendix F.3 transfer study uses 0.4; 69 of 450 runs reached it at least once, so
  a 0.4 grid would be sparse but not empty. **Not run.**

  *2026-12-24: still not run, and not to be run — the user declined the re-test and left
  the row at 0.60. The question above stands open; nobody is answering it. See `38-`.*
