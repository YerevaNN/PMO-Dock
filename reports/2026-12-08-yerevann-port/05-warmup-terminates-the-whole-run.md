# The warm-up stage kills the run it was meant to help

**Status:** root cause verified — 2026-12-08
**Machine:** yerevann-cluster (see `reports/MACHINES.md`)

## Symptom

Jobs `426560_4`, `426560_5`, `426560_6`, `426560_7` — the four warm-up arms of the lead
mechanism screen, resubmitted after the `lead_smiles` double-wrap fix (`e655f4d`) — all
exited 1 after 40–58 minutes. The runner itself reported success:

```
2026-12-08 14:57:41 - INFO - Complete: 18 successful, 0 failed (40.2min)
2026-12-08 14:57:41 - ERROR - 17 of 18 runs did not spend their oracle budget.
```

Every one of the 72 runs started, validated and trained. **66 of them wrote a
`history.csv` with 0 oracle calls.** The `lead_smiles` fix worked; a second, independent
defect was sitting behind it.

## Root cause

`reinvent/runmodes/RL/run_staged_learning.py:372-377`:

```python
if terminate:
    logger.warning(
        f"Maximum number of steps of {package.max_steps} reached in stage "
        f"{stage_no}. Terminating all stages."
    )
    break
```

A stage that ends because it ran out of steps rather than because it reached `max_score`
**terminates the whole run**, not just that stage. The `break` leaves the loop over
stages.

Our warm-up (`runner_common.WARMUP_DEFAULTS`) asks for a mean batch Tanimoto of
`max_score: 0.65` within `max_steps: 300`. When it does not get there, REINVENT4 stops
before the budgeted PMODock stage has sampled a single molecule.

The evidence is one-to-one. `agent.chkpt` is written by the scoring stage,
`warmup.chkpt` by the warm-up:

| Shard | Runs | `warmup.chkpt` | `agent.chkpt` | Full 1000-call budget |
|---|---|---|---|---|
| `shard-4-4` (426560_4) | 18 | 18 | 1 | 1 |
| `shard-5-5` (426560_5) | 18 | 18 | 2 | 2 |
| `shard-6-6` (426560_6) | 18 | 18 | 1 | 1 |
| `shard-7-7` (426560_7) | 18 | 18 | 2 | 2 |

Every run that reached the scoring stage spent its whole budget. Every run that did not
spent none. There is no middle.

## Why 0.65 was not reached

From the 72 `summary_1.csv` files (the warm-up stage's own log):

| Group | n | Distinct steps | Median mean score |
|---|---|---|---|
| Reached `max_score` | 6 | 110 / 115 / 280 (min/median/max) | 0.500 |
| Terminated at `max_steps` | 66 | 300 / 300 / 300 | 0.401 |

The threshold is reachable — six runs got there, one in 110 steps — but it is not
reachable *reliably*, and the 66 that failed were still at a median mean score of 0.401
when the ceiling fell. `SimpleTerminator` compares the **mean batch score** against
`max_score`, so 0.65 asks for an entire batch of 64 analogues averaging 0.65 Tanimoto to
the lead. Individual molecules got there (median best-in-run 0.897, 66 runs peaked above
0.719); the batch mean did not.

Raising `max_steps` alone is therefore not obviously a fix: the succeeders needed up to
280 of the 300 available, but the failures were not converging on 0.65 so much as
plateauing below it.

## Why the existing tests missed it

`test_warmup_and_gate.py` pins the *shape* of the warm-up config — that it is prepended,
that it scores `LeadSimilarity`, that `lead_smiles` arrives as a scalar. Every one of
those assertions passed, and was right. None of them says anything about whether the
stage can reach its own termination condition, which is a property of the model and the
task, not of the config. It is not clear a unit test could have caught this; what would
have caught it is the three-run smoke that the pipeline calls for and that this arm
skipped, since the symptom is visible in the first ten minutes of one run.

## What this does NOT mean

- It is **not** the `lead_smiles` defect returning. That fix is good: 72/72 configs
  validated and trained, against 0/72 before it.
- It says **nothing about whether the warm-up helps**. The mechanism has still never been
  measured. 6 of 72 warm-up runs produced a scored result, which is not a sample.
- The four control arms (`426560_0..3`, warm-up off) are unaffected and are the only
  lead-screen numbers that exist.

## Open decision

Three options, none of them obviously right, and the choice is a research judgement
rather than a bug fix:

1. **Lower `max_score`** to something the batch mean actually reaches — 0.45–0.50 from
   the table above. Cheapest, but it weakens the warm-up to the point where it may do
   nothing.
2. **Raise `max_steps`** and accept a longer free stage. Costs no oracle budget but real
   wall-clock, and the 66 failures were not trending toward 0.65, so this may just buy a
   more expensive failure.
3. **Remove the cliff**: give the warm-up a `max_score` of 1.0 it can never reach, so it
   always ends on `max_steps` — which, per the code above, terminates the run. That does
   not work. The only way to *not* end on `max_steps` is to reach `max_score`. Any
   warm-up stage under this upstream therefore carries this cliff by construction, and
   the real fix may be to stop expressing the warm-up as a REINVENT4 stage at all.

Recorded, not acted on. Nothing is resubmitted until this is decided.
