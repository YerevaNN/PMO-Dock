# Is the Mol2Mol lead work finished?

**Machine:** `yerevann-cluster` (see `reports/MACHINES.md`)
**Date:** 2026-12-21
**Asked:** have all validation and test experiments for the lead task with Mol2Mol
been run, or is something still outstanding?

## Short answer

**Test: finished.** **Validation: every cell has a run, but one run in five did not
spend its oracle budget, and the shortfall is concentrated in one corner of the grid.**

| | state |
|---|---|
| Phase 2, held-out test split (`lead_m2m-463967`) | 27 of 27 runs, **0 short**. Complete. |
| Validation grid, cell coverage | 864 of 864 cells have at least one run. **0 missing.** |
| Validation grid, budget | **189 of 891 runs (21.2 %) stopped before 1000 oracle calls**, leaving **162 of 864 cells with no full-budget run at all**. |

Verbatim outputs: `33-coverage-474346.txt`, `33-short-breakdown-474357.txt`,
`33-rerank-474375.txt`.

## How it was measured

Three read-only jobs on `research_cpu`, all against
`/mnt/weka/gsimonyan/results/sweeps/lead-mol2mol-{453185,461750,461916}` and
`/mnt/weka/gsimonyan/results/phase2/lead_m2m-463967`:

| job | what | elapsed |
|---|---|---|
| 474346 | cell coverage: every run directory keyed to (combo, target, mol, seed) from its own `config.json`, row-counted against `LEAD_BUDGET` | 8 s |
| 474357 | the same 891 runs broken down by sweep job, arm, axis value and task | 7 s |
| 474375 | re-ranked all 48 arms twice — on all runs, and on full-budget runs only — using `score_lead_qedsa.score_run_qedsa`, the repo's own scorer | 12 s |

Budget is `LEAD_BUDGET = 1000`; a run counts as full at ≥ 1000 `history.csv` rows.
Nothing was re-run and nothing was modified; these only read.

## Where the shortfall is

It is not spread evenly. It tracks two axes hard:

| axis | value | runs short |
|---|---|---|
| `sigma` | **128** | 182 of 459 (**39.7 %**) |
| `sigma` | 512 | 7 of 432 (1.6 %) |
| `batch_size` | **32** | 163 of 459 (**35.5 %**) |
| `batch_size` | 64 | 26 of 432 (6.0 %) |

`distance_threshold`, `temperature` and `bucket_size` show nothing: every value of each
sits between 17.8 % and 27.1 %, which is the `sigma`/`batch_size` effect showing through.

Per arm: **22 of the 48 arms are clean** (0 short of 18). All twelve `512/64/*` arms are
clean, and eight of the twelve `512/32/*`. The damage is in `128/32/*` — the worst,
`128/32/100/0.8/25`, has **3 complete runs out of 18**.

By task, `5ht1b[0]` (35.3 %), `parp1[1]` (36.1 %) and `5ht1b[1]` (29.2 %) absorb most of
it; `fa7[1]` is 4.9 %.

## Why the runs stopped

Not walltime, and not a crash. From `rv4_lead_sweep/453185_12.err`:

```
06:52:45 <WARN> Maximum number of steps of 3200 reached in stage 1. Terminating all stages.
...
ERROR - BUDGET NOT SPENT: .../parp1/seed-0/history.csv: 803 oracle calls, expected 1000
        (80% of budget). The run stopped before its budget was spent -- most likely
        max_steps bound first; see SEEDED_MAX_STEPS_SLACK.
ERROR - 5 of 18 runs did not spend their oracle budget.
```

The runs hit `max_steps` and were terminated by REINVENT itself. The sweep's own budget
guard caught this at the time, printed every offending path, and exited 1 — which is why
`sacct` shows these array tasks as `FAILED` with `ExitCode 1:0` after two to six hours
against a 7 h or 10 h limit. **The `FAILED` states are the guard working, not a defect.**

**The step ceiling is not too small in relative terms.** `max_steps = ceil(budget /
batch_size) * SEEDED_MAX_STEPS_SLACK` (`reinvent4/runner_common.py:157`, slack 200) gives
`batch=32` **6400** steps and `batch=64` **3200** — both 200× the minimum needed. Yet the
6400-step arms are the ones that starve. At 6400 steps × 32 molecules a run generates
~205 000 molecules to reach 1000 *new* ones: a duplicate rate above 99.5 %. Low `sigma`
with small batches resamples the same neighbourhood of the seed, and duplicates do not
consume oracle budget. **The ceiling is a symptom; the duplicate rate is the cause.**

Three array tasks (`461750_9/10/11`) are a separate, smaller story: they were
`CANCELLED` at 2026-12-18T22:10:05, four seconds before `461819`/`461820` started, to
free GPUs for the 18-worker test. `461916` re-ran them at 23:35 the same day. It restored
cell coverage but hit the same step ceiling — 28 of its 54 runs are short.

## Does it change the chosen configuration?

This is the question that decides whether a re-run is needed, so it was measured rather
than argued (job 474375).

| arm | mean, all 891 runs | mean, full-budget runs only |
|---|---|---|
| **`512/32/99999/1.0/1000`** (frozen) | **9.511 (rank 1/48, n=18)** | 9.511 (rank **3**/48, n=18) |
| `512/32/100/1.0/1000` | 9.478 (rank 2) | 9.478 (rank 4) |
| `128/32/99999/0.8/25` | 9.325 (rank 48) | **9.625 (rank 1, n=4)** |
| `128/32/100/0.8/25` | 9.333 (rank 47) | 9.600 (rank 2, **n=3**) |

21 of 48 arms move five or more places. Two arms go from last to first.

**The frozen configuration stands.** It is 18/18 full-budget under both rankings, and the
two arms that displace it are scored on **4 and 3 runs** out of 18. Dropping short runs
does not clean those arms up — it selects within them. A `128/32` run completes precisely
when it happened to explore widely enough to find 1000 distinct molecules, and those are
the runs that also score well. The full-only ranking is not the unbiased one; it is
biased the other way, by survivorship. **Neither ranking is interpretable for the
`128/32` arms.** The frozen arm is the best arm that has complete data, under either.

### What it does contaminate

Any claim about `sigma` or `batch_size` drawn from this grid. The two axes with the
largest nominal effects are the two axes that predict truncation, so the grid cannot
currently separate "this arm searches badly" from "this arm was cut off early". That
includes the F table (job 462976) and the `28-` marginals, already under four other
objections.

## What is actually left to do

- [ ] **162 cells have no full-budget run.** Re-running them needs a higher `max_steps`
      for the `128/32` corner, and **it is not certain that would be enough** — a run at
      99.5 % duplicates may not reach 1000 distinct molecules at any affordable ceiling.
      Measure the marginal new-molecule rate near the ceiling on an existing truncated
      history before sizing a re-run.
- [ ] **Decide what the grid may be used to claim in the meantime.** The selection is
      safe; the `sigma` and `batch_size` marginals are not.
- [ ] **The 21.2 % truncation rate belongs in every caption that shows this grid**,
      alongside the 53 % fallback rate already flagged in `00-overview.md`.
- [ ] **No test pins the budget guard's behaviour on a short run.** It printed correctly
      here, but nothing would catch it regressing to silence.

## What is explicitly *not* outstanding

- Phase 2 on the held-out test split is complete and clean: 27/27 runs, 27/27 cells, no
  truncation, in all three lead roots (`lead_m2m-463967`, `lead_reinvent-436089`,
  `lead_reinvent_s128b32-442598`).
- No validation cell is missing.
- The frozen configuration's own 18 runs are all full budget, every one from job 461750.

## A note on how this went

The first two attempts at the coverage scan (jobs 473946, 474044) burned 1 h 57 m of wall
clock and produced nothing. Both hung in the shell before Python started: the throwaway
`.slurm` wrapper hard-coded `source /auto/home/$USER/miniforge3/etc/profile.d/conda.sh`,
which is **arubani's** path out of `CLAUDE.md`. There is no `/auto` on this cluster, and
on the compute node it is an autofs mount point, so the shell blocked on an automount
that never answers — silently, no stdout, no stderr, `TotalCPU 00:00:00`, `MaxRSS 848K`.

`reinvent4/slurm/_machine.sh` exists to prevent exactly this and its header says so. It
was bypassed because the script was scratch rather than a repo tool. Rewritten to source
the profile and use `$REINVENT_PY`, the same scan runs in **8 seconds**.

Second, smaller: the re-rank job first ran under `$ORACLE_PY`, which has no pandas, and
failed all 891 scores. `score_lead_qedsa.py` runs under `$REINVENT_PY`
(`score_lead_qedsa.slurm:61`). Both are arguments for the scratch script becoming a repo
tool with a proper wrapper if this audit is ever repeated.
