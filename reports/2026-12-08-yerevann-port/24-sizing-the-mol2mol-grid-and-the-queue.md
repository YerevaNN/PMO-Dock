# Sizing the Mol2Mol lead validation grid, and what the queue will cost

**Machine:** `yerevann-cluster` (see `reports/MACHINES.md`)
**Date:** 2026-12-16
**Jobs:** 451748 (screen, PENDING); evidence re-read from 426164 (2026-12-08) and 436257 (2026-12-10)

## Why this file exists

The grid in `reinvent4/lead/hparams.yaml` is 48 combinations x 6 lead validation tasks
x 3 seeds = **864 runs x 1000 oracle calls = 864k calls**. Before spending that, two
numbers were missing: what a Mol2Mol lead run costs *on this machine*, and what the
queue will add. Both are now measured. Neither was guessed.

## 1. Mol2Mol lead cost, measured here

The launcher header has carried per-call figures from `arubani` jobs 500401 / 500416.
Those are the wrong machine. This machine already has the measurement, in a sweep that
was submitted on 2026-12-08 and never written up: **job 426164**, generator Mol2Mol
(`lead_m2m`, prior `.m2m_high`, confirmed in the log: `Using generator Mol2Mol`), budget
1000, 9 workers on 32 CPUs — the same shape the grid would use.

Two shards of that array survive in `sacct` and on disk:

| Shard | Combinations | State | Wall | Oracle calls on disk | s/call |
|---|---|---|---|---|---|
| `426164_11` | [33,36) | exit 1 (budget guard, not a crash) | 19,351 s = 5 h 22 m | 53,700 (52/54 runs full) | **0.3604** |
| `426164_1` | [3,6) | TIMEOUT at 8 h | 28,800 s | 26,498 (14/54 runs full, 34 of 54 started) | **1.0869** |

Two things follow, and they are the whole sizing argument:

1. **A Mol2Mol lead run costs 0.36–1.09 s/call here, depending on the hyperparameters.**
   That is a **3.0x spread between arms of the same grid**, not run-to-run noise. The
   mechanism is known: tighter arms duplicate more, so more sampling steps are needed to
   reach the same 1000 unique oracle calls, and `SEEDED_MAX_STEPS_SLACK` governs where
   that stops (`reinvent4/runner_common.py:36`).
2. **A 54-run shard is the wrong unit.** `426164_1` proves it: 54 runs did not fit in
   8 hours on the slow arm, and the shard was killed with 20 of its runs incomplete.

`426164_11`'s exit 1 was the budget guard, not a failure of the method: 2 of its 54 runs
(`5ht1b`, `start_mol_idx-0`, `seed-2`) stopped at 813 and 887 calls because `max_steps`
bound before the budget did. That is the same `5ht1b` task whose seed was silently
truncated until 2026-12-16 (see `23-fixing-the-mol2mol-seed-truncation.md`), so its
duplication behaviour under the repaired seed is **not yet known** — which is one of the
things the screen is for.

For comparison, the RNN at the same task is an order cheaper: job 436257 (2026-12-10,
12 shards, 64 CPUs, 18 workers) measured **0.076–0.087 s/call** and finished every shard
in 23–27 minutes.

## 2. What 864 runs therefore cost

864,000 calls at the two measured rates:

| | fast arm (0.3604) | slow arm (1.0869) |
|---|---|---|
| Total shard-hours | 86.5 h | 260.9 h |
| Wall at 7 concurrent shards | **12.4 h** | **37.3 h** |

The true figure is inside that bracket and cannot be narrowed without knowing how the 48
arms distribute between the two rates. The screen (job 451748) takes the two extreme
arms — index 0 (tightest: `batch=32`, `distance_threshold=100`, `temperature=0.8`) and
index 23 (loosest: `batch=64`, threshold off, `temperature=1.2`) — to measure exactly
that.

### The shard shape that follows

| Shape | Shards | Runs/shard | Fast arm | Slow arm | Verdict |
|---|---|---|---|---|---|
| `COMBOS_PER_TASK=3`, `--array=0-15%7` | 16 | 54 | 5.4 h | **16.3 h** | rejected — this is exactly what timed out as `426164_1` |
| `COMBOS_PER_TASK=1`, `--array=0-47%7` | 48 | 18 | 1.8 h | 5.4 h | **chosen** |

Same total compute either way. The 48-shard form is chosen for two reasons: a 7-hour
limit covers even the slowest measured arm with headroom, and — see below — short jobs
are the only ones that move at all on a full cluster.

## 3. The queue, measured 2026-12-16

| Quantity | Value |
|---|---|
| Usable H100s | 71 (9 nodes x 8, minus 1 faulty card on `gpu02`) |
| Allocated right now | **71** — `scontrol` `AllocTRES` on every node reads `gpu=8/8` |
| Split | 55 held by `research`, 16 by `research8` (same physical nodes) |
| Pending jobs on `research` | 180 |
| Eligible pending jobs above my priority | 44, wanting **60 GPUs** |
| My priority / fairshare | 6747 / 0.0087 on the `research` account |
| GPUs freeing within 1 h / 6 h / 24 h / 48 h | 0 / 11 / 26 / 34 |
| SLURM's own start estimate for 451748 | **2026-12-29T04:45** |

The structure behind that estimate is real, not an artefact: there is zero GPU headroom,
60 GPUs of higher-priority demand sits ahead, and the largest block of it
(27 single-GPU jobs at priority 6936) carries a **4-day-4-hour** time limit each, so each
GPU those jobs take is gone for four days.

Counter-evidence, from my own history on this partition: on 2026-12-10 a 12-shard GPU
array (436257) started within 31 minutes of submission, and on 2026-12-14 three GPU jobs
waited 5 h 18 m. The cluster was not full on either date. SLURM's 2026-12-29 figure is a
**priority-order** estimate; it does not model backfill, which is the only route in while
the cluster is saturated.

### The one lever pulled

Backfill places a job in a gap only if the job is short enough not to delay the
reservation ahead of it. Job 451748 was submitted with a 4-hour limit; the worst arm
measured above needs 6,000 calls x 1.0869 s = 1 h 49 m for its 6 runs. The limit was
therefore reduced in place to **3 hours**:

```
scontrol update JobId=451748 TimeLimit=03:00:00
```

Reducing a pending job's limit (rather than cancelling and resubmitting) keeps the job
id and the submit time that feeds age-based priority. If it still times out, s/call is
recoverable from the histories and `sacct` elapsed — that is how the 426164 numbers
above were obtained, since a TIMEOUT kills the launcher before it prints its own summary
line.

`premium` / `premium_gpu24` (QOS cap `gres/gpu=24`) would bypass the queue entirely. Per
the standing constraint it is not used unless the user says so in advance, and it has
not been used here.

## 4. Completion estimate

Stated as three separate claims, because they have three different standings:

- **Compute, measured:** once a shard has a GPU, the grid needs 12.4–37.3 h of wall at 7
  concurrent shards. This is bracketed by job 426164 on this machine.
- **Queue, predicted by SLURM:** the screen starts 2026-12-29; the grid would then finish
  in the first week of 2027.
- **Queue, if backfill behaves as it did on 2026-12-10/14:** the screen lands within
  hours to ~2 days, and the grid within 2–4 days of its submission.

The spread between the last two is the honest state of knowledge. The queue, not the
compute, is the dominant term, and it is not under this project's control.

## Open items

- [ ] Job 451748 has not started. No Mol2Mol lead number at the real budget exists for
      this machine *after* the seed repair; all of §1 predates it.
- [ ] The 48 arms' distribution between the fast and slow rate is unknown. Until the
      screen lands, the grid's cost is a 3x bracket, not a number.
- [ ] `426164`'s results on disk (`/mnt/weka/gsimonyan/results/sweeps/lead-426164/`) were
      produced with truncated `5ht1b` seeds and are not usable as results. They are kept
      here only as a timing measurement.
- [ ] Whether to spend `premium_gpu24` on this grid is the user's call and has not been
      asked for.
