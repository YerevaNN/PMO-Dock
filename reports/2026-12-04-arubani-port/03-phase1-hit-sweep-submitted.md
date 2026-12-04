# Phase 1 hit sweep — submitted and running, job 500294

**Machine:** `arubani` (see `../MACHINES.md`). 2026-12-04.

**Status: RUNNING.** This file records what was submitted, why it was sized the way it
was, and **one measurement taken off the job while it runs** — the 4-worker contention
factor, at `Elapsed=01:04:25`. The sweep's own results are **not** here: no configuration
has been compared with any other and none will be until the job finishes. "Ran but not
checked" and "verified on job 500294" are different claims and neither is being made.

## What is running

| | |
|---|---|
| Job | `500294`, `reinvent4_hit_sweep`, partition `a100`, node `dgx` |
| Script | `reinvent4/slurm/hit_sweep.slurm` (**new**, see below) |
| Started | 17:38, state RUNNING, `TIME_LIMIT=16:00:00` |
| Grid | `reinvent4/hit/hparams.yaml` — σ [128, 256, 512] × `batch_size` [32, 64] × `diversity_filter.bucket_size` [25, 3000] = **12 combinations** |
| Seeds | 0, 1, 2 |
| Target | parp1 only |
| Budget | 3000 oracle calls per run |
| Total | 36 runs, **108,000 oracle calls** |
| Workers | `--max_workers 4` |
| Oracle | QuickVina over HTTP on `127.0.0.1:5050`, started inside this allocation from `$HOME/miniforge3/envs/genmol`; `NUM_CPU_DOCK=2`, `MAX_CONCURRENT_DOCKING=16` |
| Output | `/nfs/dgx/raid/chem/gor/results/reinvent4/hit/2026-12-04/exp-{0..11}/-hparam/parp1/seed-{0,1,2}/` |

The `bucket_size` axis is new as of commit `abf4ed3`; it replaced a
`diversity_filter.type` axis. The reasoning, and the paper SI measurements behind it, are
in `../2026-10-30-reinvent4-integration/10-hyperparameter-reference.md` §4a. The grid is
the same size it was, so this job costs what a Phase 1 sweep was always going to cost.

## Why a new script instead of `hit.slurm`

`hit.slurm` is the **Phase 2** headline run — 5 targets × 10 seeds at one configuration —
and it takes an oracle URL as an argument because it was written for a cluster where the
docking service ran in its own long-lived job. Reusing it here would have meant either
changing its interface (the user's call, flagged in `02-sizing-pilots.md`) or running a
second coordinating job.

`hit_sweep.slurm` is self-contained in the way `smoke.slurm` already is: it starts the
oracle on `127.0.0.1` inside its own allocation, waits on `/health`, and kills it on exit.
No hostname coordination, and no orphaned oracle if the job dies. `hit.slurm` is untouched.

## How it was sized

Everything below descends from job `500290`: **105 s for budget 300 on parp1 = 0.350
s/call**, with 16-way docking concurrency already inside that figure and **one** runner
worker.

| Quantity | Value | Where it came from |
|---|---|---|
| `--time` | `16:00:00` | 108,000 × 0.350 s = **10.5 h** if 4 workers buy nothing at all; ~2.6 h if they parallelise perfectly. 10.5 × 1.3 = 13.7 h, rounded to 16. |
| `--mem` | `48G` | 4 × 1.75 GiB × 1.3 = 9.1 GiB for the runners (jobs `500290`–`500292`, budget-independent), plus the oracle and its Open Babel children. Job `500290` ran the same shape at 64G with one worker. Explicit because `DefMemPerCPU` here is 4000 MB. |
| `--cpus-per-task` | `32` | The oracle is in-allocation, so CPUs are **docking slots**: 32 / `NUM_CPU_DOCK` 2 = 16 concurrent docks, the configuration every measured number on this machine came from. 32 is also the fair share per GPU. |
| `--gres` | `gpu:1` | Peak was 1361 MiB of 40960 on job `500290`; VRAM is not the constraint. |

**The pessimistic bound is what was requested.** A TIMEOUT loses all 36 runs' compute; an
overestimate costs backfill position only. On an empty queue it cost nothing — the job
started immediately.

## The one number this job produces besides the sweep

**Oracle contention across the 4 workers is still unmeasured.** Every pilot so far ran
`--max_workers 1`, so the walltimes in `02-sizing-pilots.md` are quoted as ranges spanning
a 3.8× factor — and that factor is the difference between asking 20 h and asking 6 h for
Phase 2, and between spec being a 17 h job and a 65 h one.

This job answers it as a by-product. The script prints aggregate seconds-per-oracle-call
at the end; **the ratio of that to 0.350 s is the contention factor**, and it is what
should re-size `hit.slurm` and `spec.slurm` before Phase 2. A GPU memory/utilisation trace
is sampled at 60 s intervals into
`$SCRATCH_ROOT/results/slurm_logs/reinvent4_hit_sweep/500294.gpumem.csv` for the same
reason — whether several runs can be packed onto one card is the other open sizing
question.

## Measured at 1 h into the run: the contention factor, at last

Taken from job `500294` itself at `Elapsed=01:04:25`, by counting data rows across every
`history.csv` under the run tree. **This is a measurement of the running job, not a
finished result** — the sweep's own numbers are still to come.

| Quantity | Value |
|---|---|
| Oracle calls completed | **20,798** in ~3845 s of runner time |
| Aggregate throughput | **5.41 calls/s = 0.185 s/call** |
| Single-worker baseline (job `500290`) | 2.86 calls/s = 0.350 s/call |
| **Speed-up from `--max_workers 4`** | **1.89×, not 4×** |
| Projected total walltime | 108,000 / 5.41 = **~5.5 h** (16 h requested) |

So the truth is between the two bounds `02-sizing-pilots.md` was forced to quote, and
nearer the pessimistic one. Two things follow:

1. **`hit.slurm` can be re-sized.** 50 runs × 3000 calls at 0.185 s/call = **7.7 h**
   against the 20 h requested. `spec.slurm`: 15 × 3000 × (0.185 × 14.7) = **11.3 h**
   against 3.5 days. Not changed yet — these should be confirmed against `500294`'s final
   aggregate rather than its first hour, since the four workers are only all busy while
   there are at least four runs left to do.
2. **More workers in one allocation will not help.** 4 workers buying 1.89× says the
   16-slot oracle is saturated and CPU-bound. A fifth worker queues behind the same 16
   docking slots. The way to go faster is **more allocations**, each with its own oracle
   and its own CPUs — which is what `sweep_array.slurm` is for.

## `sweep_array.slurm` — the parallel form

Added 2026-12-04, not yet run. One array task per grid combination:

```bash
sbatch --array=0-11 --time=3:00:00 reinvent4/slurm/sweep_array.slurm hit
sbatch --array=0-11 reinvent4/slurm/sweep_array.slurm spec
```

Each task takes `--search_range <i> <i+1>`, runs that one combination × 3 seeds with its
own oracle on its own port, 16 CPUs (8 docking slots) and one GPU. Twelve small tasks
backfill into whatever the node has free and queue the rest; nothing overrides the
scheduler.

**The hazard it had to avoid.** `benchmark/experiment_utils.py:_next_exp_dir` picks `exp-N`
by testing which directories do not exist and leaves creation to the runner, so two tasks
starting together would both choose `exp-0` and write different configurations into the
same seed directories. Each array task therefore gets its own `OUT_DIR` subtree under
`$SCRATCH_ROOT/results/sweeps/<task>-<arrayjobid>/shard-<i>/`. This is safe because every
run already writes its fully expanded `config.json` beside its `history.csv`
(`reinvent_hit_runner.py:148`) — a run is self-describing and the `exp-N` number carries
no meaning that analysis depends on.

**Node capacity at the time of writing** (`sinfo`, 2026-12-04): 256 CPUs with 132
allocated — 100 of them a 3-day `gaussian_job` from another user, 32 ours — and **a
second 100-CPU `gaussian_job` PENDING**. Seven of eight A100s idle. So the GPUs are free
and the CPUs are contended, which is the opposite of what one would assume on a DGX, and
it is the reason the array sizes tasks at 16 CPUs rather than 32.

## Noted, not acted on

- The output path contains a directory literally named `-hparam`
  (`exp-0/-hparam/parp1/`), because `get_log_dir` appends the suffix to an empty
  `model_name` (`benchmark/experiment_utils.py:51`). Cosmetic, shared by every runner in
  the repo, consistent, and not worth a change mid-sweep.
- `Component reinvent_plugins.components.comp_chemprop could not be imported` appears in
  the log. Upstream optional component, chemprop is not installed, nothing we use. Same
  line was present in job `500290`.

## What is not covered by this job

- **spec and lead.** Neither grid is submitted. Spec costs 14.7× hit per call
  (`02-sizing-pilots.md`), and the lead grid is 48 combinations whose cost exceeds Phase
  2's — both still need the user's decision.
- **The other four hit targets.** parp1 only. All five dock at exhaustiveness 1 so the
  *cost* generalises, but a configuration ranked on parp1 and 3 seeds is a hypothesis
  about the others, not a measurement of them.
- **Whether a 3-seed ranking is stable enough to pick a winner from.** That has to be
  read off the spread in the results, and may well say the answer is "use more seeds".
