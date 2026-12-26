# Sweep resource utilisation, and the spec shape that follows from it

**Machine:** yerevann-cluster (see `reports/MACHINES.md`)
**Date:** 2026-12-09
**Status:** measurement done; the resized shape is written down but **not yet run**.

## Question

`sweep_array.slurm` was submitted for the spec grid at a shape nobody had measured:
3 workers, 64 CPUs, 24 G, one H100. Is that shape well sized, and what should the next
sweep ask for?

## How many workers run inside one job

`MAX_WORKERS = COMBOS_PER_TASK x N_SEEDS`, so the spec grid ran **3** — one process per
seed, all three sharing a single oracle server started by the task. The oracle sizes its
own semaphore at `1.5 x allocated cores / NUM_CPU_DOCK`, giving **96 concurrent `qvina02`
processes at `--cpu 2`** on 64 cores. Confirmed in the job log of 429068_0:

```
runner:  seeds [0 1 2]  max_workers=3
docking: num_cpu=2 max_concurrent=<oracle default, 1.5x cores>
```

## Measurements

One task of the spec grid had finished when this was written: **429068_6**
(`sweep_array.slurm spec`, oracle `6nzp_7uyt`, 3 seeds x 3000 = 9000 calls, 64 CPUs,
24 G reserved).

| Quantity | Value | Source |
|---|---|---|
| Elapsed | 04:57:21 | `sacct -j 429068` |
| TotalCPU | 13-00:30:45 | `sacct -j 429068` |
| **CPU efficiency** | **98.5%** | TotalCPU / (Elapsed x AllocCPUS) |
| Throughput | 1.982 s/call (0.504 calls/s) | 9000 calls / 17,841 s |
| **Peak RSS** | **7.90 G** of 24 G reserved | `sacct` MaxRSS |

The same shape ran as a dedicated Phase 2 job: **428511_0**, 9000 calls in 17,939 s =
1.993 s/call. The grid task reproduces it to **within 0.5%**, so three workers sharing one
oracle cost nothing against three separate single-run jobs.

### Throughput splits by `batch_size`

Across the 12 tasks running at the 5 h mark (97,435 of 108,000 calls, 90.2%), grouped by
the grid's `batch_size` axis:

| `batch_size` | tasks | mean rate |
|---|---|---|
| 32 | 7 | 0.437 calls/s |
| 64 | 5 | 0.474 calls/s |

The small-batch arms are **~8% slower**, and the arithmetic says why: 3 workers x 32
molecules = 96 in flight against exactly 96 docking slots, and only when all three workers
dock simultaneously. They desynchronise at every RNN update, leaving slots idle. The
`batch_size=64` arms keep 192 queued against 96 slots and stay saturated. This is a
property of the grid, not a defect.

### What could NOT be measured

**GPU utilisation on these jobs.** `srun --overlap` and `sstat` both fail from the submit
host with `Communication connection failure` — slurmd step RPCs are not reachable here.
The only GPU trace in evidence is **job 500294 on arubani** (109 of 118 samples at 0%,
peak 11%, 4.5 G of 40 G), a different machine and a *hit* task. It is quoted in
`sweep_array.slurm` and is **plausible but unverified for spec on yerevann-cluster.**

## Decisions

### `--mem` stays at 24 G

Peak RSS is 7.90 G — roughly **3x over-reserved**. It is not reduced, and it does **not**
scale with worker count: the peak is the oracle server holding its receptors, and there is
one oracle per task whatever the worker count. A 1-worker Phase 2 spec task peaked in the
same range (7.3-10.2 G, jobs 428511/428512). Memory is nowhere near binding on this machine
either way — nodes carry ~2.0 TB and allocation sat at 139-884 G while this array ran — so
trimming it would buy no concurrency. Left alone on the user's instruction (2026-12-09).

### `--cpus-per-task` is not derived from a CPU cap, because there isn't one

The file's comment derived 32 CPUs from "128 (QOS cpu cap) / 4 tasks". **That cap does not
exist here.** `sacctmgr show qos` gives the `researcher` QOS `gres/gpu=14` and nothing
else; the 128 was arubani's `normal` QOS, carried over in the port. Corrected in
`reinvent4/slurm/sweep_array.slurm`.

The consequence is the whole sizing argument: concurrency is bounded by **cards held**, not
cores. A task holds an H100 to run an RNN that is (probably) near-idle, so **work done per
card held** is the quantity to maximise, and more cores per card is the only lever on it.

### The spec shape doubles to 6 workers on 128 CPUs — SUPERSEDED 2026-12-10

> **Correction, 2026-12-10.** This section records what was decided on 2026-12-09 and is
> left standing as written, because the belief and when it was held are data. It did not
> survive measurement. Jobs 432171/432172/432173 found throughput scales with cores at an
> exponent of ~0.56 — ×1.5 for a doubling, not ×2 — which prices the doubled shape at +36%
> core-hours for −32% wall clock. The user rejected that trade and the spec shape stays at
> 3 workers / 64 CPUs. See `11-oracle-scaling-probe.md`.

Recorded in the launcher's usage block, on the user's instruction (2026-12-09), to be run
on the next sweep:

```
COMBOS_PER_TASK=2 SEEDS="0 1 2" PORT_BASE=5100 ORACLE_NAME_OVERRIDE=6nzp_7uyt \
  sbatch --array=0-5%7 --cpus-per-task=128 --mem=24G --time=11:00:00 \
  --job-name=rv4_spec_sweep reinvent4/slurm/sweep_array.slurm spec
```

Doubling both sides preserves the workers-to-cores ratio that measured 98.5%, so the
oracle's semaphore lands on 192 slots for 6 workers exactly as it landed on 96 for 3.
`--time=11:00:00` deliberately covers the case where throughput does *not* scale: two
combinations is twice the work of a 5 h task, so 10 h plus headroom.

**Footprint.** Two arrays of six tasks put 12 x 128 = **1536 of the research partition's
1792 cores** (8 nodes x 224) in use for ~5 h — 86% of a shared partition. `%7` throttles
each array; lower it to `%4` (8 concurrent, 1024 cores) if the queue is busy.

## The assumption this rests on, stated as an assumption

**UNVERIFIED AT THE TIME: that docking throughput scales from 64 to 128 cores.** Nothing
measured *here* said it did — and when it was measured (`11-`), it scaled sublinearly
enough to reverse the decision. The suspicion recorded below was the right one. The evidence that it might not is in this same array — the `batch_size=32`
arms were *already* slot-starved at 64 CPUs, and 6 workers x 32 against 192 slots
reproduces that standoff one scale up.

`benchmark/slurm/oracle_saturation.slurm` exists to answer exactly this and runs CPU-only
on `research_cpu` with no card held. It has **not** been run against a spec oracle. Doing
so at `CPUS=64` and `CPUS=128` would settle the question for the price of a short CPU job,
rather than for the price of a 10 h wave.

Failing that: check the first finished task of the next sweep against **1.982 s/call**. No
better, and the extra cores bought nothing but a worse place in the queue.

## Verification

- `bash -n reinvent4/slurm/sweep_array.slurm` — clean.
- Suite on **job 429937**: 250 passed, 1 skipped, 2 failed. The two failures are the known
  pre-existing ones pointing at the untracked `saturn/run_saturn_hit.slurm`, identical to
  job 429083 before this change. Nothing regressed.
- The change is **comments only** — no executable line of the launcher was touched, so the
  running arrays 429068/429069 are unaffected (SLURM copies the batch script at submit
  time in any case).
