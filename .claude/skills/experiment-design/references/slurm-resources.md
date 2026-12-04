# Cluster reference — `arubani`

Measured 2026-12-04 with `sinfo`, `scontrol show {node,partition,config}`, `df`, `mount`.
Re-check with those commands if anything here looks stale.

**This file describes one machine.** `reports/MACHINES.md` is the index of all of them;
the same file on `yerevann-cluster` says H100/80 GB and `research`/`research8`, and none
of those numbers transfer. Confirm which machine you are on before sizing anything.

## Hardware

One usable node, `dgx`:

| Resource | Per node | Fair share per GPU (÷8) |
|---|---|---|
| GPUs | 8 × NVIDIA A100-SXM4, **40 GB** each | 1 |
| CPUs | 256 logical (2 sockets × 64 cores × 2 threads) | 32 |
| RAM | 1,031,846 MB (~1.0 TB) | ~126 GB |
| Local scratch | `TmpDisk=0` in SLURM, but `/raid` is a real 14 T node-local RAID (767 G free) | — |

A second node, `h100` (8 × H100, 224 CPUs, 2.0 TB), has been
`DOWN+DRAIN+NOT_RESPONDING` since 2026-08-14. Size nothing against it.

**Implication for sizing:** a GPU job asking for much more than ~32 CPUs or ~126 GB per
GPU is claiming more than its share and will block the node's other 7 cards. The VRAM
ceiling is **40 GB, half what `yerevann-cluster` offers** — a packing plan carried over
from there is wrong by 2×.

`dgx` is also the host you log into. There is no separate login node and no cgroup
memory cap on login shells (`memory.max = max`), so nothing stops you running a solve or
a training loop in your shell. Do not: the node is shared, and other users' jobs are
scheduled against CPUs you would be taking outside SLURM's accounting.

## Partitions

| Partition | Nodes | MaxTime | DefaultTime | Use |
|---|---|---|---|---|
| `a100` | `dgx` | UNLIMITED | 1-00:00:00 | **everything** — GPU and CPU-only alike |
| `priority_a100` | `dgx` | UNLIMITED | none | `PriorityJobFactor=2000`. This machine's `premium`: **only on explicit instruction** |
| `h100` | `h100` | UNLIMITED | 1-00:00:00 | node is down; unusable |
| `priority_h100` | `h100` | UNLIMITED | none | node is down; unusable |
| `all` | both | UNLIMITED | none | **avoid** — spans the dead `h100`, so a job can be placed where it will never start |

There is **no CPU-only partition** here. A CPU-only job is `--partition=a100` with no
`--gres`; it consumes no GPU and does not block one.

### Partition settings that bite silently

| Setting | Value | Consequence |
|---|---|---|
| `DefaultTime` on `a100` | `1-00:00:00` | No `--time` gets you 1 day, then a kill. Set it — and a tight one backfills sooner. |
| `DefMemPerCPU` (cluster-wide) | **`4000` MB** | A script with no `--mem` gets `4000 × cpus-per-task`. **Half** what the same script gets on `yerevann-cluster` (8192). Trimming CPUs trims memory with it. Set `--mem` explicitly. |
| `MaxTime` | `UNLIMITED` everywhere | Nothing caps a bad `--time`. The only pressure against an inflated one is backfill, below. |
| `SelectTypeParameters` | `CR_CPU_MEMORY` | CPUs and memory are both consumable. GPUs are GRES; `--gres=gpu:N` with no type works (`gpu:a100:N` also resolves). |
| `MaxArraySize` | `1001` | A job array wider than 1000 is rejected outright. |

No `TRESBillingWeights` are configured, so there is no billing argument for or against a
particular CPU count — only the node-sharing one above.

Verify with `scontrol show partition a100` and `scontrol show config`.

## Why walltime drives queue time

SLURM's backfill scheduler fills gaps ahead of the highest-priority pending job, provided
the filler finishes before that job's reservation starts. The filler's *requested*
walltime is what is checked, never its actual runtime.

So a job requesting 2 hours can start immediately in a 3-hour gap; the identical job
requesting 2 days cannot, and waits for a full-size hole. Trimming an inflated walltime
is usually a bigger win than any other scheduling change, and it costs nothing when the
estimate is right.

The risk is symmetric and worse in one direction: a job killed at the limit loses all its
compute. Hence a margin — but a *stated, proportionate* one, not a round number chosen
out of caution.

## Estimation formulas

```
time_request   = ceil_to_clean_unit(1.5 x t_measured),  min 30 min
mem_request    = ceil_to_GB(1.3 x peak_RSS)
cpu_request    = threads the process actually uses
gpu_request    = cards concurrently busy  (usually 1 — pack instead)
```

Margin by confidence:

| Situation | Walltime margin |
|---|---|
| Rerun of a measured job, same shape | 1.2× |
| Same code, larger budget or more seeds | 1.5× |
| First run of new code, or new hardware path | 2.0×, with a comment saying why |
| Unknown and unmeasurable | Run a pilot instead of guessing |

Scaling: wall-clock in these benchmarks is close to linear in oracle budget and in the
number of packed processes sharing a bottleneck. Doubling the budget roughly doubles the
time; it does not change peak RSS much.

## Worked example — the over-request this account keeps making

Jobs `360851`–`360860` (`max380_*`, `max3b_*`), **measured on `yerevann-cluster`**. The
arithmetic is what transfers, not the numbers:

| Requested | Actually used | Right-sized |
|---|---|---|
| `--time=2-00:00:00` | 1:09:16 – 2:30:20 | `4:00:00` (1.5 × worst case) |
| `--mem=96G` | peak RSS 8.3 – 23.6 GiB | `31G` (1.3 × worst case) |
| `--cpus-per-task=32` | never verified against thread use | measure |

**12× less walltime and 3× less memory for the same work**, and the difference is pure
backfill eligibility — a job that needs a 4h/31G hole starts far sooner than one that
needs a 2-day/96G hole. Each of those jobs ran 5 concurrent processes on one GPU, so the
per-process footprint is roughly 1.7–4.7 GiB.

**Reading MaxRSS correctly.** `MaxRSS` is recorded on *step* rows (`360856.batch`), never
on the job's main row. `sacct -X` suppresses step rows, so `sacct -X --format=...,MaxRSS`
always prints an empty column — which looks exactly like "accounting is off" and is not.
Query without `-X` and take the max across steps:

```bash
sacct -j 360856 --format=JobID,MaxRSS,MaxVMSize     # 360856.batch  21788596K
```

`calibrate.sh` does this merge for you.

## Measuring

**Always read `State` alongside `Elapsed`.** `Elapsed` on a `CANCELLED`/`TIMEOUT` job is
a censored lower bound, not a runtime; only `COMPLETED` rows can size a future request.

```bash
# After a job: what it actually used. TotalCPU is not optional -- without it a job that
# held twice the CPUs it needed looks indistinguishable from a well-sized one.
sacct -j <id> --format=JobID,JobName%20,State,Elapsed,Timelimit,AllocCPUS,TotalCPU,ReqMem,MaxRSS,MaxVMSize

# During a job: GPU memory and utilisation, for packing decisions
srun --jobid=<id> --pty nvidia-smi \
     --query-gpu=index,memory.used,memory.total,utilization.gpu \
     --format=csv -l 5

# Queue state before submitting (how long is the wait, really)
squeue -p a100 -o "%.10i %.9P %.20j %.8T %.10M %.10l %.6D %R" | head -30
sinfo -p a100 -o "%20P %.6a %.10l %.6D %.6t %N"
```

## CPU utilisation — the number this reference was missing

```
utilisation = TotalCPU / (Elapsed × AllocCPUS)
```

Measured on this benchmark's REINVENT4 jobs:

| Job | CPUs | `NUM_CPU_DOCK` | slots | workers | `TotalCPU` / (Elapsed × CPUs) | s/oracle call |
|---|---|---|---|---|---|---|
| `500310_3` … `_10` (hit sweep array, parp1) | 16 | 2 | 8 | 3 | **54.5%**, spread < 1 pt across 8 tasks | 0.392–0.494 |
| `500294` (hit sweep, one allocation) | 32 | 2 | 16 | 4 | — (cancelled) | 0.185 |

**Where the missing 45% went.** `ps` inside a running task: eight `qvina02` processes,
each at 85–97% of **one** core, launched `--cpu 2`. A hit target docks at
`exhaustiveness 1` — one Monte-Carlo run, nothing for a second thread to do — so the
second core per dock was reserved and never used. The launcher compounded it by
exporting `MAX_CONCURRENT_DOCKING=$((CPUS / NUM_CPU_DOCK))`, which is 1.0× cores and
replaces the oracle's own measured 1.5× default (`docking.py:_default_max_concurrent`).

**Scaling is linear in CPUs, not in jobs.** `500294` managed 0.169 calls/s per CPU on 32
CPUs; the array managed 0.145 on 16 × 8 = 128. Carving the same cores into more jobs did
not create throughput — it bought 3.6× wall-clock because it used 4× the cores.

## The per-user cap that makes CPU the scarce resource

QOS `normal`: **`cpu=128, mem=500G` per user**, across all running jobs
(`sacctmgr show qos normal`). Invisible in `sinfo`; presents as a `PENDING` job beside
idle CPUs. It bounds every array at **`128 / --cpus-per-task`** concurrent tasks.

Against that cap, the GPU is not scarce here. Job `500294`'s trace: **109 of 118 samples
at 0%** GPU utilisation, peak 11%, 4.5 GB of 40 GB, while seven of eight A100s sat idle
and a task queued on CPUs. So aggregate throughput is `128 × utilisation` and the
utilisation fraction is the only lever — which means **shrink the reservation to the
measured demand rather than filling it**, and read the GPU packing arithmetic below as a
courtesy to neighbours rather than as a throughput measure.

## GPU packing arithmetic

```
fits = sum(vram_i for i in processes) * 1.15 <= 40 GB      # A100 40 GB, not 80
```

Footprints on this benchmark. **The host-RAM column was measured on `yerevann-cluster`**
(jobs 360851–360860, 367774–78) and is carried over as an order-of-magnitude guide only;
no REINVENT4 or A100 measurement exists yet. VRAM is estimated and **must be measured
per method before relying on it**:

| Workload | Host RAM / process | VRAM | GPU util |
|---|---|---|---|
| Chemlactica 125M–380M (jobs 360851–55) | 1.7–2.5 GiB | — | — |
| Chemlactica 1B–3B (jobs 360856–60, 367774–78) | 1.7–4.7 GiB | — | — |
| SMILES RNN prior, batch 64–128 | ~1–3 GiB | 2–4 GB (est.) | 10–30% |
| Small transformer prior (Mol2Mol-class) | ~2–4 GiB | 4–8 GB (est.) | 20–40% |
| Anything blocked on the HTTP docking oracle | as above | as above | near 0 while blocked |

Add a measured row here whenever a new method's first real run lands — the table is the
fallback for sizing when a pilot is stuck in the queue, which is the common case.

Eight RNN runs at 4 GB → 32 GB × 1.15 = 36.8 GB, which **just** fits 40 GB — on
`yerevann-cluster`'s 80 GB cards the same plan had 2× headroom. Here it has none, so
measure before packing eight. The CPU side is roomier: 8 × 4 = 32 of 256.

**Watch for:** PyTorch's caching allocator makes `memory.used` grow to a high-water mark
and stay there, so measure at steady state, not at startup. Set
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` if packed processes fragment.

## The oracle is usually the real bottleneck

In this repo most GPU jobs block on an HTTP docking service. Before adding GPU capacity,
check whether the oracle is saturated — more packed generator processes against a
saturated oracle add queueing and change nothing about throughput.

There is no clean closed form for the optimum, because it depends on each process's duty
cycle between generating and scoring. **Find it empirically:** run the pilot at N and at
2N packed processes and compare seconds-per-RL-step. If 2N is not meaningfully faster per
unit of work, the oracle is the limit and N is your answer. Then size the oracle's CPU
count (on `a100`, no `--gres`) to match, rather than adding generator processes.

The VRAM formula is a hard ceiling, not a target. The oracle usually binds first.
