# Cluster reference

Measured 2026-11-07 with `sinfo`, `scontrol show node`, `scontrol show partition`.
Re-check with those commands if anything here looks stale.

## Hardware

Nodes `gpu01`–`gpu09`, all identical:

| Resource | Per node | Fair share per GPU (÷8) |
|---|---|---|
| GPUs | 8 × NVIDIA H100, 80 GB each | 1 |
| CPUs | 224 logical (2 sockets × 56 cores × 2 threads) | 28 |
| RAM | 2,063,857 MB (~2.0 TB) | ~256 GB |
| Local scratch | `TmpDisk=0` — none; use `/mnt/weka/$USER` | — |

Nodes also advertise `cpuonly:96`, a GRES for CPU-only scheduling.

**Implication for sizing:** if a GPU job asks for much more than ~28 CPUs or ~256 GB per
GPU, it is claiming more than its share of the node and will block other jobs (including
your own later submissions) from the remaining 7 cards.

## Partitions

| Partition | Nodes | MaxTime | DefaultTime | Use |
|---|---|---|---|---|
| `research` | gpu01–08 | 15-00:00:00 | 04:00:00 | 1–7 GPUs |
| `research8` | gpu01–09 | 15-00:00:00 | 04:00:00 | full 8-GPU node |
| `research_cpu` | gpu01–09 | 15-00:00:00 | 04:00:00 | CPU-only |
| `premium` | — | — | — | **does not currently exist**; only on explicit instruction |

Off-limits, listed so they are recognised and avoided: `all`, `defq`, `students`, `rtx`.
`rtx` is a single RTX A6000 node with a 4h limit and has rejected jobs from this account
before (`PartitionConfig`).

### Partition settings that bite silently

| Setting | Value on `research` | Consequence |
|---|---|---|
| `DefaultTime` | `04:00:00` | A script with no `--time` gets 4h and is killed at 4h01m. Always set it. |
| `DefMemPerCPU` | `8192` MB | **A script with no `--mem` gets `8192 x cpus-per-task`.** Memory is silently coupled to the CPU count, so trimming CPUs to improve backfill also trims memory and can OOM a job that was fine before. Set `--mem` explicitly and the coupling goes away. |
| `TRESBillingWeights` | `CPU=1,GRES/gpu:h100=28` | A 1-GPU job is billed 28 CPU-equivalents **whatever its CPU count**, so CPUs 1–28 on that job are free in billing terms. Asking for more than ~28 per GPU still hurts — not through billing, but because the job needs a bigger hole to start and it blocks the node's other 7 cards. |

Verify with `scontrol show partition research`.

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

## Worked example — the over-request this cluster keeps seeing

Jobs `360851`–`360860` (`max380_*`, `max3b_*`) from this account:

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
# After a job: what it actually used
sacct -j <id> --format=JobID,JobName%20,State,Elapsed,Timelimit,AllocCPUS,ReqMem,MaxRSS,MaxVMSize

# During a job: GPU memory and utilisation, for packing decisions
srun --jobid=<id> --pty nvidia-smi \
     --query-gpu=index,memory.used,memory.total,utilization.gpu \
     --format=csv -l 5

# Queue state before submitting (how long is the wait, really)
squeue -p research -o "%.10i %.9P %.20j %.8T %.10M %.10l %.6D %R" | head -30
sinfo -p research -o "%20P %.6a %.10l %.6D %.6t %N"
```

## GPU packing arithmetic

```
fits = sum(vram_i for i in processes) * 1.15 <= 80 GB
```

Footprints on this benchmark. The host-RAM column is measured from `sacct`; VRAM is
estimated and **must be measured per method before relying on it**:

| Workload | Host RAM / process | VRAM | GPU util |
|---|---|---|---|
| Chemlactica 125M–380M (jobs 360851–55) | 1.7–2.5 GiB | — | — |
| Chemlactica 1B–3B (jobs 360856–60, 367774–78) | 1.7–4.7 GiB | — | — |
| SMILES RNN prior, batch 64–128 | ~1–3 GiB | 2–4 GB (est.) | 10–30% |
| Small transformer prior (Mol2Mol-class) | ~2–4 GiB | 4–8 GB (est.) | 20–40% |
| Anything blocked on the HTTP docking oracle | as above | as above | near 0 while blocked |

Add a measured row here whenever a new method's first real run lands — the table is the
fallback for sizing when a pilot is stuck in the queue, which is the common case.

Eight RNN runs at 4 GB → 32 GB × 1.15 = 36.8 GB, comfortably inside 80 GB. The real
limit is usually CPUs (8 × 4 = 32 of 224) or the oracle's throughput, not VRAM.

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
count on `research_cpu` to match, rather than adding generator processes.

The VRAM formula is a hard ceiling, not a target. The oracle usually binds first.
