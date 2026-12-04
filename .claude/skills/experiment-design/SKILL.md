---
name: experiment-design
description: Design and launch compute experiments on this SLURM cluster — choosing the partition, sizing walltime/memory/CPUs from measured evidence rather than guesswork, auditing what a finished job actually used against what it reserved, packing several independent GPU processes onto one card to cut queue time, and writing the sbatch script. Use when planning a sweep or benchmark run, writing or reviewing a .slurm file, deciding how many jobs to submit, when a job was queued or killed or OOMed, when asked how long/how much to request, or when resources look under-used, over-reserved or badly utilised.
---

# Experiment design on SLURM

Two failure modes, both expensive and both common here:

- **Over-requesting** — a job asking `2-00:00:00` that runs 1h36m waits behind jobs it
  should have overtaken. Real example from this account: jobs `360851`–`360860` each
  requested 2 days and 96G, and finished in 1:09–2:30 using far less.
- **Under-requesting** — a job killed at the walltime or OOM-killed at 90% done burns
  everything it spent.

The fix for both is the same: **size from measurement, then add a stated margin.**

Read `references/slurm-resources.md` for the cluster's hardware, the partition table and
the full estimation formulas. This file is the procedure.

## 1. Pick the partition

On **`arubani`** (this checkout's machine — confirm with `reports/MACHINES.md` before
trusting this table):

| Job shape | Partition |
|---|---|
| Any GPU count, 1–8 | `a100` + `--gres=gpu:N` |
| No GPU at all | `a100`, **omit `--gres`** — there is no CPU-only partition |
| Deadline / extraordinary | `priority_a100` — **only when the user says so in advance** |

No other partition. Not `all`, `h100` or `priority_h100`: the `h100` node is
`DOWN+DRAIN`, so `all` can place a job where it will never start. A long queue is
reported and waited out, not routed around. The partition belongs in the
`#SBATCH --partition=` line, never in an `sbatch --partition=` override.

`premium` does not currently exist on this cluster (`scontrol show partition premium` →
not found). If the user calls for it, confirm it has been created before submitting.

## 2. Calibrate from history

Never size a job from intuition when `sacct` can tell you:

```bash
.claude/skills/experiment-design/scripts/calibrate.sh <job-name-pattern> [days-back]
```

It prints, for past jobs matching the pattern: requested vs. used walltime, requested vs.
peak RSS, allocated CPUs, and the over-request ratio for each — then a suggested
`#SBATCH` block. `days-back` defaults to 30; widen it if the comparable jobs are older.

It merges `sacct` step rows to get `MaxRSS`, which the job's main row never carries. If
you query `sacct` by hand, **do not pass `-X`** — it suppresses the step rows and the
memory column comes back empty, which looks like missing accounting and is not.

**Only `COMPLETED` jobs can size a request.** A `CANCELLED` or `TIMEOUT` job's `Elapsed`
is a *censored lower bound*: the work ran at least that long before being killed, not
that long in total. Sizing from censored rows inflates the request without limit — and it
does so worst for the person with the most timeouts, i.e. the one who most needs the
tool. `calibrate.sh` excludes them and says how many it excluded; if nothing completed it
refuses to suggest at all and tells you to run a pilot that is allowed to finish. Apply
the same rule when reading `sacct` by hand.

With no history, run **one** short pilot (a single seed, a reduced budget) and measure,
rather than guessing for the whole sweep.

## 3. Size the request

| Resource | Rule | Why not more |
|---|---|---|
| `--time` | `1.5 × measured`, rounded up to a clean unit, floor 30 min | Backfill: SLURM starts a short job early if it fits the gap before a reservation. An inflated walltime disqualifies it from every gap. This is the single biggest lever on queue time. |
| `--mem` | `1.3 × peak RSS`, rounded up to a whole GB. **Always set it explicitly.** | Memory is allocated, not shared. Over-requesting shrinks how many jobs fit per node — including your own. Omitting it is worse than guessing: `DefMemPerCPU=4000` on `arubani` silently gives you `4 GB × cpus-per-task`, so trimming CPUs for backfill also trims memory and can OOM a job that used to pass. |
| `--cpus-per-task` | The number of threads/workers the code actually uses — **measured, per §4**, not read off a `--cpu`-style flag | A 32-CPU request waits for a 32-CPU hole. Billing does not punish it — a 1-GPU job is charged 28 CPU-equivalents regardless (`TRESBillingWeights`), so CPUs 1–28 are free — but a bigger hole still starts later, and under a per-user CPU cap (§4) every core you hold idle is one you cannot run a second job on. |
| `--gres=gpu:N` | Only as many cards as are concurrently busy | See §5 — usually the answer is 1 plus packing. |

Scale the margin to the uncertainty, and say so in a comment: a well-measured rerun can
take 1.2×; a first run of something new takes 2× and a note saying why.

Never request more than the partition's `MaxTime` (15 days here) — the job is rejected
outright, not clamped. Note that a badly inflated request stays *under* that ceiling and
so is accepted silently: nothing in SLURM will flag it for you.

## 4. Check the reservation against the demand

§3 says `--cpus-per-task` is "the number of threads the code actually uses". Nothing
tells you that number by itself, and the flag that looks like it does will mislead you.
This step is how you find it, and it is the step this skill was missing while jobs
`500290`–`500310` all ran at roughly half their reservation.

**The audit is one line.** `TotalCPU` is CPU-time actually consumed:

```bash
sacct -j <id> --format=JobID,State,Elapsed,AllocCPUS,TotalCPU,MaxRSS
```

```
utilisation = TotalCPU / (Elapsed × AllocCPUS)
```

Near 1.0, the request was right. Near 0.5, half of it is being held and not used. Run
this on every finished job, not only the ones that looked slow — a half-idle job finishes
cleanly and reports nothing wrong. `TotalCPU` appears in no other `sacct` invocation in
this skill, which is precisely why nobody saw it.

**Worked — array `500310`,** the hit sweep, 9 tasks × 16 CPUs:
`TotalCPU` 8:59:55 ÷ (`Elapsed` 1:01:57 × 16) = **54.5%**, and all eight finished tasks
landed within half a point of that. The array held 128 CPUs — the per-user ceiling — and
used about 70.

### The two causes, each worth checking separately

**1. A `--cpu N` flag is a request, not a thread count.** QuickVina was launched
`--cpu 2`; `ps` inside the running job showed eight `qvina02` processes each at 85–97% of
**one** core. The reason was structural — `--exhaustiveness 1` is a single Monte-Carlo
run, and there is no second piece of work to give a second thread — so the reservation
was exactly 2× the demand, on every hit job ever run here. Check it directly, while a job
is running:

```bash
pid=$(pgrep -u $USER -f <process-name> | head -1)
grep Cpus_allowed_list /proc/$pid/status      # what the cgroup actually bound you to
ps -u $USER -o pid,pcpu,rss,comm --sort=-pcpu | head
ps -u $USER -o pcpu= | awk '{s+=$1} END {print s "% used of " 100*ENVIRON["SLURM_CPUS_PER_TASK"] "% held"}'
```

**2. A launcher recomputing a concurrency the library already knows.** `sweep_array.slurm`
exported `MAX_CONCURRENT_DOCKING=$(( CPUS / NUM_CPU_DOCK ))` — 1.0× cores. The oracle's
own default (`benchmark/docking_oracle/docking.py:_default_max_concurrent`) is **1.5×**,
with a docstring recording that 1.5× beat 1.0× by 23% in a measurement someone already
did. The export silently replaced a measured default with a worse guess. **Before
exporting a tuning variable, read what the library does when it is unset** — the repo may
already know more than the launcher does.

### Shrink to the demand, or fill the reservation — not both

Two different fixes, and they are mutually exclusive:

- **Shrink** — ask for 8 CPUs instead of 16. Better backfill position, politer to the
  node, and twice as many concurrent tasks under a per-user cap.
- **Fill** — raise the concurrency until demand meets the 16 you already hold.

Doing both oversubscribes and slows every unit of work down. Which one is right is
decided by what is actually scarce.

### When the scarce resource is not the card

§5 treats the GPU as the thing to conserve. Confirm that it still is. On `arubani`, for
this benchmark, it is not:

- QOS `normal` caps **`cpu=128` per user** across all running jobs — see
  `reports/MACHINES.md`. Nothing in `sinfo` shows it.
- The hit sweep's GPU trace: **109 of 118 samples at 0%** utilisation, peak 11%, 4.5 GB
  of 40 GB.
- Seven of eight A100s sat idle while the ninth array task was `PENDING` on the CPU cap.

So aggregate throughput is `128 CPUs × utilisation`, and nothing else. **How the 128 are
carved into jobs does not change the total** — the utilisation fraction is the only lever
there is. Under a per-user CPU cap that settles the choice above: **shrink, do not fill.**
Filling 16 cores you already hold wins nothing when you hold 128 either way, whereas
freeing 8 of them doubles the number of tasks you can run at once.

And GPU packing (§5) stops being a throughput measure and becomes a courtesy one: a job
holding a card at 0% blocks a neighbour who needs the SMs. Still worth doing — for a
different reason, and with less urgency than §5's framing implies.

Record both the cap and the utilisation in the run's report. Neither is visible in
`sinfo`, and both present to the next person as "the scheduler is being unfair".

## 5. Pack independent processes onto one GPU

This is the biggest throughput win available and the most under-used.

An H100 here has **80 GB**, and the typical generative-chemistry job (an RNN or small
transformer prior, batch 64–128) uses **2–8 GB** and leaves the SM mostly idle, because
it is launch-latency-bound and blocked on an external docking oracle most of the time.
Running them one per card wastes ~90% of the card.

**Pack when all of these hold:**

- The processes are genuinely independent — no shared mutable state, separate output
  directories, no ordering between them.
- `sum(measured VRAM) × 1.15 ≤ 80 GB`. Measure with `nvidia-smi --query-gpu=memory.used`
  during a pilot, not from a guess.
- Each process is latency- or IO-bound, not saturating the SMs. Check `nvidia-smi
  --query-gpu=utilization.gpu`: if one process already sits at 90%+, packing buys
  nothing and adds contention.
- The combined CPU and RAM need still fits what you request.

**Do not pack** processes that must be timed (packing perturbs wall-clock), that each
saturate the GPU, or whose failure modes you have not seen yet — debug one first.

Canonical pattern, with the exit-code handling that makes it safe:

```bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32     # 4 per process x 8 processes
#SBATCH --mem=128G

pids=()
names=()
for seed in 0 1 2 3 4 5 6 7; do
  mkdir -p "$OUT_DIR/seed-$seed"
  python runner.py --seed "$seed" --out "$OUT_DIR/seed-$seed" \
      > "$OUT_DIR/seed-$seed/stdout.log" 2>&1 &
  pids+=($!); names+=("seed-$seed")
done

# Collect every exit code. Without this a job where 7 of 8 processes died
# still exits 0 and looks like a successful run with missing results.
rc=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "FAILED: ${names[$i]} (exit $?)" >&2
    rc=1
  fi
done
exit $rc
```

### Sizing a packed job

A packed job is one scheduling unit: it waits for one hole instead of N, which is usually
why it starts sooner than the same work submitted as N jobs. Size it from the
*per-process* measurements:

```
waves    = ceil(total_runs / N)                 # N = processes packed per job
time     = 1.5 x waves x per_run_walltime       # NOT 1.5 x one run
mem      = 1.3 x N x per_process_peak_RSS
cpus     = N x per_process_threads              # cap 224/node, ~28 per GPU is the fair share
vram     = N x per_process_vram x 1.15 <= 80 GB # hard gate
```

Worked: 50 runs, 10 packed, each run ~2.5 h and ~3 GiB → 5 waves → `--time=1-00:00:00`
(5 × 2.5 h × 1.5 = 18.75 h, rounded up), `--mem=39G`, `--cpus-per-task=28`,
VRAM 10 × 4 × 1.15 = 46 GB — which **exceeds the 40 GB A100 here**, so on `arubani` the
packing factor drops to 8 (8 × 4 × 1.15 = 36.8 GB). This worked example was computed on
`yerevann-cluster`'s 80 GB cards; the arithmetic transfers, the ceiling does not.

**The oracle usually binds before VRAM does.** The formula above is a ceiling, not a
target. Find the real N empirically: run the pilot at N and 2N and compare
seconds-per-step. If 2N is not meaningfully faster per unit of work, the oracle is the
limit — add oracle CPUs (on `a100`, no `--gres`), not generator processes.

### When the runner owns the fan-out

Often the concurrency is not a bash loop but a flag the runner interprets —
`--max_workers` here, driving a `ThreadPoolExecutor` or a subprocess pool inside Python.
Then:

- **That flag is the packing parameter.** Size the job around it exactly as above; the
  `#SBATCH` lines and the flag must be chosen together, and a comment should say so.
- **Verify the runner's exit-code propagation yourself** — read the code. The bash
  pattern above makes failure handling visible; a runner hides it. In this repo
  `run_all()` returns a failure count that the runners turn into `SystemExit(1)`; that
  property is load-bearing and has been broken before.

**Array jobs** (`--array=0-9%4`) are the alternative when processes are *not* safe to
pack — independent scheduling, independent failure, but N holes to wait for. Prefer
packing when the processes fit; prefer an array when they each need a whole card.

## 6. Write the script

Every `.slurm` file in this repo carries, in this order:

```bash
#!/bin/bash
# <what this runs, and the exact command line to submit it, with an example>
#SBATCH --job-name=<method>_<task>
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=<measured>
#SBATCH --gres=gpu:1                   # omit entirely for a CPU-only job
#SBATCH --mem=<measured>G              # required: DefMemPerCPU is only 4000 MB here
#SBATCH --time=<measured x 1.5>        # pilot: <actual>; margin for <reason>
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/<job-name>/%j.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/<job-name>/%j.err

set -euo pipefail
```

`%u` expands to the username; `#SBATCH` lines do **not** expand `$USER` or any other
environment variable, and the directory must already exist or the job fails to start.

Then: env setup (absolute conda path, `PROJECT_ROOT`, `SCRATCH_ROOT`, `OUT_DIR`), an echo
block recording host / python / job id / output dir, and the run.

Requirements:

- `mkdir -p` the log directory before submitting, or SLURM silently drops the output.
- All large output under `/mnt/weka/$USER` — never in the repo, never in `$HOME`.
- `set -euo pipefail`, except around the measured run itself where a non-zero exit is a
  result you want to report rather than a crash; capture `rc=$?` and continue.
- A verification block at the end asserting the run's own invariant (row counts, budget
  consumed, expected files present) and exiting non-zero when it fails. A job that
  produced nothing must not exit 0.

## 7. After it runs

```bash
sacct -j <id> --format=JobID,JobName%20,State,Elapsed,Timelimit,AllocCPUS,ReqMem,MaxRSS,MaxVMSize
```

Feed the real numbers back into the script's `#SBATCH` comments so the next submission is
sized from evidence, and record them in the run's report (see the `reporting` skill).

## Checklist

- [ ] Partition is one of the four, set in `#SBATCH`, not on the command line
- [ ] Walltime, memory and CPUs each traceable to a measurement or a stated pilot
- [ ] `TotalCPU / (Elapsed × AllocCPUS)` checked on the pilot — a half-idle job completes
      cleanly and reports nothing wrong (§4)
- [ ] No `--cpu`-style flag trusted as a thread count without `ps` confirming it (§4)
- [ ] No tuning variable exported before reading what the library does when it is unset (§4)
- [ ] Concurrency limit identified as `min(cap / per-task, cards)` — not assumed to be the
      one that is easiest to see (§4)
- [ ] Independent GPU processes packed, or a reason written down for why not
- [ ] Packed jobs collect every child's exit code
- [ ] Log directory created; all large output under `/mnt/weka/$USER`
- [ ] Final verification block that can actually fail the job
