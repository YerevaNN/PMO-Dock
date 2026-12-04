# What the sweep jobs actually use, and what the cluster actually limits

**Machine:** `arubani` (see `../MACHINES.md`). 2026-12-04.

**Status: measured.** Every number below is `verified on job 500310`, `500294`, `500323`
or `500325`, named per claim. One recommendation is applied to
`reinvent4/slurm/sweep_array.slurm`; **nothing has been re-submitted**, so the new shape
is designed and not yet run.

The question that started this: the array was holding eight A100s that looked idle while
one task queued on CPUs, and the reservation per task looked larger than the work in it.
Both turned out to be true, and the second one has an answer that is not the obvious one.

---

## 1. The jobs used 54.5% of the CPUs they reserved

`TotalCPU` is CPU-time consumed; `Elapsed × AllocCPUS` is CPU-time held.

```bash
sacct -j 500310 --format=JobID,State,Elapsed,AllocCPUS,TotalCPU
```

| Task | Elapsed | AllocCPUS | TotalCPU | utilisation |
|---|---|---|---|---|
| `500310_3` | 1:01:57 | 16 | 8:59:55 | 54.5% |
| `500310_4` | 0:58:50 | 16 | 8:40:35 | 55.3% |
| `500310_5` | 0:58:46 | 16 | 8:38:42 | 55.2% |
| `500310_6` | 1:01:31 | 16 | 8:55:33 | 54.4% |
| `500310_7` | 1:14:08 | 16 | 10:42:12 | 54.2% |
| `500310_8` | 1:09:02 | 16 | 10:04:46 | 54.8% |
| `500310_9` | 1:02:05 | 16 | 9:05:31 | 54.9% |
| `500310_10` | 1:09:49 | 16 | 10:01:46 | 53.9% |

Eight tasks inside 1.4 percentage points of each other — not noise, a constant. The array
held 128 CPUs, which is the whole per-user ceiling, and worked about 70 of them.

**This was invisible because `TotalCPU` is in none of the `sacct` lines this repo's skill,
scripts or reports use.** A half-idle job completes normally and reports nothing wrong.
That omission is now fixed in `.claude/skills/experiment-design/`.

### Cause 1 — `--cpu 2` does not mean two cores

`ps` inside a running task:

```
PID      %CPU  COMMAND
1184514  97.0  qvina02
1184470  96.6  qvina02
1184463  87.0  qvina02
1184505  86.5  qvina02
1184481  84.3  qvina02
1184506  84.0  qvina02
1184516  78.0  qvina02
1184534  25.0  qvina02
```

Eight docking processes, each launched `--cpu 2` (`docking.py:173`, `NUM_CPU_DOCK`
defaults to 2), each using **about one core**. Total across every process we owned:
**699% of the 1600% reserved**, and `Cpus_allowed_list` confirmed the cgroup had bound us
to exactly 16 logical CPUs (`72-79,200-207`), so nothing was escaping the allocation.

The reason is structural rather than a Vina quirk: a hit target docks at
`exhaustiveness 1` (`docking.py:31`, `DEFAULT_HIT_EXHAUSTIVENESS`). One Monte-Carlo run
is one piece of work, and there is no second piece to give a second thread. So on every
hit job ever run on this machine, half the docking reservation was held and idle.

**Spec is different and is not covered by this measurement.** `6nzp` and the antitargets
dock at `exhaustiveness 8`, where `--cpu 2` plausibly does use two cores. Measure before
assuming the same 2× slack is there.

### Cause 2 — the launcher overrode a measured default with a guess

`sweep_array.slurm` exported:

```bash
export MAX_CONCURRENT_DOCKING=$(( SLURM_CPUS_PER_TASK / NUM_CPU_DOCK ))   # = 1.0x cores
```

The oracle's own default, when that variable is unset
(`benchmark/docking_oracle/docking.py:_default_max_concurrent`), is **1.5× cores**, and
its docstring records the measurement behind it: *"throughput measured flat from ~1.3x to
~2.5x node demand, and on a 96-CPU oracle service 1.5x beat 1.0x by 23% at five clients
with no loss at ten."*

The launcher silently replaced that with a worse value. The export is now removed, and
the general lesson is in the skill: **read what the library does when a tuning variable
is unset, before exporting it.**

---

## 2. The GPUs were doing essentially nothing

From job `500294`'s own 60-second trace
(`slurm_logs/reinvent4_hit_sweep/500294.gpumem.csv`, 118 samples):

| | |
|---|---|
| Samples at **0%** GPU utilisation | **109 of 118** |
| Peak utilisation | 11% |
| Memory in use | 4.3–5.5 GB of 40,960 MB |

That trace is from the *heaviest* configuration we have run — 4 runner workers in one
allocation. A single A100 was carrying four REINVENT4 runs on ~1.3 GB each and sitting
idle between oracle calls, which is exactly what §5 of the experiment-design skill
predicts for a job blocked on an HTTP docking service.

---

## 3. The correction to the obvious fix

The obvious reading of §1 is "reserve fewer CPUs per task". **On this array that buys
nothing**, and working out why is the useful part.

Two limits bind the array simultaneously:

| Limit | Concurrent tasks at 16 CPUs | at 8 CPUs |
|---|---|---|
| QOS `normal`, `cpu=128` per user | 8 | 16 |
| 8 A100s on the node, `--gres=gpu:1` per task | 8 | **8** |

At 16 CPUs the two coincide at 8, which is why the shape looked balanced. Halving
`--cpus-per-task` moves the CPU limit to 16 but the **GPU count still pins concurrency at
8** — so the array would run exactly as wide on half the cores. Strictly worse.

The binding constraint is `min(128 / cpus-per-task, 8)`, and the only way past 8
concurrent grid combinations is **to stop giving each combination its own card**. §2 says
that is nearly free.

### The shape now in `sweep_array.slurm`

| | was (array 500310) | now |
|---|---|---|
| Array size | `--array=3-11`, 1 combination/task | `--array=0-3`, **3 combinations/task** |
| `--cpus-per-task` | 16 | **32** |
| `--mem` | 24G | 40G |
| `--gres` | `gpu:1` × 8 tasks = **8 cards** | `gpu:1` × 4 tasks = **4 cards** |
| Runner `--max_workers` | 3 | 9 (one per run in the task) |
| `MAX_CONCURRENT_DOCKING` | exported, 8 slots | unset → oracle default, **~24 slots** |
| CPUs held | 128 | 128 |
| Combinations in flight | 8, then a second wave | **all 12, one wave** |

Same 128 cores — the cap does not move and nothing tries to route around it. The gain is
that those cores now have ~96 docking slots behind them instead of 64, the 12-combination
grid finishes in one wave instead of two, and four A100s are released.

`COMBOS_PER_TASK=1 sbatch --array=0-11 ...` still reproduces the old shape.

**Not verified.** The projection "if throughput tracks slots" is the same assumption that
was wrong once already — four workers bought 1.89×, not 4× (job `500294`). `--time` is
set at 3× the projection for that reason, and the script now prints the `sacct` line for
the utilisation check at the end of every task.

---

## 4. The finding that outranks all of the above

Deciding whether `NUM_CPU_DOCK` could drop from 2 to 1 needed a determinism probe. The
comment at `docking.py:164` says the change was left undone because this repo had no such
probe. Job `500323` ran one — 16 ligands, fixed seed, `--cpu 1` against `--cpu 2` — and
the scores differed. **That probe was not interpretable**, because it never ran the same
setting twice: a difference between two settings means nothing without knowing what a
difference between one setting and itself looks like.

Job `500325` added the control
(`benchmark/slurm/probe_num_cpu_dock.slurm`, 16 ligands, `seed=0`, two targets):

| Comparison | parp1 (exh. 1) | 6nzp (exh. 8) |
|---|---|---|
| **CONTROL** — `--cpu 1` vs `--cpu 1` | 11/16 changed, mean \|Δ\| **0.175**, max 1.0 | 6/16 changed, mean \|Δ\| **0.144**, max 1.5 |
| **TREATMENT** — `--cpu 1` vs `--cpu 2` | 8/16 changed, mean \|Δ\| **0.200**, max 1.2 | 7/16 changed, mean \|Δ\| **0.144**, max 1.6 |

The treatment effect is entirely inside the control noise. Two conclusions, and the
second matters far more than the first:

1. **`--cpu` is exonerated.** `NUM_CPU_DOCK` can be changed without breaking
   comparability — not because the change is safe, but because the comparability it would
   break does not exist. It is left at 2 regardless, since §3 shows there is nothing to
   gain from moving it.

2. **The docking oracle does not reproduce at a fixed seed.** Two identical runs disagree
   on 38–69% of molecules, by a mean of ~0.15 and up to **1.5 kcal/mol**.

### The prime suspect, read but not tested

`DockingOracle.gen_3d` (`docking.py`) shells out to:

```
obabel -:<SMILES> --gen3D -O ligand.mol
```

**with no seed.** Open Babel's `--gen3D` runs a stochastic conformer search, so each call
can hand QuickVina a different starting geometry. QuickVina's `--seed` fixes its own
Monte-Carlo sampling and nothing upstream of it. Temp files are per-thread and per-index
(`ligand_{tid}_{idx}.mol`) and the temp directory is per-oracle-instance, so a filename
collision is ruled out as the cause.

**This is a hypothesis from reading the code, not a measurement.** It has not been tested.

### What it does and does not invalidate

- **It does not invalidate the hit sweep.** The noise is identical across grid arms, so
  it does not bias a comparison between them. It inflates the variance, which means the
  existing open question — "is a 3-seed ranking stable enough to pick a winner from?" —
  is now known to have an extra noise source in it, and should be answered off the
  measured spread rather than assumed.
- **It does break per-run reproducibility.** Re-running a seed does not reproduce its
  `history.csv`. No report should claim it does.
- **It affects every method in the repo**, not REINVENT4 — `saturn/`, `genmol/`,
  `genetic_gfn/` and `genetic_chemllama/` all score through the same oracle.

This needs its own investigation and is **not** addressed by anything in this report.

**Followed up 2026-12-05 in `reports/2026-12-05-oracle-determinism/`.** The hypothesis
was right: `gen_3d` is the only unseeded stage, and qvina02 at a fixed seed and a fixed
`.mol` is exactly reproducible (0/16 moved, both targets, jobs `500350` and `500353`).
Open Babel cannot be seeded by any route; a seeded RDKit ETKDGv3 backend makes the oracle
reproduce end to end (0/16, job `500354`) and is 5-13% *faster*. It is implemented behind
`DOCKING_GEN3D_BACKEND` and **off by default**: the decision taken on 2026-12-05 was to
keep `obabel`, so comparability with every existing number is preserved and the oracle
**remains non-reproducible at a fixed seed in normal use** — now as documented behaviour
rather than an open bug. The rdkit path is opt-in, and with `05-oracle-saturation.md`
putting the throughput ceiling at ~16 calls/s regardless of job shape, its 5-13% is the
only measured throughput lever on this oracle — currently untaken.

---

## 5. Noticed in passing, not acted on

A process of this account's has been running **outside SLURM** since 2026-11-26,
consuming a full core continuously for over eight days:

```
PID 4130075  gor  .venv/bin/python -   started Thu Nov 26 13:36:52  99.6% CPU
cwd: /auto/home/gor/projects/phyexp
cgroup: /user.slice/...  (a login session, not a job)
Cpus_allowed_list: 0-255   (unbound)
```

It is from a different project, it is not in any job, and it is not bound to an
allocation. Left alone — killing another piece of work is the user's call, not this
report's.

---

## Files changed

| File | Change |
|---|---|
| `reinvent4/slurm/sweep_array.slurm` | 3 combinations/task, 32 CPUs, 9 workers, `MAX_CONCURRENT_DOCKING` export removed, utilisation check printed |
| `benchmark/tests/probe_num_cpu_dock.py` | **new** — the determinism probe |
| `benchmark/slurm/probe_num_cpu_dock.slurm` | **new** — runs it three times, with the control |
| `.claude/skills/experiment-design/SKILL.md` | **new §4** — the utilisation audit, the two causes, shrink-vs-fill, and when the card is not the scarce resource; `DefMemPerCPU` corrected 8192 → 4000 |
| `.claude/skills/experiment-design/references/slurm-resources.md` | `TotalCPU` added to the `sacct` line; measured utilisation table; the per-user cap |
