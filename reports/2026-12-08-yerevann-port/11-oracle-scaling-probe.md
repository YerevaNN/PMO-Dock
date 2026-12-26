# Does docking throughput scale with cores? The saturation probe, ported and run

**Machine:** yerevann-cluster (see `reports/MACHINES.md`)
**Date:** 2026-12-09
**Status:** submitted — jobs 432171 / 432172 / 432173 running. **No scaling number yet.**

## Why

`10-sweep-resource-utilisation.md` resized the spec sweep to 6 workers on 128 CPUs on the
user's instruction. That shape rests on an assumption nothing had measured: **that docking
throughput scales from 64 to 128 cores.** `benchmark/slurm/oracle_saturation.slurm` was
written to answer exactly this class of question and had never been run here.

## What was ported

The probe carried `arubani` throughout, which is the open item `00-overview.md` records
against `benchmark/slurm/`'s diagnostics.

| Was | Now | Why |
|---|---|---|
| `--partition=a100` | `--partition=research_cpu` | `a100` does not exist here |
| `/nfs/dgx/raid/chem/%u/...` logs | `/mnt/weka/%u/...` | `/nfs/dgx` is arubani's node-local RAID |
| `PROJECT_ROOT=$HOME/projects/PMO-Dock` | `_machine.sh` | that checkout does not exist here |
| `ORACLE_PY=$HOME/miniforge3/envs/genmol/...` | `_machine.sh` → `PMO_ORACLE_PY` | this account has no `$HOME/miniforge3` |
| "the whole QOS cap (cpu=128 per user)" | corrected | **there is no per-user CPU cap here** (`PMO_QOS_CPU_CAP=0`) |
| local `PYTHONPATH` / `PATH` re-exports | removed | they narrowed what `_machine.sh` sets |

A `proposed-shape` load point (6 clients × batch 64) was added beside the existing
`sweep-shape` (3 × 64), so the current and proposed sweep shapes are measured side by side
at every core count.

## A defect the probe found in its first three seconds

**Job 432161 failed, and it failed in the way that matters.**

The oracle builds its per-dock scratch at `$OUT_DIR/tmp/<t>/tmp<i>`
(`benchmark/docking_oracle/docking.py:239`) and **`OUT_DIR` defaults to `/tmp`**. On this
machine `/tmp/tmp` is not writable by this account, so all eleven receptors failed to
initialize:

```
Error initializing 7uyt: [Errno 13] Permission denied: '/tmp/tmp/1796844660.6822'
...
Oracle service ready: 0 targets initialized
```

The probe then ran anyway. `/health` returned 200 — it reports the *process*, not the
receptors — so the startup gate passed, and each load point collected 160 `HTTP 400`
responses and timed them as if they were docking:

```
clients-1,1,64,64,128,0.01,14311.215,0.0001,0.0,0.01,2
```

14,311 calls/s. **A throughput measurement of an oracle that had nothing loaded.**

**Why nothing caught it.** Every sweep launcher exports `OUT_DIR` for the *runner*, and the
oracle picks the same variable up by accident. This probe has no runner, so it was the
first script to run the oracle without one — the defect was latent in every launcher's
environment and visible in none of them.

**Fixed** in `benchmark/slurm/oracle_saturation.slurm`: `export OUT_DIR="$OUT"`, plus a
startup gate that fails loudly when the target this run will post to is not in `/targets`.
The gate is the part worth keeping — a healthy-but-empty oracle produced plausible CSV, and
only a check on the receptor would have stopped it.

## What is running

| Job | CPUs | Partition | Target |
|---|---|---|---|
| 432171 | 32 | `research_cpu` | `7uyt` |
| 432172 | 64 | `research_cpu` | `7uyt` |
| 432173 | 96 | `research_cpu` | `7uyt` |

`TARGET=7uyt CALLS=160`, twelve load points each.

**`7uyt`, not `6nzp_7uyt`.** The oracle's endpoint is `/predict/<receptor>`; the composite
is a *task* name the runner splits into two calls — `6nzp` (1 dock) and `7uyt`
(`ANTITARGET_DOCK_REPEATS=3` docks, both at exhaustiveness 8). `7uyt` is ~3/4 of a spec
call's docking work and is the right single receptor to scale-test.

**32 / 64 / 96, not 64 / 128.** `scontrol show partition research_cpu` gives
**`MaxCPUsPerNode=96`** — a CPU-only job cannot have 128 cores on this partition. (`research`
and `research8` are `UNLIMITED`, so the 128-CPU *sweep* is unaffected; only the CPU-only
probe is capped.) Three points across a 3× span measure the **shape** of the curve, which is
what the decision needs: linear through 96 makes 128 a short extrapolation; flat by 96 kills
the resize outright and saves a 10 h wave.

**This is still an extrapolation to 128 and is to be reported as one.**

## How to read the result

The probe prints its own guide. The decisive comparison is `proposed-shape` (6×64) at 96
CPUs against `sweep-shape` (3×64) at 64 CPUs, in calls/s; and across the three jobs,
whether calls/s rises in proportion to cores at all.

- throughput flat from some point on → that is the ceiling
- `load1 >= CPUS` at the knee → CPU-bound; more cores help
- `load1 << CPUS` at the knee → **not** CPU-bound; something inside the oracle serialises,
  and the 128-CPU resize is wrong

Results land in `/mnt/weka/$USER/results/probes/oracle_saturation/<jobid>/`.

---

# The `OUT_DIR` default, fixed properly

**Date:** 2026-12-09 · **Status:** done, verified on jobs 432200 and 432203.

Fixing the probe alone left the trap in place for the next script. Fixed at source on the
user's instruction.

## What was actually wrong

`/tmp` is `drwxrwxrwt` and **`/tmp/tmp` is not a path this code owns** — it is a fixed name
under a world-writable root, so the first account on a node to create it owns it and every
other account gets `EACCES` for the life of that node. On the submit host `/tmp/tmp` happens
to be ours (created 2026-10-30); on `gpu08` it is not. That is the whole defect: not a
missing directory, a **squattable** one.

Note what this means for the diagnosis — the failure is **per node and permanent**. Any node
where someone else got there first fails every oracle this account starts on it, forever,
and the symptom is a sweep task that dies at startup for no reason visible in its own log.

## The fix

`benchmark/docking_oracle/docking.py:_make_temp_dir`:

| Case | Before | After |
|---|---|---|
| `DOCKING_TMP_DIR` set | used | **unchanged** |
| `OUT_DIR` set (every launcher) | `<OUT_DIR>/tmp/<t>/tmp<i>` | **unchanged**, but a failure to create it raises an error naming `OUT_DIR` and `DOCKING_TMP_DIR` instead of a bare `PermissionError` |
| neither set | `/tmp/tmp/<t>/tmp<i>` — fixed, squattable | `tempfile.mkdtemp(prefix="pmo-dock-")` — unique, 0700, unsquattable |

`benchmark/docking_oracle/oracle_app.py`:

- `initialize_oracles` **refuses to start** when *every* target fails, listing each failure
  and pointing at `OUT_DIR`. A per-target failure is still tolerated — one bad receptor must
  not deny the other ten — but an oracle holding nothing can serve no request it will ever
  be sent. The launchers' existing "oracle died during startup" gate catches it.
- `/health` gains `failed_targets` and reports `status: "degraded"` on a partial load. The
  old `/health` could not express the difference between eleven receptors and zero, which
  is why the probe sailed past it. No caller reads the status string (checked); the
  launchers use `curl -fsS`, which only sees the 200.

## Verification

`benchmark/tests/test_docking_scratch_dir.py`, 8 tests. **Job 432200**, two halves:

- **Against the pre-fix tree** (`git archive HEAD`, since the fix is uncommitted):
  **6 failed, 2 passed.** The 2 that pass are the `OUT_DIR`-honoured cases — they exist to
  pin that the path every launcher takes did *not* change, so passing is correct.
- **Against the working tree**: **258 passed, 1 skipped, 2 failed** — the two known
  pre-existing untracked-`saturn` failures, unchanged.

A test that passes against the defect it names proves nothing, hence the first half.

**Job 432203 — a real oracle, which the unit tests cannot reach** (they mock
`DockingOracle` entirely). This mattered because arrays 429068/429069 still had pending
tasks that would import this code at launch:

```
status:           healthy
loaded targets:   11 ['4l00','5ht1b','5khw','5ut5','6nzp','7uyt','7uyw','braf','fa7','jak2','parp1']
failed targets:   {}
/predict/7uyt  ->  {"count":2,"scores":[-2.4,-4.7],"target":"7uyt"}
scratch:          /mnt/weka/.../432203/tmp/1796845547.8859/tmp0
```

11/11 receptors, a real dock scoring, and scratch under `OUT_DIR` exactly as before.
**The pending array tasks are safe.**

## One thing worth knowing for next time

`reinvent4/slurm/_machine.sh` sets `set -euo pipefail` in whatever shell sources it. Job
432192's verification script expected a non-zero pytest in half 1 and was killed by it
before half 2 ran. Any script that sources the profile and then tolerates a failure needs
`set +e` after the source.

---

# Result: throughput scales with cores, but sublinearly

**Date:** 2026-12-10 · **Status:** measured. Jobs 432171 / 432172 / 432173, all COMPLETED.

| Job | CPUs | Node | Wall | **Peak calls/s** | per CPU |
|---|---|---|---|---|---|
| 432171 | 32 | gpu08 | 28:44 | 0.921 | 0.0288 |
| 432172 | 64 | gpu08 | 20:03 | 1.359 | 0.0212 |
| 432173 | 96 | gpu04 | 15:58 | 1.865 | 0.0194 |

`TARGET=7uyt`, `CALLS=160`, eleven load points each, **zero failed batches** anywhere.

| Step | cores | throughput | exponent |
|---|---|---|---|
| 32 → 64 (same node, back to back) | ×2.00 | **×1.48** | 0.56 |
| 64 → 96 | ×1.50 | ×1.37 | 0.78 |
| 32 → 96 | ×3.00 | ×2.03 | 0.64 |

**The answer to the question that was asked: cores do convert into throughput — the curve
is nowhere near flat — but sublinearly. 64 → 128 should be expected to give about ×1.5,
not ×2.** The cleanest step is 32 → 64, which ran on the same node twenty seconds apart;
it gives an exponent of 0.56, and 2^0.56 = 1.48.

## What that does to the resize

| | tasks | per task | wall | core-hours |
|---|---|---|---|---|
| Current (3 workers, 64 CPU) | 24 | ~5.0 h | **~9.9 h** (two waves under the 14-card cap) | **~7,600** |
| Proposed (6 workers, 128 CPU) | 12 | ~6.7 h | **~6.7 h** (one wave) | **~10,300** |

The resize still wins, but **not for the reason the doubling suggests, and not for free.**
The win is about **cards, not cores**: halving the task count fits the whole grid in one
wave under the 14-card QOS. The price is **+36% core-hours on a shared partition to save
a third of the wall clock.** If the queue is busy, the 64-CPU shape is the considerate one.
`--time=11:00:00` covers the ~6.7 h comfortably.

## Two secondary findings

**More workers alone buy nothing.** `proposed-shape` (6 clients) against `sweep-shape` (3):
+4.7% at 64 CPUs, +0.4% at 96, −1.9% at 32. The oracle is already saturated at three
workers, so cores are the only lever — which is exactly what `10-` inferred from the grid's
98.5% CPU efficiency, now measured directly.

**Slot starvation is real.** `batch-8` (32 molecules in flight) was the slowest point at
every core count. At 96 CPUs a single client could not fill the slots at all: 1.343 calls/s
against 1.801 at two clients. This is the same effect as the grid's 8% `batch_size=32`
penalty.

## Two things this measurement cannot support

**The process-count instrument is unusable here, and its reading guide is wrong on this
machine.** `count_of` uses `pgrep -u $USER`, which counts *every* process this account owns
on the node — including the spec grid's own tasks. At 96 CPUs it reported `qvinaP = 120`
against an expected 72 slots. Likewise `load1` is read from `/proc/loadavg`, which is
node-wide: the 64-CPU job reported a mean load of ~96 on a 224-core node it did not own.
So the probe's own rule — *"`load1 >= CPUS` at the knee → CPU-bound"* — **cannot be applied
on a shared node.** It was written for arubani, where a 128-CPU per-user QOS meant nothing
else of ours could run alongside. Only `calls_per_s`, which each client measures for itself,
is trustworthy here.

**Absolute throughput does not transfer to the sweep.** The probe scores 16 built-in small
drug molecules; the sweep scores what REINVENT4 generates, and `gen_3d` cost scales with
molecular complexity. The probe's 1.298 calls/s at the sweep's own shape against the sweep's
measured 0.504 is that difference, not a contradiction. **Only the ratios across core counts
are used above** — which is what the probe's own arm 4 exists to correct, and arm 4 was not
run (it needs `SMILES_FILE` pointed at a real `history.csv`).

**128 itself remains unmeasured**, because `research_cpu` has `MaxCPUsPerNode=96`. The ×1.5
above is an extrapolation from a measured exponent over a 3× span, not a measurement.

---

# Decision: the resize is rejected; the spec shape stays at 3 workers / 64 CPUs

**Date:** 2026-12-10 · **Decided by:** the user, on the costing above.

The ×1.5 scaling is real and the one-wave argument holds, but **+36% core-hours on a
shared partition to save a third of the wall clock is not a trade worth making here**:
wall clock is not the scarce resource on this machine, and 12 tasks × 128 CPUs would hold
1536 of the research partition's 1792 cores while they ran.

`reinvent4/slurm/sweep_array.slurm` is back to the shape arrays 429068/429069 actually ran:

```
COMBOS_PER_TASK=1 SEEDS="0 1 2" PORT_BASE=5100 ORACLE_NAME_OVERRIDE=6nzp_7uyt \
  sbatch --array=0-11%7 --cpus-per-task=64 --mem=24G --time=7:00:00 \
  --job-name=rv4_spec_sweep reinvent4/slurm/sweep_array.slurm spec
```

**What is kept, and why it was worth the three jobs.** The rejected alternative stays in
the launcher with its numbers — the knee, the exponent and the price — not just the verdict.
A conclusion alone would have to be re-measured to be re-opened; the exponent makes it
re-decidable from the comment if the queue ever empties or the card cap changes.

Three things the probe established that outlive the decision:

1. **Cores convert into throughput sublinearly, exponent ≈ 0.56.** Previously unmeasured
   on this machine, and it is the number any future "should this job get more cores?"
   question needs.
2. **More workers per task buy nothing** (+4.7% / +0.4% / −1.9% at 64 / 96 / 32 CPUs). The
   oracle saturates at three. `10-` inferred this from 98.5% CPU efficiency; it is now
   measured directly, so `COMBOS_PER_TASK` is a packing knob, not a throughput knob.
3. **The `OUT_DIR` defect**, which was costing nothing visible only because every launcher
   exported the variable by accident.

**What did not change at any point:** `--mem=24G`. The peak is the oracle's receptors, one
oracle per task whatever the worker count, so memory never tracked the decision.

## Net effect on the tree

| File | Change |
|---|---|
| `reinvent4/slurm/sweep_array.slurm` | spec recipe **unchanged from what ran**; stale "QOS cpu cap = 128" corrected; measurements and the rejected alternative recorded |
| `benchmark/slurm/oracle_saturation.slurm` | ported off arubani; `OUT_DIR` set; target-loaded startup gate; `proposed-shape` load point |
| `benchmark/docking_oracle/docking.py` | `OUT_DIR` default no longer a squattable `/tmp/tmp`; named error on failure |
| `benchmark/docking_oracle/oracle_app.py` | an oracle with zero receptors refuses to start; `/health` reports `failed_targets` |
| `benchmark/tests/test_docking_scratch_dir.py` | 8 tests, 6 proved to fail against the pre-fix tree |

The behaviour of every sweep that has run or is running is **unchanged**. The only
executable changes are in the oracle's scratch handling and startup, verified on job 432203.
