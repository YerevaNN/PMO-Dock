# Running the designed experiments on another machine

**Machine:** written on `arubani`, for use anywhere. **Date:** 2026-12-08.
**Status:** the mechanism is built and **verified on `arubani`** — `preflight.sh` passes
with 0 failures, the suite is green on job `500478` (107 passed), and both sweep scripts
were dry-run end to end with stub interpreters. It has **not** been exercised on a second
machine — by definition it cannot be from here. The first run elsewhere is the test.

The dry run is worth describing, because it is the only evidence that migrating 14
scripts did not break their preamble. Each script was run outside SLURM with the array
variables faked, `SCRATCH_ROOT` pointed at a temporary directory and both interpreters
replaced by `/bin/echo`:

```
machine: arubani  (profile: reinvent4/slurm/machines/arubani.env)
task:    lead   grid combinations [0,1)
tasks:   targets [parp1 fa7 5ht1b] x start mols [0 1]   delta 0.6   budget 1000
runner:  seeds [0 1 2]  max_workers=9 (wanted 18, VRAM cap 9)
FAIL: oracle died during startup   <- the stub, as intended
```

Everything machine-dependent resolves — profile, scratch override, output tree, split,
seeds, budget, worker cap — and the first thing to fail is the fake oracle. `sweep_array`
behaves the same, with hit's ten seeds and `parp1`.

`arubani` is blocked: another user's 16-task array holds all eight A100s under a 7-day
limit, with eight tasks still queued ahead of ours, and SLURM estimates **2026-12-15**
for every one of our five pending jobs. This document is what is needed to run the same
experiments somewhere else.

## What you have to change, and what you no longer do

| | before | now |
|---|---|---|
| scratch root, conda envs, interpreters, priors | hard-coded in the body of 14 scripts | one file: `reinvent4/slurm/machines/<name>.env` |
| `PROJECT_ROOT` | `$HOME/projects/PMO-Dock` | wherever `sbatch` was run from |
| `#SBATCH` partition, resources, log paths | hand-edited | **still hand-edited** — SLURM reads them before any shell runs |
| knowing you got it right | find out after the queue | `preflight.sh`, in about a second |

So the job is: **one profile file, then the `#SBATCH` blocks, then preflight.** Nothing
in a script body should need touching; if it does, that is a bug in this change.

## Procedure

### 1. Get the repo and the large files onto the machine

The repo is small. What is not in it, and must exist under the new scratch root:

| | where | how |
|---|---|---|
| REINVENT4 checkout + priors | `$SCRATCH/large-assets/reinvent4/` | `reinvent4/slurm/setup.slurm` |
| agent conda env | `$SCRATCH/envs/reinvent4/` | `reinvent4/slurm/setup.slurm` |
| oracle conda env | wherever the profile points | `benchmark/docking_oracle/` README |

Docking grids and `benchmark/actives.csv` are **in the repo** — nothing to fetch.

### 2. Write the machine profile

```bash
scontrol show config | grep ClusterName          # this is the profile's name
cp reinvent4/slurm/machines/template.env reinvent4/slurm/machines/<name>.env
$EDITOR reinvent4/slurm/machines/<name>.env
```

`_machine.sh` finds it by `ClusterName`, so once it is named correctly nothing has to be
exported at submission. `PMO_MACHINE=<name>` overrides for a one-off.

The template explains every field. The two that decide whether results are *comparable*,
rather than merely whether jobs run:

- **`PMO_ORACLE_PY`** — record the Open Babel version of that environment in a report.
  `arubani` has 3.1.0 while `start_oracle.sh` asks for 3.1.1 and warns that a pin
  mismatch changes docking scores. **Numbers from two machines with different Open Babel
  cannot be pooled**, and a leaderboard row must come from one machine.
- **`PMO_SCRATCH_ROOT`** — must be visible from every node a job can land on. A
  node-local disk will silently split results across nodes.

### 3. Adapt the `#SBATCH` blocks

These are the lines SLURM reads before any shell runs, so they cannot come from the
profile. Per script:

| directive | what to do | why it is what it is on `arubani` |
|---|---|---|
| `--partition=` | your partition | `a100` is the only usable one; `h100` is drained, and `all` spans it so a job there can land nowhere |
| `--output=` / `--error=` | your `PMO_LOG_ROOT` prefix | `%u` expands to the username, so no account name is baked into the repo |
| `--gres=gpu:1` | usually unchanged | one card serves a whole array task: job `500294`'s trace was 109 of 118 samples at 0 % utilisation, 4.5 GB of 40 |
| `--cpus-per-task=` | see below | 32 = the 128-CPU QOS cap ÷ 4 concurrent tasks |
| `--mem=` | **always set it explicitly** | `DefMemPerCPU` differs between machines (4000 MB here, 8192 on `yerevann-cluster`), so an implicit `--mem` silently tracks `--cpus-per-task` and halves |
| `--time=` | rescale from your own throughput | the numbers below are `arubani` measurements and do not transfer |
| `--array=…%N` | see below | the throttle, not the range |

**Sizing `--cpus-per-task` and the `%N` throttle.** Two caps bind at once and the
smaller wins:

```
concurrent tasks  =  min( per-user CPU cap / --cpus-per-task ,  GPUs available )
```

On `arubani` at 32 CPUs that is `min(128/32, 8) = 4`. Shrinking `--cpus-per-task` buys
nothing once the GPU count binds: at 8 CPUs it is `min(16, 8) = 8`, and the array would
run on a quarter of the cores for the same concurrency. If your machine has no per-user
cap, the GPU count alone decides.

**`%N` is per-array and cannot express a cap shared across arrays.** That is why the
three hit arrays below are `%1` each rather than `%4`: three arrays at `%4` would ask for
twelve concurrent tasks against a ceiling of four.

`preflight.sh` reports the real caps beside the profile's, so a resource block copied
from another machine is visibly wrong rather than quietly wasteful.

### 4. Preflight

```bash
bash reinvent4/slurm/preflight.sh
```

Read-only, no GPU, about a second. It checks the profile resolves; both interpreters
import what the runs need; Open Babel is present (and tells you to record its version);
the docking grids exist for every target in the split; the priors are there; scratch is
writable and has room; **every script's `--partition` is one the profile allows and
actually exists and is up**; and every `--output` is under the profile's log root. It
prints the machine's real QOS caps and `DefMemPerCPU` next to the profile's claims.

A missed `#SBATCH` edit is reported as a named list of scripts, which is the point: the
alternative is finding out after a queue.

### 5. Smoke run — before any sweep

```bash
sbatch reinvent4/slurm/smoke.slurm
```

Do not skip this to save time. In this repo, environment breakage — a missing Open
Babel, a torch/CUDA mismatch, an inert `--seed` flag — has cost more days than logic
bugs, and a green unit suite catches none of it. The suite itself is worth running too,
and is CPU-only:

```bash
sbatch benchmark/slurm/run_tests_arubani.slurm    # copy + adapt its #SBATCH block
```

## The experiments, in order

Exactly what is queued on `arubani`, with the array shapes it is queued at. Time limits
and throttles are `arubani` numbers; rescale both.

**A. Finish the hit grid — seeds 3–9 on the three validation targets.** The existing
grid (jobs `500294`/`500310`/`500367`/`500382`) covers seeds 0–2 on all three; the paper
fixes **ten** seeds for hit (§2.1). One array per target:

```bash
for T in parp1 fa7 5ht1b; do
  COMBOS_PER_TASK=1 SEEDS="3 4 5 6 7 8 9" ORACLE_NAME_OVERRIDE=$T \
    sbatch --array=0-11%1 --time=3:00:00 --job-name=rv4_hit_s39_$T \
    reinvent4/slurm/sweep_array.slurm hit
done
```

12 combinations × 7 seeds × 3000 calls per target. `ORACLE_NAME_OVERRIDE` is checked
against `benchmark/splits.py`, so a held-out target is refused rather than silently
tuned on.

**B. The lead generator sweep, two surviving points.**

```bash
sbatch --array=1,11%2 --time=7:00:00 --job-name=rv4_lead_sweep \
  reinvent4/slurm/lead_sweep_array.slurm
```

**C. The lead mechanism screen** — warm-up × `dock_gate` × `bucket_size`, 8 points
(`08-lead-mechanism-screen.md`):

```bash
GRID=lead/screen_hparams.yaml COMBOS_PER_TASK=1 \
  sbatch --array=0-7%4 --time=20:00:00 --job-name=rv4_lead_screen \
  reinvent4/slurm/lead_sweep_array.slurm
```

20 h because lead is duplicate-bound, not docking-bound: job `500416` measured 0.344
calls/s aggregate and **failed on walltime** at the script's 7 h default.

**D. Then, and only then, Phase 2** — 56 test runs: hit 20 (2 targets × 10 seeds), lead
27 (9 tasks × 3 seeds), spec 9 (3 antitargets × 3 seeds). These are gated on A–C, because
the configuration they freeze comes from them, and `phase2_*.slurm` refuses to run until
`BEST_HPARAMS.md` is filled in (`p2_assert_frozen_config`) and refuses any task that is
not in the test split (`p2_assert_test_task`).

## What preflight does not check

1. **That the oracle docks correctly.** It checks imports and binaries, not output. The
   smoke run is what checks that, and the docking oracle **does not reproduce at a fixed
   seed** (`04-resource-utilisation.md`) — so a difference between machines is not by
   itself evidence of a broken port.
2. **Walltime and memory sizing.** Every `--time` and `--mem` here is an `arubani`
   measurement. On different hardware they are guesses until one task finishes.
3. **That results from the two machines are comparable.** They are not, unless Open
   Babel matches. Preflight prints the version and tells you to record it; it cannot
   know what the other machine used.
4. **Anything about the other four methods.** `saturn`, `genmol`, `genetic_gfn` and
   `genetic_chemllama` have no machine profiles and are not covered. `genetic_gfn`'s and
   `genetic_chemllama`'s launchers remain unported (`09-`, `10-`).

## Open items

1. **Untested on a second machine.** Everything here is verified on the machine it was
   written for, which is the weakest possible test of a portability change. Expect the
   first real port to find something.
2. **The five jobs are still queued on `arubani`.** If they are run elsewhere, cancel
   them here rather than letting both run — two machines writing the same
   `BEST_HPARAMS.md` row from different Open Babel versions is the failure this whole
   document is trying to prevent.
3. **Only `reinvent4/slurm/` is ported.** `benchmark/slurm/`'s probes still carry
   `arubani` `#SBATCH` blocks; they are diagnostics, not experiments, and were left.

## Do the queued `arubani` jobs still run correctly? (verified 2026-12-08)

The user chose to leave `500428`, `500437`, `500438`, `500439` and `500444` queued here as
well. They were submitted between 2026-12-05 and 2026-12-07, against earlier trees, and
this change rewrote fourteen launchers under them. Two separate questions, both answered
by measurement rather than by reading.

### 1. The `.slurm` edits cannot reach them — proven, not assumed

`sbatch` copies the batch script into SLURM's spool at submission; the job runs that copy.
That is the standard behaviour, but the whole answer rests on it, so it was tested rather
than cited. A one-line CPU job was submitted **held**, its file on disk edited, then
released:

```
submitted 500480 on hold
file on disk now says: echo "SCRIPT VERSION: EDITED AFTER SUBMISSION"
released
--- what actually ran ---
SCRIPT VERSION: ORIGINAL (as submitted)
```

So every queued job runs the launcher text as it was when submitted. The machine-profile
migration, `_machine.sh`, the removed inline paths — none of it is visible to them.

### 2. What they DO read live, and whether it changed

The spooled script still invokes the runners, configs, grids and plugins **from the
working tree** at run time. That is the real exposure. Taking each job's submission time
and the commit that was `HEAD` then:

| job | tree at submission | live-read files changed since |
|---|---|---|
| `500428` (lead sweep) | `cf53e96` | `comp_pmodock.py`, `runner_common.py`, `reinvent_lead_runner.py`, `lead/hparams.yaml`, `splits.py` |
| `500437/8/9` (hit) | `2361e32` | `comp_pmodock.py`, `splits.py` (the lead files it does not read) |
| `500444` (lead screen) | `4fc9fa0` on disk | `splits.py`, and a comment in `lead/hparams.yaml` — it reads `screen_hparams.yaml` |

`benchmark/splits.py`'s change is purely additive (three functions and a CLI; no existing
constant touched). `reinvent4/lead/hparams.yaml`'s is **comment-only** — the stale
"90 runs" cost figure — and changes no grid axis.

`500428` is the one with real exposure: the entire `dock_gate` and warm-up-stage change
(`4fc9fa0`) landed *after* it was queued, in three files it executes.

### 3. The differential

Reading the code says the new features are inert when unconfigured. That is what the code
was designed to do, which is exactly why it is not evidence. So the configs `500428` will
actually write were rebuilt in both trees — `git archive` of `cf53e96` and of `HEAD`,
same grid (`lead/hparams.yaml`), same two points (exp-1, exp-11), same runner mutations:

```
3452  old.json      (tree as submitted)
3452  new.json      (tree as it is now)
diff  -> IDENTICAL

exp-1  | stages: 1 | sigma: 128 | batch: 32 | budget: 1000 | max_steps: 6400 | dock_gate: <absent>
exp-11 | stages: 1 | sigma: 128 | batch: 32 | budget: 1000 | max_steps: 6400 | dock_gate: <absent>
```

One stage, no `dock_gate` key, unchanged budget and step cap. `_gated()` returns an empty
set at `dock_gate <= 0.0`, and `_write_gate_stats()` returns before opening a file on the
same condition — so a gate-off run does not even gain a stray `gate_stats.json`.

Both suites were then run on this machine: **job `500479`, 107 passed** (benchmark) and
**job `500481`, 215 passed** (reinvent4) — the latter submitted through the *migrated*
`tests.slurm`, so it verifies the profile mechanism inside a real SLURM job at the same
time.

**Conclusion: the five queued jobs are unaffected.** If they run here, they run the
launcher text they were submitted with and produce the same configs they would have
produced on 2026-12-05.

One thing this does NOT cover: if the experiments are *resubmitted* here later, they will
pick up the new launchers and need the `#SBATCH` blocks to still say `a100` — which
`preflight.sh` checks, and which it currently passes.
