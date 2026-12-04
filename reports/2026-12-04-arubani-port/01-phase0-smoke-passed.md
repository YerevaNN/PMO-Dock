# Phase 0 smoke — PASSED, job 500290

**Machine:** `arubani` (see `../MACHINES.md`). Job ids `500287`–`500292` are from that
cluster's SLURM and are not comparable with the `37xxxx` ids in
`../2026-10-30-reinvent4-integration/`, which are `yerevann-cluster`'s.

**REINVENT4 has now run.** Before 2026-12-04 it never had, on any machine: `370454`
failed in 17 s during config validation and `374914` was cancelled in the queue without
ever being allocated. Every number in this file is the first of its kind.

## The gate

`04-experiment-plan.md` lists five pass criteria. All five hold.

| Criterion | Result |
|---|---|
| Job exits 0 via `BudgetExhausted`, not a crash | **PASS** — `rc=0`; log shows `Received exception ('300 oracle calls reached budget 300'): saving checkpoint and then terminate`, i.e. the `StageInterruptedControlled` path |
| `history.csv` has exactly 300 data rows | **PASS** — 300 rows, and 300 *distinct* SMILES, so the budget counter and the history agree on what one call is |
| Columns match Saturn's; `task_metrics.py` works unmodified | **PASS** — `compute_binary_hits` + `metric_hit_rate` ran on the real history with the real `hit.parp1` constraints and returned **7.67 %** |
| Checkpoint and summary CSV written | **PASS** — `agent.chkpt` (23 MB), `summary_1.csv` (35 KB) |
| Walltime and peak GPU memory recorded | **PASS** — below |

Checked by `reinvent4/tools/verify_phase0.py`, which the job runs itself; the verdicts
above are its output, not an eyeball. The checkpoint's existence is the evidence for the
first criterion as much as the exit code is: `Handler.__exit__` writes it on the graceful
path only.

## The run

| | |
|---|---|
| Job | `500290`, partition `a100`, node `dgx` |
| Config | `reinvent4/configs/hit.json`, unmodified |
| Task | `hit.parp1`, `--reward_type geam`, seed 0 |
| Budget | 300 oracle calls |
| Oracle | QuickVina over HTTP on `127.0.0.1:5050`, started inside the same allocation from `$HOME/miniforge3/envs/genmol`; parp1 exhaustiveness **1** |
| Allocation | `--cpus-per-task=32 --mem=64G --gres=gpu:1`; `NUM_CPU_DOCK=2`, `MAX_CONCURRENT_DOCKING=16` |
| Output | `/nfs/dgx/raid/chem/gor/results-smoke/reinvent4/hit/2026-12-04/exp-0/parp1/seed-0/` |

`results-smoke/` is deliberately not `results/`, so a smoke run never lands among
benchmark numbers.

## The sizing numbers

These are what Phase 0 existed to produce. **All from job `500290`, budget 300, parp1,
one run, `--max_workers 1`.**

| Quantity | Measured |
|---|---|
| Wall-clock, whole job | **1 m 49 s** (`sacct` `Elapsed=00:01:49`) |
| Wall-clock, runner only | **105 s** |
| REINVENT4's own accounting | 1.8 min |
| Peak host RSS | **1.68 GiB** (`sacct` `MaxRSS=1677408K`); REINVENT4 independently reports `Peak main memory usage: 1641.992 MiB`, which agrees |
| Peak GPU memory | **1361 MiB of 40960** on the one visible card |
| GPU utilisation | **0 % at every one of 8 samples**, 15 s apart |

Two readings of that GPU column, and the difference matters:

- The **memory** figure is solid. `CUDA_VISIBLE_DEVICES` masked the allocation to card 0,
  so `nvidia-smi` saw only our card and no other user's job could inflate it. 1.4 GB on a
  40 GB A100 means VRAM is nowhere near being the constraint, and the packing arithmetic
  in `slurm-resources.md` is not what will bind here.
- The **0 % utilisation** figure is suggestive, not conclusive. A 15 s poll on a 105 s run
  samples eight instants; an RNN sampling burst between two samples is invisible to it.
  What it is consistent with is the prediction in `slurm-resources.md` that *the oracle,
  not the GPU, is the bottleneck in this benchmark*. Treating it as proven would be
  over-reading one coarse trace. To settle it, sample at 1 s or compare
  seconds-per-RL-step at one vs two packed processes.

### What these numbers do and do not license

They are one point: **hit, parp1, exhaustiveness 1, budget 300, one worker.** Walltime in
this benchmark is close to linear in oracle budget, so hit at budget 3000 extrapolates to
roughly 1050 s per run plus a fixed startup of order 20 s. Memory is budget-independent
and transfers directly.

They do **not** size spec or lead:

- **spec** docks **4 times per molecule, not 6** — once against the target `6nzp`, and
  three times against the *single* antitarget named in the task (`7uyt` for
  `spec.6nzp_7uyt`), with `DEFAULT_ANTITARGET_DOCK_REPEATS = 3` stochastic repeats
  aggregated by `max` (`docking.py:359` `_predict_antitarget`). Both run at
  **exhaustiveness 8** against parp1's **1**, so the docking work per molecule is about
  **32×** hit's, not 48×.

  **Correction, 2026-12-04.** An earlier version of this file said "6 receptors", read
  off the oracle's `/health` payload, which lists all five members of
  `ANTITARGET_RECEPTORS` plus `6nzp`. That field is the service's registry of which
  receptors *are* antitargets — and therefore get exhaustiveness 8 and the 3 repeats —
  not the set any one run docks against. `comp_pmodock.py:147` parses `6nzp_7uyt` into
  exactly one protein and one antitarget, and the spec `history.csv` carries exactly one
  `raw_vina_antitarget` column, which is the direct evidence. Caught by the user.
- **lead** runs Mol2Mol, a transformer, not the `.reinvent` RNN — different sampling cost
  per molecule and different VRAM — on a 1000 budget.

Both were measured separately rather than extrapolated; see `02-sizing-pilots.md`.

## What this does not prove

- **Nothing about optimization quality.** 7.67 % is a hit rate from an untuned config on
  300 molecules with one seed. It is a plumbing check that happens to emit a number; it is
  not a result about REINVENT4 and must not be quoted as one.
- **Nothing about the lead diversity-filter hazard** (`09-generator-modes-and-tuning.md`
  §3d). This was a hit run, and the hazard is specific to seeded generators whose
  analogues share the seed's Murcko scaffold. The lead pilot is the first run that could
  speak to it.
- **Nothing about seed-to-seed spread.** One seed.
- **Nothing about multi-worker behaviour.** `--max_workers 1`; the real runs use 4.

## Incidental finding — the environment build is over-provisioned

`setup.slurm` asks `--mem=32G`. Job `500287` completed in **8 m 45 s** with
`MaxRSS=10916660K` (**10.4 GiB**). By the 1.3× rule in `slurm-resources.md` that is a
`--mem=16G` job. Left alone: it is a one-off that already succeeded, and shrinking it
risks an OOM on the next machine for no gain. Recorded so the number exists.

Note also that the env resolved **rdkit 2026.09.3** here against 2026.09.1 on
`yerevann-cluster` — the pin is `rdkit>=2021`, so the two machines are not on an identical
toolchain. No observed consequence; recorded because docking and property numbers are
exactly the kind of thing a silent minor-version drift moves.
