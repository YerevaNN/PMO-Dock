# Smoke run on yerevann-cluster — Phase 0 passed

**Machine:** `yerevann-cluster`. **Date:** 2026-12-08. **Job:** `426160`.

## Result

`sbatch reinvent4/slurm/smoke.slurm`, defaults throughout: `reinvent4/configs/hit.json`,
target `parp1`, task `hit.parp1`, budget 300, seed 0, `NUM_CPU_DOCK=2`,
`MAX_CONCURRENT_DOCKING=16` (32 CPUs / 2). Ran on `gpu07`, COMPLETED in **00:02:02**.

Every criterion in `reports/2026-10-30-reinvent4-integration/04-experiment-plan.md` holds:

| Check | Result |
|---|---|
| runner exited 0 | rc=0 |
| `history.csv` exists | `/mnt/weka/gsimonyan/results-smoke/reinvent4/hit/2026-12-08/exp-0/parp1/seed-0/history.csv` |
| exactly the budgeted rows | 300 rows, expected 300 |
| every row a distinct molecule | 300 distinct SMILES in 300 rows |
| property columns the metrics need | `oracle_calls, smiles, scaffold, reward, raw_vina, qed, raw_sa, aggregated_reward` |
| `task_metrics.py` computes a hit rate unmodified | **6.00 %** (constraints `qed [0.5,1.0]`, `sa [1.0,5.0]`, `docking [10.0,20.0]`) |
| agent checkpoint written | `agent.chkpt` |
| REINVENT4 summary CSV written | `summary_1.csv` |

This is the first evidence that the machine-profile mechanism works on a machine other
than the one it was written for: the job resolved `machines/slurm.env`, found both
interpreters, started the oracle and docked, with nothing exported at submission time.

## Sizing numbers

The reason Phase 0 exists.

| | `yerevann-cluster` (job `426160`) | `arubani` (job `500290`) |
|---|---|---|
| walltime, budget 300 on parp1 | **117 s** | 105 s |
| per oracle call | **0.390 s** | 0.350 s |
| peak GPU memory | **1307 MiB** | 4.5 GB of 40 |
| peak RSS | **4.55 GiB** (`MaxRSS` 4768152K) | — |
| requested | 32 CPUs, 64 G, 1 GPU | 32 CPUs, 64 G, 1 GPU |

**This machine is ~11 % slower per oracle call than `arubani`, on better GPUs.** That is
the expected direction, not an anomaly: the loop is docking-bound, docking is CPU work,
and both runs used the same 32 CPUs and the same `MAX_CONCURRENT_DOCKING=16`. The H100s
buy nothing here — 1307 MiB of 80 GB used confirms the card is nearly idle, as
`04-resource-utilisation.md` found on `arubani`.

The 1.114x ratio is what every `--time` below was scaled by. It is grounded: same
config, same budget, same target, same CPU and concurrency settings on both machines.

Memory is **badly over-requested**: 4.55 GiB peak against 64 G reserved, ~14x. Left
alone in `smoke.slurm` because a smoke run is submitted once and its queue cost is
irrelevant; it is called out so the number is not reused for sizing a sweep.

## What this does not establish

- **Not that the two machines' scores are comparable.** Open Babel matches (3.1.0 on
  both), but the oracle does not reproduce at a fixed seed at all
  (`reports/2026-12-05-oracle-determinism/`), so a per-molecule comparison was never
  available. 6.00 % on 300 molecules is one draw from a noisy process, not a number to
  compare against `arubani`'s.
- **Not that the sweeps are correctly sized.** One run at budget 300 with one worker is
  not seven or ten workers at budget 3000 sharing one oracle. The walltimes below are
  scaled guesses until a task finishes.
