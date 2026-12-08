# Experiments A, B and C, submitted on yerevann-cluster

**Machine:** `yerevann-cluster`. **Date:** 2026-12-08.
**Status:** submitted and running. **No results yet — nothing here is a result.**

The three experiments are the ones designed in
`reports/2026-12-04-arubani-port/11-porting-the-experiments.md`, which queued them on
`arubani` where they are blocked behind another user's 16-task array until an estimated
2026-12-15.

## What was submitted

| Exp | Job | Array | Walltime | Mem | What |
|---|---|---|---|---|---|
| A | `426193` | `0-11%2` | 5:30:00 | 80G | hit grid, **seeds 0-9**, `ORACLE_NAME_OVERRIDE=parp1` |
| A | `426194` | `0-11%2` | 5:30:00 | 80G | same, `fa7` |
| A | `426195` | `0-11%2` | 5:30:00 | 80G | same, `5ht1b` |
| B | `426164` | `1,11%2` | 8:00:00 | 48G | lead generator sweep, the two surviving points |
| C | `426165` | `0-7%4` | 22:30:00 | 48G | lead mechanism screen, `GRID=lead/screen_hparams.yaml`, `COMBOS_PER_TASK=1` |

All on `research`, `--gres=gpu:1`, from the `#SBATCH` blocks in
`reinvent4/slurm/{sweep_array,lead_sweep_array}.slurm`. The partition comes from the
script, never from an `sbatch --partition` override.

## Decisions, and what they cost

### A runs ten seeds here, not seeds 3-9

`11-` specifies `SEEDS="3 4 5 6 7 8 9"`, because `arubani` had already run seeds 0-2 on
all three validation targets (jobs `500294`/`500310`/`500367`/`500382`). Taken literally
that makes the hit grid a **pool of two machines**, and the configuration selected from it
would be chosen from numbers half of which came from different hardware, a different
oracle concurrency and a different CPU count. Open Babel matches (3.1.0 on both), so the
scores are not separated by a version mismatch, but that is one axis of several.

Put to the user, who chose ten seeds. The grid is therefore self-contained on this
machine, and `arubani`'s three queued hit jobs become redundant rather than
complementary. Cost: ~43 % more compute per array task than seeds 3-9, and `--time`
rescaled from 3:30 to 5:30.

### Walltimes scaled by 1.114, not copied

`11-` says plainly that its `--time` values are `arubani` measurements that do not
transfer. The smoke run (`03-`) measured the same config on both machines: 117 s here
against 105 s there, a ratio of **1.114**. Every walltime above is `arubani`'s value
scaled by that and rounded up, with A additionally scaled by 10/7 for the extra seeds.

This is a one-point calibration from a budget-300 single-worker run, applied to
budget-3000 multi-worker runs. It is a defensible starting estimate and **not** a
measurement of these jobs. The first task to finish replaces it.

### Memory raised above `arubani`'s values

`sweep_array.slurm` reserves 40G and `lead_sweep_array.slurm` 24G, both sized on
`arubani` for three seeds per task. A's tasks now run ten concurrent seeds against one
oracle. The smoke run measured 4.55 GiB peak RSS for one worker plus the oracle; ten
workers plausibly exceed 40G, and an OOM five hours into a task costs the whole task.
Raised to 80G (A) and 48G (B, C) by `sbatch --mem` override, which changes scheduling
only and cannot change a result. On 2.0 TB nodes the cost is negligible.

### Throttles sum to under the QOS cap

The binding limit here is not CPUs — no QOS has a per-user CPU cap — but the default QOS
`researcher`, which allows **`gres/gpu=14` per user** across all running jobs. The
throttles were chosen to fit inside it: A `3 x %2 = 6`, B `%2`, C `%4`, total **12**.
`arubani`'s `%1` throttles exist for the opposite reason, a 128-CPU cap divided by 32
CPUs per task, and do not apply here.

## Open items

- [ ] **No results yet.** Every number above is a request, not a measurement.
- [ ] Re-size `--time` and `--mem` from the first completed task of each experiment, and
      record the real figures here beside the estimates.
- [ ] `arubani`'s `500428`, `500437`, `500438`, `500439`, `500444` should be cancelled
      now that the same experiments run here, or both machines will write the same
      `BEST_HPARAMS.md` rows from different hardware. **Needs a shell on `arubani`.**
- [ ] Phase 2 (56 test runs) stays gated on A-C and on `BEST_HPARAMS.md`;
      `phase2_*.slurm` refuses to run until it is filled in.
