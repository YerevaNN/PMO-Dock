# The shard shape, and what the replicates exposed

**Machine:** `yerevann-cluster` (see `reports/MACHINES.md`). Partition `research`.
**Date:** 2026-12-18.
**Jobs:** `461819` (18 workers / 32 CPUs, indices 16 and 36), `461820` (18 workers /
64 CPUs, index 36), against the 9-worker baselines already in `453185`. Resubmission
`461916`. Grid half 2 is `461750`, still running.

## Why this was run

The Mol2Mol launcher caps concurrent runs per shard at 9
(`reinvent4/slurm/lead_sweep_array.slurm:186-190`). The cap is computed in a comment at
`lead_sweep_array.slurm:92-135` from a VRAM budget: *"18 x 1809 MiB x 1.15 = 37.5 GB of
40 -- over the gate"*. **That arithmetic is for a 40 GB A100.** This cluster's nodes
carry `Gres=gpu:h100:8` — 80 GB cards. The same arithmetic clears comfortably here, so
the cap may be costing throughput for no reason.

Measured utilisation on the grid's first half (`453185`, 32 CPUs allocated per shard)
had already shown slack: `sigma=128` shards used 10.8–13.1 busy cores of 32 (34–44 %),
`sigma=512` shards 20.2–24.6 (63–77 %). And `scontrol show node` on 2026-12-18 put 27 of
the cluster's 71 usable GPUs idle. So the question was real.

Three arms, each re-running a grid combination that `453185` had already run at 9
workers, so every comparison is against a measurement and not a model.

## What the throughput test measured

Every row is 18 runs x 1000 oracle calls. Busy cores = `TotalCPU / Elapsed` from
`sacct`.

| Job | idx | sigma | batch | Workers | CPUs | Wall | s/call | Busy cores | MaxRSS |
|---|---|---|---|---|---|---|---|---|---|
| `453185_16` | 16 | 128 | 64 | 9 | 32 | 6000 s | 0.3333 | 13.9 / 32 | 15.6 GiB |
| `461819_16` | 16 | 128 | 64 | **18** | 32 | **4659 s** | **0.2588** | 17.1 / 32 | 27.7 GiB |
| `453185_36` | 36 | 512 | 64 | 9 | 32 | 2400 s | 0.1333 | 23.2 / 32 | 17.4 GiB |
| `461819_36` | 36 | 512 | 64 | **18** | 32 | **3257 s** | **0.1809** | 17.7 / 32 | 26.5 GiB |
| `461820_36` | 36 | 512 | 64 | **18** | **64** | **1611 s** | **0.0895** | 38.1 / 64 | 28.9 GiB |

**No OOM on any arm.** 18 concurrent Mol2Mol transformers fit an H100 with room to
spare, which settles the VRAM half of the question: the cap as written is an A100
number and does not apply here.

### The axis is CPUs per worker, not workers per GPU

| Shape | CPUs per worker | Busy cores | Verdict |
|---|---|---|---|
| 9 workers / 32 CPUs, `sigma=512` | 3.6 | 23.2 | baseline |
| 18 workers / 32 CPUs, `sigma=512` | 1.8 | **17.7** | **36 % slower** |
| 18 workers / 64 CPUs, `sigma=512` | 3.6 | 38.1 | 49 % faster |

Doubling the workers at a fixed 32 CPUs made the `sigma=512` shard *slower*, and its
CPU use *fell* — 23.2 busy cores down to 17.7. That is the signature of contention, not
of saturation: 18 processes thrashing 32 cores each got less CPU than the 9-worker shape
gave them, and spent the difference waiting. Restoring 3.6 CPUs per worker at 64 CPUs
recovered the throughput and then some.

`sigma=128` is the opposite case. At 9 workers it was using 13.9 of 32 cores, so 18
workers had somewhere to go: CPU use rose to 17.1 and the shard finished 22 % sooner on
the *same* allocation.

### Why 64 CPUs per GPU is rejected anyway

`461820_36` is the fastest single shard measured, and it is still the wrong shape:

- A node here has 224 CPUs and 8 GPUs — **28 CPUs per GPU**. At 64 CPUs per task only 3
  tasks fit a node before its CPUs run out, stranding 5 GPUs. At 32, seven fit.
- Our throughput ceiling is the QOS GPU cap (`MaxTRESPU = gres/gpu=14`), not CPUs. Free
  capacity on 2026-12-18 was 17 GPUs across gpu02/03/04/09 with 474 CPUs between them:
  enough to place 14 tasks at 32 CPUs, but only **6** at 64. The shape that wins per
  shard would have cut our concurrency by more than half.
- It costs 34 % more CPU-seconds per shard (103,296 vs 76,896) to save 33 % of the GPU
  time.

So: **32 CPUs per shard, everywhere.** 18 workers where `sigma=128`, 9 where
`sigma=512`.

## The determinism check, which found something else

All three arms re-ran combinations at identical seeds, so their `history.csv` files
should have matched the grid's byte for byte. **None did — 0 of 54 runs.**

The cause is not the worker count. The decisive comparison is `461819_36` against
`461820_36`: **same 18 workers**, differing only in CPU allocation, and they diverge
exactly as much as 9-vs-18 does (median first divergence at oracle call 36 vs 40; 27.5 %
vs 28.4 % of repeat dockings identical; mean |Δ| 1.083 vs 1.065). Two runs of the same
config at the same shape do not reproduce each other.

**This is the documented `obabel` `gen_3d` nondeterminism**, not a new defect and not a
seeding bug — see `reports/2026-12-05-oracle-determinism/` and the comment block at
`benchmark/docking_oracle/docking.py:74-95`. `DEFAULT_GEN3D_BACKEND = "obabel"` is a
deliberate choice, because the seeded `rdkit` backend would rebase every number the
benchmark has produced.

What the generator does is exactly right, and worth stating because it is the half that
could have been broken:

- The **SMILES sequence is identical** until oracle noise first feeds back through a
  gradient update — median oracle call 36–45, i.e. within 4 % of a 1000-call budget.
- Over every molecule compared before that point, `qed`, `raw_sa` and `raw_similarity`
  are bit-identical: **0 disagreements in 2140 comparisons.**
- So seeding, sharding and worker scheduling are all exact. Only the oracle moves.

### The magnitude is much larger than the recorded bound

`reports/2026-12-05-oracle-determinism/` measured the noise on 16 ligands (jobs
`500325`, `500354`) and recorded *"a mean of ~0.15 and up to 1.5 kcal/mol"*. These three
arms give 2140 repeat dockings of the same molecule across three lead targets:

| Target | n | identical | median \|Δ\| | mean \|Δ\| | p99 | max | share > 2.0 |
|---|---|---|---|---|---|---|---|
| `parp1` | 844 | 30.0 % | 0.10 | 0.185 | 1.00 | 1.40 | 0.0 % |
| `fa7` | 733 | 12.8 % | 0.40 | 0.519 | 2.20 | 3.10 | 2.3 % |
| `5ht1b` | 563 | 44.9 % | 0.10 | **1.994** | **29.30** | **37.80** | **21.7 %** |
| all | 2140 | 28.0 % | 0.20 | 0.775 | 14.10 | 37.80 | 6.5 % |

**`parp1` reproduces the earlier bound almost exactly** — mean 0.185 against ~0.15, max
1.40 against 1.5 — on 844 molecules instead of 16, on a different machine. The earlier
measurement holds.

**`5ht1b` does not obey it at all.** It is bimodal: a larger share of dockings come back
bit-identical (44.9 %) than on either other target, but **more than one in five moves by
over 2 kcal/mol**, and the tail runs to 37.8. Inspecting the outliers, these are
conformer failures — the same SMILES either places or clashes, e.g. `raw_vina` +1.40 vs
−21.70 and −5.70 vs +9.30 on `start_mol_idx-0/5ht1b`. Every disagreement above 5
kcal/mol in the three arms is a `5ht1b` run.

Restricted to the score region the lead metric can actually select from (best of the
pair ≥ 7.0, n = 1730): median |Δ| 0.10, mean 0.401, p99 2.90, and **3.2 % of molecules
move by more than 2.0**. That is the number that matters, because the lead metric is a
**top-1 maximum** over the H-passers of a run, and `26-the-grid-result-and-what-it-selects.md`
measured only 1.3–8.4 H-passers per run. A max over a handful of draws, one in thirty of
which can move 2 kcal/mol, is not a quiet statistic.

### What this does to the grid's conclusion

`26-the-grid-result-and-what-it-selects.md` gave three reasons not to overclaim the
`temperature` effect (p = 0.0206 against a Bonferroni threshold of 0.0033; 0.35 residual
sd; unbalanced cells). This adds a fourth, and it is the strongest because it is
measured rather than argued: **the blocked ANOVA assumes equal residual variance across
blocks, and that assumption is false.** The `5ht1b` block carries an oracle-noise term
an order of magnitude larger than `parp1`'s. The pooled residual sd of 1.673 is an
average over blocks that are not comparable, so the F ratios are not reading what they
are supposed to read.

This does not overturn the grid — `sigma=512` closing the budget-exhaustion failure is a
count, not a mean, and is unaffected. It does mean **no axis in that grid should be
selected on its p-value alone**, `temperature` included.

## What was decided and done

1. **18 workers / 32 CPUs for `sigma=128` shards.** Measured 22 % faster on the same
   allocation, with CPU headroom to spare.
2. **9 workers / 32 CPUs for `sigma=512` shards, unchanged.** 18 workers at 32 CPUs is
   measured to be 36 % *slower* there.
3. **64 CPUs per shard rejected**, on the scheduling arithmetic above.
4. **`461750_0`–`_8` left running, not restarted.** They were 92 minutes in with 0–3 of
   18 runs complete. At the measured 1.288x speedup, a restart pays only if the shard's
   total exceeds ~6 h 51 m; the observed pace puts it near 4–4.5 h. Restarting would
   have lost time.
5. **`461750_26`–`_35` left pending at 9 workers.** They are `sigma=512`.
6. **`461750_9`, `_10`, `_11` resubmitted as `461916`** at `MAX_WORKERS=18`, 32 CPUs,
   56 G, 10 h. These three had been cancelled at 7 m 33 s to free GPU slots for the test
   (~22 CPU-minutes lost; they were chosen as the slowest arms, so they gain most).

```
MAX_WORKERS=18 COMBOS_PER_TASK=1 sbatch --array=9,10,11%3 --mem=56G --time=10:00:00 \
  --job-name=rv4_lead_m2m_grid_b32w18 reinvent4/slurm/lead_sweep_array.slurm
```

All three went RUNNING within 38 s (gpu02, gpu03, gpu09), putting us at exactly 14
concurrent GPUs — the QOS ceiling — with `461750` throttled to 11.

### One gap, stated as a gap

**Both test arms were `batch_size=64` shards** (index 16 = sigma 128 / batch 64, index
36 = sigma 512 / batch 64). Everything still to run in `461750` is `batch_size=32`.
Applying the 18-worker shape to `461916` is therefore an **extrapolation across the
batch axis, not a measurement.** It was taken because the mechanism is understood (CPU
headroom at `sigma=128`), the downside is bounded (the shards run at worst at their old
speed), and there is no determinism risk left to worry about.

It also costs nothing to close: `461916` (3 shards, `sigma=128`/`batch=32`, 18 workers)
runs against `461750_0`-`_8` (9 shards, same sigma and batch, 9 workers) as a
same-family baseline.

### Gap closed, 2026-12-19: the 18-worker gain holds at `batch_size=32`

`461916` landed 2026-12-19 04:21. All three shards exited 1 on the **budget guard** --
9, 10 and 9 of 18 runs short -- which is the expected `batch_size=32` infeasibility, not
a crash. The data is complete and usable, exactly as for the nine budget-guard failures
in `453185`.

Throughput, on **real** oracle calls counted from `history.csv` rather than the
launcher's nominal `wall / 18000`:

| Job | idx | temp | Workers | Wall | Real calls | s/call | Short of 18 |
|---|---|---|---|---|---|---|---|
| `461750_1` | 1 | 0.8 | 9 | 23017 s | 12806 | 1.7974 | **14** |
| `461750_6` | 6 | 0.8 | 9 | 22349 s | 11660 | 1.9167 | **14** |
| `461750_2` | 2 | 1.0 | 9 | 17961 s | 13999 | 1.2830 | 10 |
| `461750_3` | 3 | 1.0 | 9 | 19095 s | 14503 | 1.3166 | 9 |
| `461750_8` | 8 | 1.0 | 9 | 20492 s | 14346 | 1.4284 | 9 |
| `461750_4` | 4 | 1.2 | 9 | 21563 s | 15351 | 1.4047 | 9 |
| `461750_5` | 5 | 1.2 | 9 | 21084 s | 15471 | 1.3628 | 9 |
| `461916_9` | 9 | 1.0 | **18** | 16331 s | 14124 | **1.1563** | 9 |
| `461916_10` | 10 | 1.2 | **18** | 15474 s | 14717 | **1.0514** | 10 |
| `461916_11` | 11 | 1.2 | **18** | 16522 s | 15335 | **1.0774** | 9 |

Pooled: 9 workers 1.4833 s/call, 18 workers 1.0940 -- a 1.36x gain. **That figure is
flattered**, because the 9-worker group contains the two `temperature=0.8` shards and
those are the duplicate-heaviest arms in the grid. Matched on temperature -- the five
9-worker shards at 1.0/1.2 against the three 18-worker shards, all at 1.0/1.2 -- gives
**1.3601 vs 1.0940 s/call, a 1.24x gain.**

So the honest number is **1.24x at `batch_size=32`**, against 1.29x measured at
`batch_size=64`. The extrapolation the shape decision rested on was sound and the
decision stands. Mean shard wall fell from 5 h 47 m to 4 h 28 m.

**A second thing fell out of this for free.** The two shards losing 14 of 18 runs to the
budget guard are `461750_1` and `461750_6` -- the only two `temperature=0.8` arms in the
group. Every other shard, at 1.0 or 1.2, lost 9 or 10. That reproduces the
`temperature`-to-short-run association from `26-the-grid-result-and-what-it-selects.md`
on an entirely separate half of the grid, as a direct count rather than through an F
test. It does **not** rescue the *score* claim for `temperature` -- the p-value
objections in `26-` and the heteroscedasticity objection above both stand -- but it does
make the *feasibility* association look real.

## Open items

- [x] ~~Read `461916` against `461750_0`-`_8`.~~ **Done 2026-12-19: the gain holds** --
      1.24x temperature-matched, against 1.29x at `batch_size=64`. See above.
- [x] ~~Raise `461750`'s `ArrayTaskThrottle` from 11 back to 14.~~ **Moot 2026-12-19**:
      `461750` has 10 tasks left and all 10 are running, so the throttle no longer
      binds. We hold 10 of the 14 permitted GPUs with nothing left to submit.
- [ ] **`461750_0` may time out.** Index 0 is `sigma=128`/`batch=32`/`temp=0.8`/`bucket=25`
      -- the grid's worst case -- and at 2026-12-19 04:2x it was 6 h 24 m into a 10 h
      limit, already past the 6 h 23 m its sibling `_1` needed. If it dies, resubmit at
      18 workers, where the same arm should land near 5 h.
- [ ] Move `VRAM_WORKER_CAP` out of `lead_sweep_array.slurm` and into the machine
      profile (`reinvent4/slurm/machines/*.env`). It is hardcoded to A100-40GB
      arithmetic and is simply wrong on an 80 GB card. Needs a test that pins the cap
      per machine; **not done**, and the env override is the stopgap.
- [ ] Right-size `--mem` from `WANT_WORKERS`. The script's 24 G default is sized for 6
      workers; 9 workers measured 14.5–18.2 GiB and 18 workers 26.5–28.9 GiB. Three
      submissions have now needed a manual override.
- [ ] Decide whether `5ht1b` belongs in the lead validation set at all, or whether it
      needs repeat docking. 21.7 % of its dockings move by more than 2 kcal/mol; it is
      one of three validation targets, and it is almost certainly the whole of the
      long-standing "`5ht1b` seed variance" open item.
- [ ] Quantify the oracle-noise floor on the **lead metric itself**, not on individual
      dockings — re-score the three test arms with `analyze_lead_grid.py` and report the
      spread of the per-run lead score across the replicate pairs. That is the honest
      error bar for every number in `26-...md`. **Not run.**
- [ ] Revisit whether the grid's F tests should be reported at all given the measured
      heteroscedasticity across task blocks, or replaced with a per-block analysis.
