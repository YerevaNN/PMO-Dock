# Freezing the Mol2Mol lead row, and Phase 2 on the test split

**Machine:** `yerevann-cluster` (see `reports/MACHINES.md`)
**Date:** 2026-12-19
**Jobs:** 463963 (tests), **463967** (Phase 2, `--array=0-4`, RUNNING at time of writing)

## What was frozen

On the user's instruction, after reading the grid scored both ways (`29-`):

| axis | frozen value | why |
|---|---|---|
| `sigma` | **512** | **Feasibility, not score.** At `sigma=128`/`batch=32` the budget fails in 59.7 % of runs; at `sigma=512`/`batch=32`, 3.2 % (`28-`). Under the adopted scoring rule `sigma` is null (marginal gap 0.012). |
| `batch_size` | **32** | The top-ranked arm has it. Marginal gap 0.220, inside the noise. |
| `distance_threshold` | **99999** | The top-ranked arm has it. **Null under both scoring rules** (gap 0.000 and 0.044). |
| `temperature` | **1.0** | The one axis level that is best under **both** scoring rules, with 0.8 worst under both. The strongest axis in the adopted table, gap 0.499. |
| `bucket_size` | **1000** | The top-ranked arm has it. Flips to 25 if similarity is dropped from the filter. |

Selected as the argmax of job 463949 over all 48 combinations: `9.511 +- 1.628` raw,
`+0.550 +- 1.031` centred, 18 of 18 runs at full budget, 1 of 18 failing to beat its
seed.

**Seventeen of the 48 arms tie with it** at one standard error of the difference. The
row records a configuration consistent with the data, not one shown to be better than
the other sixteen. That sentence is in `BEST_HPARAMS.md` beside the row, not only here.

## Where the freeze is written down

| File | What changed |
|---|---|
| `reinvent4/configs/lead_m2m_frozen.json` | **New.** Carries all five values. Kept separate from `lead_m2m.json`, which is the sweep base the 864-run grid overwrote per combination and must stay at its shipped defaults for the grid to be reproducible. |
| `BEST_HPARAMS.md` | New `REINVENT4 \| Lead \| Mol2Mol` row plus footnote ¶ with the four caveats. The existing RNN lead row (§) is left in place. |
| `reinvent4/slurm/phase2_lead_m2m.slurm` | Default `CONFIG` now the frozen file; `p2_assert_frozen_config` pins 512/32/1000 instead of `- - -`; a new inline check pins `distance_threshold` and `temperature`, which the shared three-axis helper cannot see. |
| `reinvent4/tests/test_frozen_lead_m2m_config.py` | **New**, 7 tests: config holds all five axes, the sweep base is NOT edited, the launcher defaults to the frozen file, its guard pins all five, `BEST_HPARAMS.md`'s row names all five, and the `PHASE2_LEAD_CONFIG_FROZEN` refusal still exists. |
| `reinvent4/tests/test_configs_validate.py` | The new config added to `CONFIGS`, so structural drift fails in the suite rather than on a GPU. |

## Two corrections to the launcher, both machine-specific

The script was written on `arubani` and carried its arithmetic.

1. **The VRAM comment was A100-40GB.** It read *"18 x 1809 MiB x 1.15 = 37.5 GB of 40 --
   over the packing gate"* and set `MAX_WORKERS=9` on that basis. This cluster's cards
   are 80 GB H100s, and jobs 461819/461820 ran 18 Mol2Mol workers on one with no OOM
   (`27-`). `MAX_WORKERS=9` is **kept**, for a different reason: the widest shard is
   `braf` or `jak2` at 3 start molecules x 3 seeds = 9 runs, so a tenth worker would
   idle. The comment now says that.
2. **The walltime was extrapolated from a 300-call pilot** (job 500292) and asked to be
   replaced by a measurement. It now is: the grid's twelve `sigma=512`/`batch=32` shards
   (461750_24-_35, 9 workers on 32 CPUs) ran 18 runs in 1 h 37 m - 2 h 58 m, i.e. two
   waves of 9. A Phase 2 shard is one wave of at most 9, so ~1 h 30 m is expected and
   3 h holds a 2x margin.

`--cpus-per-task` also went 24 -> 32. `27-` measured that throughput here is set by CPUs
per worker, not workers per GPU, with the knee near 3.6; 9 workers x 3.6 = 32, and 32 is
what the grid shards the walltime comes from actually used.

## Tests

Job 463963: **394 passed, 1 skipped, 2 failed** in 75 s. The two failures are the
long-standing `benchmark/tests/test_paper_conformance.py` pair
(`test_no_launcher_hardcodes_a_non_paper_seed_list`,
`test_no_slurm_script_comments_inside_a_line_continuation`), which point at
`genetic_chemllama/`, `saturn/` and `lead_pilot_reinvent.slurm` -- none of them touched
here, and both failing before this change (job 451729). Pass count rose 383 -> 394,
which is the 7 new tests plus the new config's parametrised validation cases.

## Phase 2 as submitted

```
PHASE2_LEAD_CONFIG_FROZEN=1 sbatch --array=0-4 reinvent4/slurm/phase2_lead_m2m.slurm
```
-> **job 463967**, all five shards RUNNING within 40 s (gpu01 x4, gpu02).

The split is by (target, start molecule), so the shards are deliberately uneven:

| shard | target | start molecules | runs |
|---|---|---|---|
| 0 | `parp1` | 2 | 3 |
| 1 | `fa7` | 2 | 3 |
| 2 | `5ht1b` | 2 | 3 |
| 3 | `braf` | 0, 1, 2 | 9 |
| 4 | `jak2` | 0, 1, 2 | 9 |

**27 runs x 1000 calls at delta = 0.6.** Every shard logged
`split check: ... -- held-out test task, OK` and
`config matches BEST_HPARAMS.md: sigma=512, batch_size=32, bucket_size=1000` followed by
`config also matches on distance_threshold=99999, temperature=1.0`, so nothing can have
landed on a validation task or an unfrozen setting.

Mol2Mol can take all nine held-out seeds as input: job 451730 measured **9/9 test seeds
runnable** (8/9 with the lead molecule itself included).

## What is not known yet

- **`braf` and `jak2` have never been run as lead targets.** Their docking cost is
  unmeasured, which is why the 2x walltime margin was kept. Budget feasibility at
  `sigma=512`/`batch=32` is measured only on `parp1`, `fa7` and `5ht1b`.
- **The result is not in.** 463967 is running; nothing here is a Phase 2 number.
- **Which lead row is THE leaderboard row is undecided.** `BEST_HPARAMS.md` now carries
  two: the RNN (§, a measured null -- 432 runs, 432 fallbacks) and Mol2Mol (¶). The
  footnote says the choice is not made here.

## Open items

- [x] **Score 463967 when it lands.** Done 2026-12-19, job **464226**. `score_lead_phase2.slurm` did NOT implement the adopted rule -- it imports `analyze_lead_screen.score_run`, which is the benchmark rule with the docking floor in. Rather than switch it, the launcher now runs **both** scorers, each behind the test-split guard. Benchmark metric **9.500**, selection rule **9.770**. See `31-`.
- [ ] **Decide which lead row is the leaderboard row**, RNN or Mol2Mol.
- [ ] **`select_lead_config.py` was bypassed.** The freeze was done by hand from job
      463949's table because that tool keys on three axes and has no rule for
      budget-short arms. It is now wrong for two reasons rather than one, and still
      carries a passing test.
- [ ] The 2 pre-existing `test_paper_conformance.py` failures are still open.
