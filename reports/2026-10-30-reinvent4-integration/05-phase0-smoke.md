# Phase 0 smoke run

**Status:** first run FAILED and was worth every second of the wait -- it found two
bugs that 29 green unit tests did not. Fixed; re-run pending. Last updated 2026-11-04.

## What it is meant to prove

Beyond "it does not crash": `history.csv` must hold **exactly** `--max_oracle_calls` data
rows. The unit tests pin that invariant against a fake sampler; this run meets the real
REINVENT4 sampling loop and the real docking service for the first time.

Pass criteria:

- the job exits 0, via `BudgetExhausted` -> `StageInterruptedControlled`, not a crash;
- `history.csv` has exactly 300 data rows;
- the column set matches Saturn's, so `benchmark/metrics/task_metrics.py` reads it unchanged;
- an agent checkpoint and a REINVENT4 summary CSV are written;
- wall-clock and GPU memory are recorded, to size the real runs.

## How it is run

`reinvent4/slurm/smoke.slurm`, on `research`. Self-contained: it starts the benchmark's
QuickVina HTTP service on the *same node* at `127.0.0.1` and points REINVENT4 at it, so
there is no hostname coordination and no long-lived oracle job to clean up.

The oracle and REINVENT4 live in different conda envs -- the `reinvent4` env deliberately
has no OpenBabel -- so each is invoked by its env's absolute python path rather than by
activating twice in one shell:

| Role | Env |
|---|---|
| docking service | `/home/gsimonyan/envs/vina-oracle` (has OpenBabel, rdkit, flask) |
| REINVENT4 | `/mnt/weka/gsimonyan/envs/reinvent4` |

Output goes to `$WEKA_ROOT/results-smoke/`, kept apart from `$WEKA_ROOT/results/` so a
smoke run never lands among benchmark numbers.

There is no `cheml` env on this cluster despite what `start_oracle.sh` and the README
say; `vina-oracle` is the env that actually has OpenBabel and a working `obabel` on PATH.
Worth fixing in the README separately.

## Run log

| Job | Partition | Submitted | Result |
|---|---|---|---|
| `370441` | `research` | 2026-10-30 | cancelled before starting; SLURM estimated a ~1 day wait for a GPU |
| `370442` | `rtx` | 2026-10-30 | **mistake** -- `rtx` is not an allowed partition. Never ran (`PartitionConfig`), cancelled. See `reports/README.md` for the rule |
| `370454` | `research` | 2026-10-30 | **FAILED** in 17s on `gpu05`. Two bugs, below |

## Lesson

Routing around a busy queue by picking an idle partition is not mine to decide. The
`research` / `research8` / `research_cpu` split is about shared-cluster etiquette and
accounting; a long queue is something to report and wait out. SLURM rejected the `rtx`
submission anyway, so nothing ran there -- but that was luck, not judgement.


## What the first run found

The oracle came up fine (11 targets, healthy) and REINVENT4 started. It then died during
config validation, 14 seconds in.

### Bug 1 -- REINVENT4 v4.5.11 cannot be seeded through its own CLI

```
pydantic_core.ValidationError: 1 validation error for ReinventConfig
seed
  Extra inputs are not permitted
```

Upstream `reinvent/Reinvent.py:135`:

```python
seed = input_config.get("seed", None)   # always None: ReinventConfig forbids "seed"
if args.seed is not None:
    set_seed(seed)                      # passes the CONFIG value, not args.seed
```

Both routes are dead ends:

* `ReinventConfig` sets `extra="forbid"` (`validation.py:9`) and declares no `seed` field,
  so a config carrying `seed` is rejected at line 74 -- before line 135 ever runs;
* with no config seed the value is `None`, and `set_seed(None)` returns immediately
  (`utils/helpers.py:47`).

So `--seed N` is accepted by argparse, advertised as *"Sets the random seeds for
reproducibility"*, and **does nothing**. Upstream's own fix would be `set_seed(args.seed)`.

This is not cosmetic. Every other method in the benchmark runs seeds 0-9 and the paper
reports spread across them. Unfixed, REINVENT4's runs would be unseeded: irreproducible,
and their seed-to-seed variation would be noise rather than a controlled measurement.

**Fix:** `reinvent4/reinvent_launch.py`, a launcher that calls `set_seed` itself and then
hands over to REINVENT4's normal entry point. No upstream file is patched. `run_one` also
sets `PYTHONHASHSEED` on the child environment -- `set_seed` assigns it too, but does so
after the interpreter has started, where it has no effect.

### Bug 2 -- a sweep in which every job dies exited 0

The log says it plainly:

```
Complete: 0 successful, 1 failed (0.2min)
runner exit=0
```

`run_all` counted the failures, logged them, and returned `None`; the runners ignored it.
On SLURM that is a green job with no results -- the worst possible failure mode for an
overnight sweep, because nothing draws attention to it. `run_all` now returns the failure
count and both runners `raise SystemExit(1)`.

Only the smoke script's own `history.csv` row check turned the run red at all.

## Why the unit tests missed Bug 1

`test_configs_validate.py` validated the configs against `RLConfig`, hand-stripping the
keys I assumed sat above it:

```python
sections = {k: v for k, v in config.items()
            if k not in ("run_type", "device", "seed", "tb_logdir")}
```

`seed` is in that list. The test encoded my belief about where `seed` was consumed instead
of checking it, so it validated a config that upstream would never accept.

**Lesson: validate what upstream validates, not what you think it validates.** The suite
now runs the real top-level gate, `ReinventConfig(**config)`, asserts no config carries a
`seed` key, and tests that the launcher really does call `set_seed` with the value it was
given.

This is the third time in this integration that a green test suite passed while the real
entry point was broken (after the OpenBabel and torchvision bugs in `03-environment-setup.md`).
The pattern each time: the test exercised a path adjacent to the real one.
