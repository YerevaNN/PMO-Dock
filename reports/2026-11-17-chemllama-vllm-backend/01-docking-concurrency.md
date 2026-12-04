# Docking concurrency: porting the oracle defaults into PMO-Dock

**Status:** done — 2026-11-17. Ported, tested, committed on all three branches.

`00-overview.md` recorded the docking-concurrency changes from
`Even-More-PMO/reports/2026-11-06-generation-speedup/02-docking-concurrency.md`
as **deliberately not ported**, because that file scoped itself to that repo.
The user then asked for them. This file records what came across, what did not,
and why.

Source: commit `a94ed1a` ("Retune the docking oracle's concurrency defaults")
on `exp-run` in `Even-More-PMO`. None of the measurements below were taken in
this repo; the sweeps are in `02-docking-concurrency.md` there. What *was*
measured here is the affinity behaviour (job 391703) and the sizing rule
(job 391702).

## The three source changes, and where each landed

| source change | here |
|---|---|
| `_allocated_cpus()` via `sched_getaffinity` | **ported**, verbatim |
| semaphore fallback `0.9x` -> `1.5x` cores | **ported** |
| service default `1.0x` -> `1.5x` cores (`oracle_slurm_common.sh`) | **ported by structure** — see below |
| `NUM_CPU_DOCK` default `2` -> `1` | **not ported** — see below |

### `_allocated_cpus()` — the one that matters

`multiprocessing.cpu_count()` reports the whole machine, which SLURM does not
allocate. Reproduced here on job **391703**, an 8-CPU `research_cpu` job that
landed on gpu01:

```
node gpu01 affinity 8 cpu_count 224
old rule (cpu_count/d*0.9), d=2 -> k = 100
new rule (affinity/d*1.5),  d=2 -> k = 6
```

An 8-CPU job with `MAX_CONCURRENT_DOCKING` unset was sizing its semaphore for
**100 concurrent docks, 12.5x its allocation**. SLURM allocates by cpuset,
which `sched_getaffinity` sees.

As in the source repo this is a latent bug, not a live one: every launcher that
runs docking sets `MAX_CONCURRENT_DOCKING` explicitly. It is a bare
`DockingOracle` import — an analysis script, a notebook — that would have hit
it.

### The service default

This repo has **no `oracle_slurm_common.sh`**; the source change has no file to
land in. Its only service launcher is `benchmark/docking_oracle/start_oracle.sh`
(tracked), which sets no concurrency variables at all and so takes the library
fallback. Raising that fallback to 1.5x *is* the service change here, now
correctly sized to the allocation rather than to the node.

`benchmark/docking_oracle/run_vina_oracle.slurm` also computes a 1.0x default,
and was **left alone**: it is untracked (`*.slurm` is gitignored), it declares
`--partition=all` in violation of `CLAUDE.md`, and it executes
`/home/gsimonyan/Even-More-PMO/docking_oracle/oracle_app.py` — a path retired
in that repo by commit `fd5f182`. It is dead. Tuning a default inside it would
be theatre; it needs its own fix. **Open item.**

### `NUM_CPU_DOCK` 2 -> 1 — not ported

The source commit justified this with two arguments, **neither of which holds
in this repo**:

1. *"Every launcher in the tree already exports `NUM_CPU_DOCK=1`, so this just
   aligns the bare-import path with them."* Here, **no launcher exports
   `NUM_CPU_DOCK` at all** (`grep` over the tree: one hit, the default itself).
   The change would not align anything — it would change the effective setting.
2. *"qvina02 races at `--cpu > 1`, see `benchmark/baseline/oracle_determinism_probe.py`."*
   That file does not exist in this repo, and no equivalent measurement does.

And this repo docks spec / antitarget targets at exhaustiveness 8
(`HIGH_EXHAUSTIVENESS_RECEPTORS`), where `--cpu 2` is what every existing
number was produced under. `02-docking-concurrency.md` is explicit that there
is **no throughput case** for d=1 (like-for-like: 5.85 vs 6.05 mol/s at 64
CPUs, 14.43 vs 13.70 at 96) — the case was determinism, and the determinism
evidence did not come with it.

So it is left at 2, with the reasoning in a comment at
`benchmark/docking_oracle/docking.py` so the next person diffing the two repos
does not read it as an oversight. Changing it is a change to what the oracle
does, not a concurrency tuning, and deserves its own decision and its own
probe. **Open item.**

## Verification

| check | job | result |
|---|---|---|
| Sizing rule, 19 unit tests, CPU | 391702 (`main`) | **19 passed in 0.07s** |
| On-node affinity, 8-CPU job | 391703 (gpu01) | affinity 8 vs `cpu_count` 224; k 100 -> 6 |
| Throughput effect of 1.5x **in this repo** | — | **not measured** |
| Affinity flat across k **in this repo** | — | **not measured** |

The last two rows matter. The 1.5x multiplier is inherited tuning: it was
measured on `Even-More-PMO`'s oracle, on this cluster, with this qvina02
binary, and the oracle code is the same — but no docking run has been timed in
PMO-Dock before or after this change. The claim "concurrency does not move the
chemistry" (mean affinity −11.635 to −11.698, 18.1% failure rate, twelve
configs) is likewise theirs, not ours.

The one claim that is independent of all that is the affinity fix, which is
arithmetic about allocation and is verified here.

### What the tests pin

`benchmark/tests/test_docking_concurrency.py` (19 tests, CPU-only, numpy and
pytest only):

- `_allocated_cpus()` reads the affinity mask, not `cpu_count()` — including
  the 8-on-224 case directly.
- It falls back to `cpu_count()` where `sched_getaffinity` is missing, and
  never returns 0 (which would build a zero-permit semaphore and deadlock).
- `_default_max_concurrent()` is 1.5x across allocations, floored at 1, and is
  strictly greater than the old 0.9x rule.
- An explicit `MAX_CONCURRENT_DOCKING` still wins, and the semaphore is built
  once per interpreter.

Both failure modes here are silent — an oversubscribed node just thrashes, and
nothing in a run's output says the semaphore was sized for the wrong machine.

## Divergence from the source implementation

The fallback arithmetic was split out of `_init_semaphore` into
`_default_max_concurrent(num_cpu_dock)`. The source computes it inline, which
cannot be tested without constructing a `DockingOracle` — that needs a grids
directory and a real receptor, neither of which belongs in a unit test. Same
numbers, same inputs.

## Where things live

| What | Where |
|---|---|
| Oracle | `benchmark/docking_oracle/docking.py` (`_allocated_cpus`, `_default_max_concurrent`, `_init_semaphore`) |
| Tests | `benchmark/tests/test_docking_concurrency.py` |
| Test launcher | `benchmark/slurm/run_tests.slurm` (`research_cpu`, seconds) |
| SLURM logs | `/mnt/weka/gsimonyan/results/slurm_logs/bm_tests/<jobid>.{out,err}` |

`.gitignore` ignores `*.slurm` globally; `!benchmark/slurm/*.slurm` was added
alongside the `reinvent4` and `genetic_chemllama` exceptions.

## Open

- [ ] No docking throughput measured in this repo, before or after. The 1.5x
      multiplier is inherited tuning.
- [ ] `NUM_CPU_DOCK` left at 2. Needs a determinism probe here before moving.
- [ ] `benchmark/docking_oracle/run_vina_oracle.slurm` is untracked, declares
      `--partition=all`, and runs a retired path in `Even-More-PMO`. Dead and
      wrong; untouched by this change.
- [ ] Carried over from the source repo's open items: the nine
      `MAX_CONCURRENT_DOCKING=4` launcher defaults are well below the plateau
      (8.08 of an available 16.56 mol/s at 96 CPUs), but moving them breaks
      comparability with every existing run. Applies to this repo's launchers
      too.
