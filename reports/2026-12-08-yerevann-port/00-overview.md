# Porting the REINVENT4 experiments back to yerevann-cluster

**Machine:** `yerevann-cluster`. **Status:** in-progress — 2026-12-08.

## Goal

`reports/2026-12-04-arubani-port/11-porting-the-experiments.md` built a machine-profile
mechanism on `arubani` and said plainly that it had never been exercised on a second
machine, so "the first run elsewhere is the test". This is that run. The question is
whether the designed experiments (A: finish the hit grid, B: the lead generator sweep,
C: the lead mechanism screen) can be run here, and what the port breaks on the way.

## Outcome

The port's prediction was right: it broke immediately, twice, both times in the shared
mechanism rather than in anything machine-specific, and both times **silently**. Both are
fixed and the fixes are in this branch. `preflight.sh` now passes with 0 failures.

The smoke run passed Phase 0 (job `426160`), and experiments A, B and C were submitted.
**Phase 1 now has its first real results**, analysed in `report.html`: with `sigma` held
at 128, neither `batch_size` (F=2.08, p=0.153) nor `bucket_size` (F=0.01, p=0.932) moves
the hit rate over 120 runs in 30 target x seed blocks, and the data bound either effect
below about 5% relative. Target and seed account for 99.6% of the variance. `sigma`
itself is still unmeasured — the grid is traversed in order and only its first four
combinations have finished.

Experiment C returned no usable comparison: its warm-up arm (4 of 8 shards, 72 runs)
failed inside three minutes on a config-construction defect in `runner_common.py:229`,
and the surviving arms are near-degenerate — 2.2-3.2 molecules per 1000 satisfy the lead
constraint set and 39-56% of runs fall back to the seed's own docking score.

One thing found on the way is not about the port at all: both test suites are red here
and green on `arubani` at the same commit, because two conformance tests scan the working
tree rather than the repository and this machine carries four stale untracked launchers.
Diagnosed in `02-`, deliberately not fixed.

## Where things live

| What | Where |
|---|---|
| Machine profile | `reinvent4/slurm/machines/slurm.env` (named for `ClusterName`, not for the machine — see below) |
| Launchers | `reinvent4/slurm/*.slurm` |
| Results | `/mnt/weka/gsimonyan/results/` |
| Smoke output | `/mnt/weka/gsimonyan/results-smoke/` |
| SLURM logs | `/mnt/weka/gsimonyan/results/slurm_logs/<job-name>/<jobid>.{out,err}` |

### Job ids

| Job | What | State |
|---|---|---|
| 426158 | `reinvent4/slurm/tests.slurm` | FAILED — 213 passed, 2 failed; both failures from untracked files, see `02-` |
| 426159 | `benchmark/slurm/run_tests.slurm` | FAILED — 105 passed, 2 failed; same cause |
| 426160 | `reinvent4/slurm/smoke.slurm` | **COMPLETED** 00:02:02 — Phase 0 passed, see `03-` |
| 426164 | B: lead generator sweep, `--array=1,11%2` | RUNNING (2 tasks, at 13:37) |
| 426165 | C: lead mechanism screen, `--array=0-7%4` | **shards 0-1 COMPLETED; 2-3 FAILED** (4 of 18 runs short of budget each); **4-7 FAILED** (warm-up config invalid, 0 of 18 runs) |
| 426193/4/5 | A: hit grid seeds 0-9, parp1 / fa7 / 5ht1b, `--array=0-11%2` | 5 / 6 / 4 shards COMPLETED at 13:37; rest RUNNING or PENDING behind the `%2` throttle |
| 426368 | `reinvent4/slurm/analyze_hit_sweep.slurm 426193 426194 426195` | **COMPLETED** — produced the hit results in `report.html` |
| 426372 | `reinvent4/slurm/analyze_lead_screen.slurm 426165` | **COMPLETED** — produced the lead results in `report.html` |

## The profile's name

`_machine.sh` selects a profile by SLURM's `ClusterName`. This cluster's `ClusterName` is
the literal string `slurm`, so the file had to be `machines/slurm.env`. Reports still
call the machine `yerevann-cluster`; that remains the citable short name. Renaming the
file would break automatic resolution and force `PMO_MACHINE=` on every submission.

## Open Babel

**3.1.0** (`Open Babel 3.1.0 -- Nov 30 2023`), from
`/mnt/weka/gsimonyan/envs/vina-oracle/bin/obabel`, reported by `preflight.sh`.

This is the same version `arubani` runs, so on this one axis the two machines' docking
scores are **not** separated by an Open Babel mismatch. That is not the same as saying
results are poolable — the hardware, the oracle concurrency and the CPU count all differ,
and the oracle does not reproduce at a fixed seed in any case
(`reports/2026-12-05-oracle-determinism/`). Recorded here because
`11-porting-the-experiments.md` asks for it, and because a later reader will want to know
the versions matched rather than having to assume.

## Index

| File | Covers |
|---|---|
| `01-two-silent-portability-bugs.md` | `scontrol` exit 1 killing every launcher; `set -e` leaking out of `_machine.sh` |
| `02-suite-depends-on-untracked-files.md` | Why both suites are green on `arubani` and red here at the same commit |
| `03-smoke-run.md` | The smoke run, Phase 0 criteria, and the 1.114x sizing ratio |
| `04-experiments-submitted.md` | A, B and C as submitted here, and what each sizing decision cost |
| `report.html` | **Phase 1 research report**: benchmark definition, design, hit-grid ANOVA (jobs 426368, 426372), lead screen, threats to validity, conclusions |

## Open items

- [x] **`runner_common.py:229` fixed** 2026-12-08. It wrote `{"lead_smiles": [lead_smiles]}`
      where `reinvent.scoring.config.collect_params` already appends one entry per
      endpoint, so the component received `[[str]]` and pydantic rejected every warm-up
      config. Now a plain string, matching `reinvent_lead_runner.py:250`. Two regression
      tests added: one drives `get_components`, REINVENT4's own parameter collection,
      which is the step the old test skipped; one couples the warm-up and scoring stages
      so they cannot diverge again. **Proved to fail against the pre-fix code** on job
      426559 (a throwaway copy with the defect restored) and to pass on job 426555
      (2 failed, 215 passed — the 2 are the pre-existing untracked-launcher failures).
      C's shards 4-7 resubmitted as **job 426560**.
- [ ] Score the screen across BOTH submissions once 426560 lands:
      `sbatch reinvent4/slurm/analyze_lead_screen.slurm 426165 426560`. Arms 0-3 live
      under `lead-426165`, arms 4-7 under `lead-426560`; the launcher now takes several
      job ids for exactly this.
- [ ] **Raise the `%2` / `%4` array throttles.** They were sized from `arubani`'s
      128-CPU QOS cap; here the binding limit is `researcher: gres/gpu=14`. Tasks sat
      `PENDING` with reason `JobArrayTaskLimit` while GPUs were free.
- [ ] Decide what to do with the 8 short-budget runs in C's gated arms (817-995 calls of
      1000, all on `start_mol_idx-1`). The grid file predicted it: gated molecules cost a
      step but no budget, so a gated arm can bind on `max_steps` first.
- [ ] `reinvent4/tools/analyze_lead_screen.py` is new and **has no test**. It takes its
      thresholds from `verify_phase0.constraints_for`, but every number in `report.html`
      section 5 depends on it.
- [ ] Re-size `--time`/`--mem` from the finished tasks: A used 1:03 mean of 5:30 and
      17.1 GiB of 80G; C used 2:37 max of 22:30 and 15.9 GiB of 48G.
- [ ] Decide `02-`'s open question: scope the two conformance tests to `git ls-files`,
      or clear the four stale untracked launchers, or both.
- [ ] Phase 2 is gated on A–C and on `BEST_HPARAMS.md` being filled in.
- [ ] The five jobs queued on `arubani` (`500428`, `500437`, `500438`, `500439`,
      `500444`) must be cancelled if the same experiments are run here. Two machines
      writing the same `BEST_HPARAMS.md` row is the failure `11-` exists to prevent.
      **Cannot be done from here** — it needs a shell on `arubani`.
- [ ] `preflight.sh` section 8 prints `DefMemPerCPU = <unknown>` on this machine: the
      value is not in `scontrol show config` here, only per-partition
      (`scontrol show partition research` → `DefMemPerCPU=8192`, which is what the
      profile records). Harmless, but the check cannot confirm the profile here.
- [ ] `benchmark/slurm/`'s probe scripts still carry `arubani` `#SBATCH` blocks. Not
      adapted — they are diagnostics, not experiments.
