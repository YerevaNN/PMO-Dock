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

The smoke run passed Phase 0 (job `426160`), and experiments A, B and C are submitted
and running. **No experimental results yet** — see `04-`.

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
| 426164 | B: lead generator sweep, `--array=1,11%2` | RUNNING |
| 426165 | C: lead mechanism screen, `--array=0-7%4` | RUNNING |
| 426193/4/5 | A: hit grid seeds 0-9, parp1 / fa7 / 5ht1b, `--array=0-11%2` | PENDING |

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

## Open items

- [ ] A, B and C are running; re-size `--time`/`--mem` from the first completed task.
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
