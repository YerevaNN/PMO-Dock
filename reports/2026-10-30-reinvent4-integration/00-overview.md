# REINVENT4 as a fifth PMO-Dock method

**Status:** `in-progress` — 2026-12-04. **The Phase 0 gate is CLEARED.** REINVENT4 ran
for the first time on job `500290` (machine `arubani`) and met all five pass criteria.
Phase 1 is sized and ready but **not submitted** — it needs the user's go-ahead, and the
lead grid's cost is a decision for them (see `../2026-12-04-arubani-port/`).

**Machine:** this investigation now spans two. Job ids `370266`, `370267`, `370454`,
`374914` are `yerevann-cluster`'s. Job ids `5002xx` are `arubani`'s. Walltime and memory
numbers do not transfer between them; see `../MACHINES.md`. Work from 2026-12-04 onward
is on `arubani` and is written up in `../2026-12-04-arubani-port/`.

## Goal

PMO-Dock benchmarks four generative methods (`genetic_chemllama`, `genmol`, `saturn`,
`genetic_gfn`) on hit, lead and spec tasks. Add [REINVENT4](https://github.com/MolecularAI/REINVENT4)
as a fifth, in a way that is directly comparable — same oracles, same budget accounting,
same metrics — and that adds something the existing four cannot do.

## Why REINVENT4, given we already have Saturn

Saturn is built on REINVENT 3.2 and optimises the *same* DAP augmented-likelihood
objective. On the RL algorithm alone, Saturn is a strict superset: same loss, plus
augmentation rounds and selective-purge replay. "REINVENT4 is a better optimiser" is not
a claim this work can make, and the paper should not make it.

What it does add, in order of strength:

1. **Seeded generators.** Mol2Mol and LibInvent take a starting molecule as model
   *input*. The lead task — stay within a Tanimoto radius of a known active while docking
   better — is exactly what those priors are trained for. All four incumbent methods are
   de novo or mutation-based; none can express this.
2. **The unmeasured reference baseline.** REINVENT4 is the industrial incumbent most
   RL-for-molecules work benchmarks against, and Saturn's own comparison stops at
   REINVENT 3.2.
3. **A clean ablation.** REINVENT4 takes one gradient step per oracle batch; Saturn takes
   N augmentation rounds. At matched budget and σ, the gap measures what Augmented Memory
   buys.
4. **Multi-stage curriculum** with per-stage scoring — no incumbent has it, and it suits
   an expensive oracle (cheap filters first, docking later).

## Outcome so far

- Integration code complete: a REINVENT4 scoring-component plugin bridging to
  `benchmark/`, two runners, four configs, three hparam grids, four SLURM scripts.
- 9 budget-accounting tests pass. These pin the one thing that would silently invalidate
  every comparison in the paper.
- Both upstream risks resolved favourably (see `01-upstream-research.md`): the priors are
  obtainable, and Mol2Mol RL does work seeded per-target.
- Environment built and verified at `/mnt/weka/gsimonyan/envs/reinvent4` (torch
  2.5.1+cu124, rdkit 2026.09.1, numpy 1.26.4, reinvent 4.5.11), with **21/21 tests
  passing** on a compute node.
- The build's verification step found **four** environment bugs that unit tests could not,
  all fixed — see `03-environment-setup.md`. Briefly:
  1. `benchmark/docking_oracle/docking.py` imported `openbabel` at module scope, making
     the receptor constants unreachable in any env without it. Now lazy — a
     benchmark-level improvement for any HTTP-driving client.
  2. `torchvision` is undeclared upstream at v4.5.11, breaking `import reinvent.runmodes`
     and therefore REINVENT4's own CLI.
  3. `scipy` likewise. Found by auditing the whole import graph in one pass rather than
     one failed job per package; that audit also proved the other five missing imports are
     safely unreachable.
  4. `libXrender.so.1` — a *system* library that rdkit's pip wheel links against, present
     on `gpu03` but not the login node. Now installed into the env, so runs no longer
     depend on which node they land on.
- First smoke run (`370454`) **failed**, and found two bugs no unit test had: REINVENT4
  v4.5.11's `--seed` is a no-op (so every run would have been unseeded), and a sweep whose
  jobs all die exited 0. Both fixed; see `05-phase0-smoke.md`.
- **No benchmark run has happened.** No numbers exist yet.
- **2026-11-08.** Remote `main` (`1a9dbbd`, best-hparams table) is integrated. The local
  OpenBabel commit sits on top and is pushed to `origin/main` as `1c1ad8c`. The REINVENT4
  tree and the README stash are commit `6f46d83` on branch `reinvent4`, pushed to
  `origin/reinvent4`. Hit, lead, and spec experiment scripts are in that commit
  (`reinvent4/slurm/{hit,lead,spec,smoke}.slurm` plus the three hparam grids). They have
  not been submitted. See `07-git-integration.md`.

## Where things live

| What | Path |
|---|---|
| Integration code | branch `reinvent4` @ `6f46d83` (`origin/reinvent4`); `main` is `1c1ad8c` |
| Plugin component | `reinvent4/plugins/reinvent_plugins/components/comp_pmodock.py` |
| Runners | `reinvent4/reinvent_hit_runner.py`, `reinvent4/reinvent_lead_runner.py` |
| SLURM scripts | `reinvent4/slurm/{setup,hit,lead,spec}.slurm` |
| Upstream checkout (v4.5.11, 1.5 GB) | `/mnt/weka/gsimonyan/large-assets/reinvent4/src` |
| Priors (9 files, ~700 MB) | `/mnt/weka/gsimonyan/large-assets/reinvent4/src/priors` |
| Conda env | `/mnt/weka/gsimonyan/envs/reinvent4` |
| Results (planned) | `/mnt/weka/gsimonyan/results/reinvent4/...` |
| SLURM logs | `/mnt/weka/gsimonyan/results/slurm_logs/reinvent4_*/` |
| Smoke-run output (kept apart from benchmark numbers) | `/mnt/weka/gsimonyan/results-smoke/` |

## Index

| File | Contents |
|---|---|
| `01-upstream-research.md` | What REINVENT4 is: models, algorithm, scoring, budget semantics; the two risks and how they resolved |
| `02-integration-design.md` | How the bridge works and why: budget accounting, termination, reward parity with Saturn |
| `03-environment-setup.md` | Version pin rationale, the OOM failure, the weka layout |
| `04-experiment-plan.md` | The phased run plan and what each phase is meant to establish |
| `05-phase0-smoke.md` | The smoke run: what it proves, how it is wired, and its run log |
| `07-git-integration.md` | 2026-11-08: remote `main` under the OpenBabel commit; REINVENT4 experiments on branch `reinvent4` |
| `08-branch-state-2026-12-04.md` | Branch hygiene re-check: where the code lives now, the remaining risk, and the merge recommendation |
| `10-hyperparameter-reference.md` | Every RL hyperparameter: role in the algorithm, applicability here, and why inception and the diversity filter work against each other |
| `09-generator-modes-and-tuning.md` | Which of the four generator modes fits hit/lead/spec and why; priors on disk; what to sweep, what to freeze, what is budget-coupled; what `BEST_HPARAMS.md` pins vs. leaves open |

## Open items

- [x] Environment build finishes and verifies — SLURM `370266`, 21/21 tests on `370267`
- [x] Lead similarity window decided (user, 2026-10-30): **neither** Saturn's hardcoded
      `[0.4, 1.0]` nor the benchmark's tier table. The threshold is a run argument,
      `--sim_thresholds`, defaulting to `0.6`. See `02-integration-design.md`.
- [x] `reinvent4/` committed — 2026-11-08, branch `reinvent4` @ `6f46d83` (not on `main`)
- [x] **Phase 0 smoke PASSED — job `500290` on `arubani`, 2026-12-04.** All five
      criteria met: exit 0 through `BudgetExhausted`, exactly 300 history rows (300
      distinct SMILES), `task_metrics.py` unmodified, checkpoint and summary written,
      walltime 105 s and peak GPU memory 1361 MiB recorded. Full write-up in
      `../2026-12-04-arubani-port/01-phase0-smoke-passed.md`. The earlier attempts stand
      as recorded: `370454` failed, `374914` was cancelled in the queue.
- [x] 2026-11-08: `scale_configs/` removed from `main` (`36f5c36`). It remains on
      `origin/scale` (`df1f390`), which was not rewritten.
- [x] 2026-11-08: `genetic_chemalactica` renamed to `genetic_chemllama` on `main` and
      `reinvent4` (`27cd373`). Conda env name stays `cheml`. `origin/scale` still uses
      the old directory name.

## Open items added 2026-12-04 (see `09-generator-modes-and-tuning.md`)

All four config items below were **fixed on `arubani` on 2026-12-04**, commit `e5731ee`,
before any sweep ran. Details and reasoning in `../2026-12-04-arubani-port/00-overview.md`.

- [x] **σ sweep ranges are wrong.** All three `hparams.yaml` files and
      `04-experiment-plan.md` justify their σ axis with "saturn's best is 64 on hit".
      `BEST_HPARAMS.md` records σ=256 (hit) and σ=512 (lead, spec). Change hit/spec to
      `[128, 256, 512]` and lead to `[128, 512]`.
- [x] **The lead diversity filter is live but unexamined.** Decided rather than
      inherited: both lead configs now default to `bucket_size: 1000` (== the lead
      budget, so the bucket never fills) and `bucket_size: [25, 1000]` is a lead grid
      axis, so the question is measured. Still reasoned from the code, not measured —
      the measurement is what the axis is for. The DF axis was dropped from
      `lead/hparams.yaml`, but both lead configs still declare a top-level
      `IdenticalMurckoScaffold` filter with `bucket_size: 25`, which
      `run_staged_learning.py:278` honours. On a 1000 budget with seed-scaffold analogues
      this may zero the training reward after ~25 molecules. Metrics are unaffected
      (`history.csv` is written pre-DF); optimization may not be. Reasoned from the code,
      not measured.
- [x] **`temperature` is missing from the lead grid** and is Mol2Mol-only (inert for
      `Reinvent` and `Libinvent`, which are RNNs). Add it, or swap it for the σ axis.
- [x] `configs/lead_m2m.json` sets `randomize_smiles: true`, which upstream forcibly
      overrides to `false` for transformers. Set it to `false` to match reality.
- [ ] **REINVENT4 has no row in `BEST_HPARAMS.md` and no `best.*` config.** Still
      correct: Phase 0 is a plumbing check, not a tuning run, so nothing is frozen yet.
      Producing the row is what Phase 1 is for.
- [ ] `BEST_HPARAMS.md`'s `## Grid → exp index` section is an empty stub, so no `exp-N`
      can be decoded from it.
- [ ] Merge `reinvent4` into `main` once Phase 0 passes (recommendation in
      `08-branch-state-2026-12-04.md`; **not acted on, needs the user's go-ahead**).
