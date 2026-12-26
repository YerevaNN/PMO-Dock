# Preparing the REINVENT4-RNN merge into `main`

**Status:** in-progress — 2026-12-27
**Machine:** `yerevann-cluster` (see `reports/MACHINES.md`)

## Goal

Land REINVENT4-RNN as the benchmark's fifth method on `main`, in a state fit for a
public repository attached to the paper. Four decisions were taken by the user on
2026-12-27; this file records them and the work each one implies.

## The four decisions

| # | Question | Decision |
|---|---|---|
| 1 | One `reinvent4/` folder or two top-level folders? | **One folder, two leaderboard rows** |
| 2 | How to isolate the genetic-chemllama work? | **Ask that session to branch its own files** |
| 3 | Keep the `get_log_dir` layout fix? | **Keep, and smoke-test the other methods** |
| 4 | What stops being tracked? | **`reports/`, `slurm/`, `.claude/`, `BEST_HPARAMS.md`** |

### Why one folder (decision 1)

The two rows are not two codebases. `reinvent_lead_runner.py:159` already takes
`--generator {mol2mol, libinvent, reinvent}`; both rows share `runner_common.py`, the
`comp_pmodock.py` plugin, the oracle client and the config schema, and
`reinvent_hit_runner.py` is RNN-only by design, so there is no Mol2Mol hit code that a
second folder could hold. The other four methods are one folder per **codebase**, not
per leaderboard row, and `BEST_HPARAMS.md` already carries two REINVENT4 lead rows out
of this one folder.

**Rejected:** two top-level folders. It would duplicate the shared runner and plugin, or
require a third shared folder — worse than either option on offer.

## Did the REINVENT4 work harm the benchmark core? — job 505796

**No, on every check that could be run without repairing three stale launchers.**

Three committed changes touch all five methods:

| Change | What it does |
|---|---|
| `benchmark/experiment_utils.py:get_log_dir` | `suffix` moved from after `exp-N` onto the date |
| `benchmark/docking_oracle/docking.py` | semaphore `0.9x -> 1.5x` cores; `cpu_count()` -> `sched_getaffinity` |
| `benchmark/docking_oracle/oracle_app.py` | refuses to serve with 0 receptors; `/health` can say `degraded` |

The first is the only behaviour change visible to another method, and its blast radius
is narrower than it looks. Every caller passes `suffix="-hparam" if args.hparam_config
else ""` and no `task_type`, so:

* **ordinary run** (`suffix=""`) — old and new paths are **byte-identical**;
* **sweep** (`suffix="-hparam"`) — old `.../<date>/exp-0/-hparam/`, new
  `.../<date>-hparam/exp-0/`. The old form was the defect: a directory named literally
  `-hparam`.

`benchmark/tests/test_log_layout.py` already pins this, parametrised over `saturn`,
`genetic-genmol`, `genetic_gfn`, `genetic` and `reinvent4`.

### The smoke run

`43-core-smoke-505796.txt`. Each method's runner imported **in that method's own conda
env**, then the core surface it calls exercised. **24 of 24 checks passed.**

| Check | saturn | genmol | genetic_gfn | reinvent4 |
|---|---|---|---|---|
| runner module imports | PASS | PASS | PASS | PASS |
| `get_log_dir`, plain run | PASS | PASS | PASS | PASS |
| `get_log_dir`, sweep, no bare `-hparam` | PASS | PASS | PASS | PASS |
| semaphore sized from the cpuset | PASS | PASS | PASS | PASS |
| `compute_similarity` self = 1.0 | PASS | PASS | PASS | PASS |
| splits intact, test/validation disjoint | PASS | PASS | PASS | PASS |

**What this does NOT cover, stated as uncovered.** It is not an end-to-end optimisation
run. The three legacy launchers cannot be run as they stand — `saturn/run_saturn_hit.slurm`
and `genmol/run_genmol_spec.slurm` both declare `--partition=all`, which does not exist on
this cluster, saturn's hardcodes `/home/molopt/Even-More-PMO/`, and all three have their
conda activation commented out. Repairing them is separate work, and those files are in
the `slurm/` set that decision 4 takes out of the public repo anyway.

An earlier run of the same job (**505793**) reported two failures. They were a defect in
the test harness, not in the code: `saturn/` and `genmol/` were missing from `PYTHONPATH`.
Fixed and re-run as 505796.

## Isolating the chemllama work (decision 2)

The contamination is wider than `genetic_chemllama/`. Sorted by modification time the
working tree splits cleanly at **2026-12-24**:

| Workstream | Paths |
|---|---|
| REINVENT4 (<= 12-21) | `benchmark/docking_oracle/*`, `oracle_saturation.slurm`, `test_docking_scratch_dir.py`, `paper_figure_rows.json`, `lead_seed_vs_constraints.*` |
| **chemllama (>= 12-24)** | all 14 `genetic_chemllama/` paths **and 7 under `benchmark/`** |

The seven are `redock_actives.py`, `redock_leaderboard.py`, `score_other_methods.py` and
their three launchers, `computers/property_computers.py`, `tasks.py`, and
`tests/test_similarity_handles_bad_fingerprints.py`. The content confirms the split: the
new `.. warning::` block in `benchmark/tasks.py` cites
`reports/2026-12-24-genetic-rl-chemllama/11-what-the-published-numbers-are.md`.

It is also why the suite shows **4 errors** — `genetic_chemllama/oracles/oracle.py:12`
does `from logging_ import logger`, which does not resolve.

**Asked, not taken.** Session "Claude as algorithm designer"
(`local_771a22c3-adb7-4897-a98d-a9090e3a5fec`) is live in this same checkout. It was
messaged on 2026-12-27 with the file list, asked to confirm or correct it, and asked
specifically whether the `compute_similarity` None-fingerprint guard in
`benchmark/computers/property_computers.py` is a core bug fix that should travel to
`main` separately. **No reply yet.** No git operation runs here until it answers, because
two sessions committing in one working tree will collide.

## What stripping Mol2Mol actually costs (decision 3 of the dialog)

Measured, because it is larger than the option implied. Eight files are Mol2Mol- or
LibInvent-only; the flag is wired into shared code as well.

| Kind | Files |
|---|---|
| Delete outright | `m2m_seed.py`, `configs/lead_m2m.json`, `lead_m2m_frozen.json`, `lead_libinvent.json`, `tests/test_m2m_seed.py`, `tests/test_frozen_lead_m2m_config.py`, `tools/seeded_generator_feasibility.py` |
| Surgery | `reinvent_lead_runner.py` — `M2M_*` constants, `m2m_prior_for`, the `m2m_seed_for` seeding block, the `--generator` choices, the default |
| Trim cases | `tests/test_configs_validate.py`, `test_budget_is_spent.py`, `test_lead_reinvent_generator.py`, `test_hparam_grids.py` |
| Trim text | `README.md`, `lead/hparams.yaml`, `lead/screen_hparams.yaml`, comments in four `tools/` files |
| **No work needed** | the 8 `slurm/` scripts — decision 4 takes `slurm/` out of the public repo anyway |

`runner_common.py` needs no code change: Mol2Mol appears in two comments and no branch.

## Prose density (decision 4)

`reinvent4/*.py` is **13,742 lines at 22 % prose** — 607 comment lines and 2,363
docstring lines. Heaviest: `inception_seed.py` and `m2m_seed.py` at **51 %**,
`runner_common.py`, `analyze_lead_screen.py` and `verify_phase0.py` at 30 %.
`phase2_lead_reinvent.slurm` opens with 35 lines of commentary before its first
`#SBATCH`. Stripping Mol2Mol removes one of the two 51 % files outright.

## Open items

- [ ] **Waiting on the chemllama session** to name its branch and confirm its file list.
      No git operation here until then.
- [ ] Decide whether the `compute_similarity` None-fingerprint guard travels to `main`
      separately — it looks like a genuine core fix that every method wants.
- [ ] Cut the merge branch, strip Mol2Mol, untrack the four local sets, refactor.
- [ ] The three legacy launchers are unrunnable (`--partition=all`, `/home/molopt/`,
      conda commented out). Not blocking the merge, since `slurm/` goes local.
