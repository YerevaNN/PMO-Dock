# Auditing `saturn`, `genmol` and `genetic_gfn` for seed and budget conformance

**Machine:** `arubani` (see `../MACHINES.md`). **Date:** 2026-12-08.
**Status:** audit complete; two defects fixed, two flagged and left alone.
**Verified on job `500470`** (100 passed, 10 s). No experiment was run or re-run, and no
existing number changes.

This finishes the audit begun in `09-launcher-conformance-audit.md`, whose open item 3
recorded that these three methods have no `.slurm` files and were therefore never
scanned.

## Result by method

| method | seeds | budget | verdict |
|---|---|---|---|
| `saturn` | `--seeds required=True` (hit and lead) | `--max_oracle_calls required=True` | **clean** |
| `genmol` | required in both runners | lead 1000, hit 3000 | **clean** |
| `genetic_gfn` | two wrong defaults | one wrong default | **two defects, fixed** |

**`saturn` is clean by design.** `saturn_hit_runner.py` and `saturn_lead_runner.py` make
both `--seeds` and `--max_oracle_calls` required, so there is no default to be wrong.
(`saturn_lead_runner.py:242`'s `default=[0, 1, 2]` is `--start_mol_idx`, the three lead
seed *molecules*, not random seeds. That is correct.)

**`genmol` is clean.** `genmol_hit_runner.py` requires both. `genmol_lead_runner.py`
defaults the budget to 1000, and `scripts/exps/{lead,hit}/run.py` default to 1000 and
3000 respectively — all matching the paper.

## Defect 1 — `genetic_gfn` lead beta sweep: 10x the protocol's oracle spend

`genetic_gfn/multi_objective/submit_lead_task_beta_sweep_submitit.py`:

```python
parser.add_argument("--max_oracle_calls", type=int, default=3000)
parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
```

Both wrong for lead, and they compound:

| | default | paper (§2.2) | factor |
|---|---|---|---|
| budget | 3000 | **1000** | 3x |
| seeds | 10 | **3** | 3.3x |

A default invocation of this submitter spends **ten times** the protocol's oracle calls,
and every score it produces is at a budget no leaderboard row uses. This is the same
defect class as `genetic_chemllama`'s in `09-`, in a different method, found because
that one prompted the wider scan.

Fixed by importing the constants rather than restating them — the file already inserts
the repo root on `sys.path` for `benchmark.actives_loader`, so the import path was
already there:

```python
from benchmark.splits import LEAD_BUDGET, LEAD_SEEDS
...
parser.add_argument("--max_oracle_calls", type=int, default=LEAD_BUDGET)
parser.add_argument("--seeds", nargs="+", type=int, default=list(LEAD_SEEDS))
```

## Defect 2 — `genetic_gfn` lead array: wrong seeds, and delta=0.4 in the grid

`genetic_gfn/multi_objective/submit_lead_task_slurm.sh`:

```bash
#SBATCH --array=1-90%20
TARGETS=('parp1' 'fa7' '5ht1b')
SEEDS=(1 2 3 4 5)
SEED_MOL_INDICES=(0 1 2)
THRESHOLDS=(0.4 0.6)
```

Two separate violations in one grid:

1. **Five seeds starting at 1.** Lead takes three, 0–2 (`LEAD_SEEDS`). Starting at 1
   also meant seed 0 was never run by this path at all.
2. **delta = 0.4 is in the grid.** The paper studies it only as a transfer/sensitivity
   study (Appendix F.3, which reports that settings tuned at 0.4 do *not* reliably
   transfer to 0.6), and the user's standing instruction is lead at 0.6 only. Half of
   these 90 tasks were spending the machine on a setting that cannot reach the
   leaderboard.

Corrected to 3 × 3 × 3 × 1 = **27** tasks, with `--array=1-27%20`.

**A third problem surfaced while fixing it.** The `#SBATCH --array=` range is a literal
and cannot read the bash arrays below it, so the two can drift — and had. With the range
left at 90, task ids past the end of the grid index an empty `TARGETS` entry and the job
runs with an **empty target name** rather than failing. A guard now refuses them:

```
ERROR: array task 28 is outside the grid of 27 combinations.
       Fix the '#SBATCH --array=1-27' line.
```

Verified by extracting the index arithmetic and running all 27 ids: 27 rows, **27
distinct (target, seed, seed_mol, threshold) combinations**, and id 28 refused with
exit 1.

## Flagged, not changed

**`submit_beta_sweep_submitit.py`** defaults to `--max_oracle_calls 3000` with
`--target 6nzp`. 6nzp is the specificity target and 3000 is the correct spec budget, so
the budget is right. Its `--seeds default=[0]` is a single seed where spec takes three —
but this is a hyperparameter beta sweep, where seed count is a cost decision rather than
a protocol one, and the file also hard-codes `LEAD_SMILES` for a similarity objective,
so what task it really represents is not clear from the code. **Left alone pending a
ruling.**

**`submit_lead_task_slurm.sh` has no `#SBATCH --partition` line at all.** Its directives
are job-name, output, error, array, time, mem, gres and cpus-per-task. On `arubani` that
means the default partition rather than `a100`, which `CLAUDE.md` forbids; on
`yerevann-cluster` the default is one of the explicitly forbidden `defq`/`all*`. Adding
`a100` would break it on the other machine, so this is left for the same decision that
governs the other cross-machine scripts. **This script should not be submitted on
`arubani` as it stands.**

## A defect in yesterday's own test

`09-`'s scanner globbed `*.slurm`. `submit_lead_task_slurm.sh` is a `#SBATCH` array
submitter that happens to carry a `.sh` suffix, so the scan walked straight past the
`SEEDS=(1 2 3 4 5)` above. The helper now globs both suffixes, and a third pattern
covers the bash-array form that neither earlier pattern matched.

That is worth recording as a habit rather than a bug: a conformance scan keyed on file
extension checks the files it happens to be able to name.

## Tests

Five new tests (`benchmark/tests/test_paper_conformance.py`), bringing the suite to 100:

- `test_submitter_defaults_match_the_paper` — parses the `argparse` defaults of four
  Python submitters with `ast` and checks `--seeds` and `--max_oracle_calls` against
  their task category. Parsed rather than imported, so an optional dependency
  (`submitit`) cannot turn the check into a skip.
- `test_genetic_gfn_lead_submitter_takes_its_defaults_from_splits` — pins the import,
  since the test above deliberately lets a *name* through unchecked.
- the two scanners from `09-` now cover `*.sh` as well as `*.slurm`, and a third seed
  pattern.

**Non-vacuity checked against `git archive HEAD`.** On the pre-fix tree the new checks
fire, each naming exactly the defect above:

```
SHELL seed literals on HEAD:
   genetic_gfn/multi_objective/submit_lead_task_slurm.sh: SEEDS=(1 2 3 4 5)
SUBMITTER on HEAD: --max_oracle_calls default=3000
SUBMITTER on HEAD: --seeds default=list(range(10))
```

**Job `500470`**: `COMPLETED`, 10 s, **100 passed**.

## Open items

1. **`submit_beta_sweep_submitit.py`'s task identity is unclear** — a `6nzp` target with
   a hard-coded lead SMILES and one seed. Needs a ruling before its seed count can be
   called right or wrong.
2. **No `#SBATCH --partition` in `submit_lead_task_slurm.sh`**, and the same
   cross-machine question as `genetic_chemllama`'s launcher (`09-`, open item 1).
3. **Still no runner-level enforcement.** Carried forward from `09-`: the checks are at
   the submission layer and in tests. A runner handed an off-protocol budget or seed
   count still accepts it.
4. **No `genetic_gfn` lead result exists on `arubani`, so defect 1 never produced a
   number here.** `/nfs/dgx/raid/chem/gor/results/genetic_gfn/` contains only
   `hparams_default/`, and every run under it is a `6nzp` specificity run (antitargets
   `7uyt`, `7uyw`, `5ut5`) — for which 3000 calls is the correct budget. There is no
   `lead` directory and no lead `molecules.csv` anywhere in that tree. **Whether
   `yerevann-cluster` holds lead results from this submitter is not checked** and cannot
   be from here.
