# The docking oracle does not reproduce at a fixed seed

**Status:** `done` — 2026-12-05. Cause identified and measured; a deterministic backend
is implemented, tested and **opt-in**. The decision was taken on 2026-12-05: **keep
`obabel` as the default.** Nothing about the oracle's default behaviour has changed.

> ## The oracle is not reproducible at a fixed seed, by design, as it ships today
>
> With the default backend (`obabel`), **re-running a config at the same seed does not
> reproduce its scores.** Two identical runs disagree on roughly 11/16 molecules on
> parp1 and 6/16 on 6nzp, by a mean of ~0.15 and up to 1.5 kcal/mol (jobs `500325`,
> `500354`). This holds for every method in the repo — `saturn/`, `genmol/`,
> `genetic_gfn/`, `genetic_chemllama/`, `reinvent4/` — and for the HTTP oracle service.
>
> **This is a known, measured and accepted property, not an open bug.** The cause is
> fully understood (§ below), a fix exists and is tested, and the deliberate decision
> was to leave the default alone so that existing numbers stay comparable.
>
> **If you are reading a `history.csv` and wondering why it will not reproduce: this is
> why.** Re-running it will give different numbers. Arm-to-arm comparisons within one
> sweep are still sound — the noise is common to every arm — but a single run's scores
> are not a reproducible artefact, and no report should describe them as one.
>
> To turn reproducibility on deliberately, see `03-decision.md` §4.

> ### Addendum, 2026-12-18 — the 1.5 kcal/mol bound is a `parp1` bound, not a general one
>
> `reports/2026-12-08-yerevann-port/27-the-shard-shape-and-what-replicates-exposed.md`
> re-measured this on `yerevann-cluster` at much larger n: **2,140 repeat dockings of the
> same molecule** (jobs `461819`, `461820`, `453185`), on the three lead-validation
> targets rather than on 16 fixed ligands.
>
> **`parp1` confirms this report exactly** — mean |Δ| 0.185 against the ~0.15 recorded
> here, max 1.40 against 1.5 — on 844 molecules instead of 16, on different hardware.
>
> **`5ht1b` does not.** 21.7 % of its repeat dockings move by **more than 2 kcal/mol**,
> p99 29.3, max 37.8. It is bimodal: the same SMILES either places or clashes, depending
> on the conformer `obabel` happens to produce. `fa7` sits in between (max 3.10).
>
> Nothing here is retracted and the 2026-12-05 decision stands. But the "~0.15, up to
> 1.5 kcal/mol" figure should not be quoted as the oracle's noise in general — it is the
> noise on an easy, rigid target, and it understates `5ht1b` by more than an order of
> magnitude.

**Machine:** `arubani` (all four jobs below).

## Goal

`reports/2026-12-04-arubani-port/04-resource-utilisation.md` §4 established *that* the
oracle does not reproduce — job `500325`, 16 fixed ligands at `seed=0`, two identical
runs disagreeing on 11/16 molecules on parp1 and 6/16 on 6nzp, by up to 1.5 kcal/mol —
and named a suspect it could not test. This work finds the stage responsible, measures
what a fix costs, and recommends one.

## Outcome

**`DockingOracle.gen_3d` was the only unseeded stage, and it was the whole story.**

1. **Open Babel's `--gen3D` is stochastic and unseedable.** Three repeats on the same 16
   SMILES were bit-identical for 3 of 16 (jobs `500350`, `500353`). Every `--gen3D` speed
   setting this build *accepts* behaves the same way; the two that would skip the
   conformer search, `fast` and `fastest`, are **silently ignored** by the binary. The
   Python API is no better.
2. **qvina02 is innocent.** With the `.mol` held fixed and `--seed 0`, **0 of 16**
   molecules moved across three repeats, on both parp1 (exhaustiveness 1) and 6nzp
   (exhaustiveness 8, `--cpu 2`) — reproduced on two separate jobs, `500350` and `500353`.
3. **A seeded RDKit ETKDGv3 backend makes the whole oracle reproducible**, end to end:
   **0 of 16** changed on both targets (job `500354`), against 11/16 and 6/16 for Open
   Babel in the same job.
4. **It costs nothing in time.** 0.433 vs 0.500 s/molecule on parp1 and 2.16 vs 2.28 on
   6nzp, at 8 docking slots — the deterministic path is **5–13 % faster**. Since the
   default was kept, **that speed-up is currently unrealised** (`03-decision.md` §4.1).
5. **It does move the scores**, by a mean |Δ| of 0.20 (parp1) and 0.22 (6nzp) — about the
   size of the run-to-run noise it removes. Ranking largely survives: Spearman **0.933**
   and **0.915**; mean level shifts `+0.04` and `+0.18` kcal/mol.

### The decision — 2026-12-05: keep `obabel`

This report recommended switching the default to `rdkit`. **The user decided to keep
`obabel`**, and that decision stands: `DEFAULT_GEN3D_BACKEND` is `"obabel"` and the
seeded path is opt-in. The reason the recommendation lost is the one that outweighs the
measurements above — flipping the default rebases every number this benchmark has ever
produced, across all five methods and the HTTP service at once, and comparability with
the existing body of results was worth more than reproducibility of new runs.

**The consequence is stated plainly above and is not a loose end: the oracle is
non-reproducible at a fixed seed in normal use, and that is now documented behaviour.**

**The opt-in path stays.** `DOCKING_GEN3D_BACKEND=rdkit` costs one line in a launcher and
is fully tested. `03-decision.md` §4 says what to set, what changes, and the one rule
that comes with it: numbers produced with it are **not** comparable with numbers produced
without it.

### What it means for existing results

- **Arm-to-arm comparisons stand.** The noise is common to every arm; it inflates
  variance but does not bias a comparison. The hit sweep (array `500310`) is unaffected.
- **Per-run reproducibility was never real.** Re-running a seed does not reproduce its
  `history.csv`, and no report should claim it does.
- **The benchmark's seed-to-seed spread is part method variance and part oracle noise**,
  and nothing recorded so far separates them. The opt-in backend makes that split
  measurable in a short job without touching the default — `03-decision.md` §5.

## Where things live

| What | Where |
|---|---|
| Oracle | `benchmark/docking_oracle/docking.py` — `gen3d_backend()`, `DockingOracle._gen_3d_rdkit` |
| Regression test | `benchmark/tests/test_oracle_determinism.py` (16 tests) |
| Probe | `benchmark/tests/probe_oracle_determinism.py` — stages `gen3d`, `levels`, `dock`, `e2e` |
| SLURM | `benchmark/slurm/probe_oracle_determinism.slurm`, `benchmark/slurm/probe_gen3d_backend.slurm`, `benchmark/slurm/run_tests_arubani.slurm` |
| Probe output | `/nfs/dgx/raid/chem/gor/results/probes/oracle_determinism/{500350,500353}/`, `/nfs/dgx/raid/chem/gor/results/probes/gen3d_backend/500354/` |
| Job logs | `/nfs/dgx/raid/chem/gor/results/slurm_logs/{probe_oracle_determinism,probe_gen3d_backend,bm_tests}/<jobid>.{out,err}` |

### Jobs

| Job | What | Result |
|---|---|---|
| `500350` | stages `gen3d`, `levels`, `dock` | gen3D stochastic; qvina02 deterministic. **The `levels` table from this job is wrong** — see `02-...md` |
| `500353` | the same three stages, with the validity gate added | corrected `levels` table; `dock` verdict reproduced |
| `500354` | `e2e`, obabel vs rdkit, 2 runs × 2 targets | rdkit 0/16 changed; cost and score shift |
| `500355`, `500360` | `benchmark/tests/` under the genmol env | **36 passed** (4.96 s, 4.87 s) |

## Index

| File | What |
|---|---|
| `01-isolating-the-stage.md` | Which of the two stages moves, and how it was separated |
| `02-open-babel-has-no-deterministic-path.md` | Every option tried, including the one that fooled the first probe |
| `03-decision.md` | Cost, score impact, the recommendation, and what it means for existing results |
