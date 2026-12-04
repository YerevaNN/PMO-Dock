# 03 — Cost, decision, and what it means for existing results

**Machine:** `arubani`. **Job:** `500354` (`e2e` stage, obabel vs rdkit, 2 runs × 2
targets × 16 ligands, `seed=0` throughout, 8 CPUs). Tests: job `500355`.

## 1. Does it actually fix it, end to end?

Not obabel alone this time — the whole `predict()` path, with the real temp files,
thread pool, semaphore and qvina02.

| backend | target | molecules changed between two identical runs | mean \|Δ\| | max \|Δ\| |
|---|---|---|---|---|
| obabel *(control)* | parp1 | 11 / 16 | 0.156 | 0.400 |
| obabel *(control)* | 6nzp | 6 / 16 | 0.075 | 0.500 |
| **rdkit** | parp1 | **0 / 16** | **0.000** | **0.000** |
| **rdkit** | 6nzp | **0 / 16** | **0.000** | **0.000** |

The control arm reproduces job `500325`'s 11/16 and 6/16 almost exactly, which is the
check that this probe is measuring the same thing. **The rdkit arm is exact.** Combined
with the `dock` stage of `01-...md`, that closes the question: `gen_3d` was the only
unseeded stage, and there is no second noise source hiding behind it.

No molecule failed on either backend (0 of 64 rows carried the `99.9` sentinel).

## 2. What it costs

Wall time per molecule, 16 ligands through the oracle's own 8-wide pool:

| target | obabel | rdkit | |
|---|---|---|---|
| parp1 (exh. 1) | 0.500 s | **0.433 s** | 13 % faster |
| 6nzp (exh. 8) | 2.282 s | **2.162 s** | 5 % faster |

**The deterministic path is cheaper, not dearer.** ETKDG embeds in-process and holds the
GIL, which was the thing worth checking given the oracle's thread pool, and it still
comes out ahead of forking an `obabel` per molecule. This was the open worry in the task
framing — oracle throughput is the benchmark's binding constraint — and it is not a
problem.

## 3. What it changes

A different geometry generator is a different starting structure, so the scores move.
The number that matters is how far, against the noise being removed:

| target | rdkit vs obabel, mean \|Δ\| | obabel's own run-to-run mean \|Δ\| | Spearman ρ | mean level shift |
|---|---|---|---|---|
| parp1 | 0.200 (max 0.8) | 0.156 | **0.933** | +0.038 kcal/mol |
| 6nzp | 0.219 (max 1.2) | 0.075 | **0.915** | +0.181 kcal/mol |

Read: the shift is roughly **the size of the noise it removes**, it is a slight uniform
weakening rather than a reshuffle, and the ranking over molecules — which is what a
molecular-optimization benchmark actually rewards — largely survives at ρ ≈ 0.92–0.93.

## 4. The decision — keep `obabel`; reproducibility is opt-in

Three outcomes were on the table, and this report recommended the first.

**Recommended — make it deterministic.** Free in wall time (§2, it is faster), score
shift the same magnitude as the noise it removes (§3), and without it a re-run of a seed
does not reproduce its own `history.csv`.

**Rejected — average repeats.** Averaging *n* docks shrinks the noise as √n and
multiplies the cost by *n*, on the one resource that binds this benchmark, and still
makes nothing reproducible — only less irreproducible. (The antitarget path already docks
3× and aggregates; that is a scoring choice, for a different reason, and is untouched.)

**Decided 2026-12-05 — leave the default at `obabel` and document the noise.** The user
took this one, and it is the third option above. The measurements did not change; what
outweighed them is comparability: flipping the default silently rebases every number this
benchmark has ever produced, in `saturn/`, `genmol/`, `genetic_gfn/`,
`genetic_chemllama/` and `reinvent4/` at once — and through `oracle_app.py`, which wraps
the same class, so the HTTP service moves with it. The existing body of results was worth
more than reproducibility of new ones.

**So the oracle is non-reproducible at a fixed seed in normal use, and that is now a
documented property rather than an open bug.** `00-overview.md` states it at the top for
anyone who arrives holding a `history.csv` that will not reproduce. §5 below says exactly
what it does and does not invalidate.

### 4.1 The speed-up is real and currently unrealised

`reports/2026-12-04-arubani-port/05-oracle-saturation.md` (jobs `500352`, `500357`,
`500359`, `500361`) puts the oracle's throughput ceiling at **~16 calls/s on ~128 cores**
and finds it almost independent of job shape — so reshaping jobs does not buy throughput.
That makes the rdkit backend's **5–13 %** (§2) the only throughput lever anyone has
measured on this oracle.

Keeping the default means **that gain is not being taken**. It is not an argument to
revisit the decision — comparability was the point — but it should not be forgotten
either: anyone who adopts the opt-in path gets reproducibility *and* the only known
speed-up together.

**One caveat on the size of it.** The §2 timings used the probe's 16 hand-written
drug-like SMILES. Real generated molecules cost **2.2–2.5×** more per call
(`05-oracle-saturation.md`), and they are larger and more flexible, which is exactly what
Open Babel's conformer search scales badly in. The absolute saving per call is therefore
larger than measured here; whether the **percentage** holds on generated molecules is
**not measured** and should not be assumed either way.

### 4.2 Turning it on deliberately

One line in a launcher, or in the environment of the oracle service:

```bash
export DOCKING_GEN3D_BACKEND=rdkit
```

Valid values are `obabel` (default) and `rdkit`; anything else raises at the first call
rather than falling back to the stochastic path, so a typo cannot quietly give you a run
that looks reproducible and is not.

**What changes when you set it:**

| | with `rdkit` |
|---|---|
| Reproducibility | exact — same config, same seed, same scores (§1) |
| Geometry | RDKit ETKDGv3 at `randomSeed = <the seed passed to `predict`>`, then MMFF94 (UFF where MMFF has no parameters) |
| Seeds | different seeds give different geometry, so seed-to-seed spread becomes real method variance |
| Speed | 5–13 % faster on the probe set (§2, and the caveat in §4.1) |
| Scores | shifted: mean \|Δ\| 0.20 / 0.22, Spearman 0.93 / 0.92 vs obabel (§3) |
| Failures | a molecule that cannot be embedded raises and scores `_FAIL_AFFINITY`. There is deliberately **no** fallback to Open Babel: it would make a run look reproducible while a few molecules quietly were not |

**The one rule that comes with it: numbers produced with `rdkit` are not comparable with
numbers produced without it.** Not across methods, not across sweeps, not against
anything in this notebook dated before 2026-12-05. A mixed comparison is a silent error
— the arms differ by a geometry generator, not by the thing under test. If you adopt it,
either re-run the baselines on it or record the backend beside every result and never mix
them. `reports/MACHINES.md` and the method READMEs do not yet carry the backend as
provenance; they would need to.

## 5. What this means for results already recorded

- **Arm-to-arm comparisons stand.** The noise is common to every arm of a sweep, so it
  inflates variance without biasing the comparison. The REINVENT4 hit sweep (array
  `500310`) is unaffected in its grid comparisons, as
  `reports/2026-12-04-arubani-port/04-resource-utilisation.md` §4 already said.
- **Per-run reproducibility was never real**, for any method, for as long as this oracle
  has existed — **and with the default kept at `obabel`, it still is not.** Re-running a
  seed does not reproduce its `history.csv`. This is not a defect awaiting a fix; it is
  the documented behaviour of the oracle as it ships. No report should claim otherwise,
  and any that does is wrong.
- **The reported seed-to-seed spread is part method variance and part oracle noise, and
  nothing recorded so far separates them.** This is the claim worth being careful about:
  it is *not* established that oracle noise dominates, only that it is present and
  un-subtracted. A 3-seed spread across runs of the same config has both in it.

  With the rdkit backend that becomes measurable for the first time: the same config at
  the same seed is now exactly reproducible, so running one config at three seeds gives
  method variance alone, and comparing it against the old spread gives the oracle's
  share. That is a short job, not a sweep. It needs no change of default — the opt-in
  backend is enough to run it — so it stays available despite the decision in §4.

## 6. Files changed

| File | Change |
|---|---|
| `benchmark/docking_oracle/docking.py` | `gen3d_backend()` + `DOCKING_GEN3D_BACKEND`; `_gen_3d_rdkit`; `gen_3d` now takes a seed and `_process_single_molecule` passes it. **Default behaviour unchanged.** |
| `benchmark/tests/test_oracle_determinism.py` | New — 16 tests; see below |
| `benchmark/tests/probe_oracle_determinism.py` | New — stages `gen3d`, `levels`, `dock`, `e2e` |
| `benchmark/slurm/probe_oracle_determinism.slurm` | New — jobs `500350`, `500353` |
| `benchmark/slurm/probe_gen3d_backend.slurm` | New — job `500354` |
| `benchmark/slurm/run_tests_arubani.slurm` | New — `benchmark/slurm/run_tests.slurm` is yerevann-only (`--partition=research_cpu`, `/mnt/weka/...`) and does not run here |

The tests pin, in order of how much they matter: that the **default backend is still
`obabel`**; that an unknown backend is refused rather than silently falling back to the
stochastic path; that `predict`'s seed reaches `gen_3d`; that rdkit reproduces *and*
honours its seed; that bare obabel still does not; and that obabel still ignores
`--gen3D fast`. Jobs `500355` and `500360` (final tree): **36 passed** (these 16 plus the 20 existing
concurrency tests).

## 7. Not done

- The default is **deliberately** not flipped (§4). That is a settled decision, not an
  open item: `obabel` stays, and the oracle stays non-reproducible by default.
- No launcher in the repo sets `DOCKING_GEN3D_BACKEND`, so nothing uses the seeded path
  today. The 5–13 % speed-up of §4.1 is therefore unrealised, and so is reproducibility.
- The backend is not recorded as provenance anywhere — not in `reports/MACHINES.md`, not
  in the method READMEs, not in any result file. It would need to be before anyone mixes
  runs from the two backends (§4.2).
- The oracle-noise-versus-method-variance split (§5) is **not measured**. It is now
  measurable; it has not been run.
- `benchmark/slurm/run_tests.slurm` still carries yerevann-cluster paths. Noticed in
  passing, not touched; `run_tests_arubani.slurm` is beside it rather than replacing it.
- The rdkit path has **no timeout**. `self.timeout_gen3d` is a subprocess timeout and
  this runs in-process, where there is nothing safe to kill; ETKDG's own iteration limit
  is the only bound. Not observed on anything this benchmark generates — the 16-ligand
  probes embedded without a single failure — but it is a real difference from the obabel
  path and would matter for a method that emits very large molecules.
- Whether the 5–13 % holds on **generated** molecules rather than the probe's
  hand-written drug-like set is **not measured** (§4.1).
