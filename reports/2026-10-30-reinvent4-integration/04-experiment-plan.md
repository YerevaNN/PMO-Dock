# Experiment plan

Nothing here has been run. Every row is a plan until a SLURM job id appears beside it.

Start the docking service before any phase — REINVENT4 has no inline docking:

```bash
export DOCKING_VINA_URL=http://127.0.0.1:5050
./benchmark/docking_oracle/start_oracle.sh
```

## Phase 0 — smoke

One target, one seed, budget 300. Before any sweep.

```bash
sbatch reinvent4/slurm/hit.slurm http://<oracle-host>:5050 \
  --oracle_name parp1 --seeds 0 --max_oracle_calls 300
```

On `arubani`, `reinvent4/slurm/smoke.slurm` does this in one self-contained job — it
starts the oracle on `127.0.0.1` inside its own allocation, so there is no hostname
coordination and no long-lived oracle job to clean up. Prefer it there.

Pass requires **all** of:

- [ ] job exits 0 (via `BudgetExhausted` → `StageInterruptedControlled`, not a crash)
- [ ] `history.csv` has exactly **300** data rows — the budget invariant end-to-end, not
      just in unit tests
- [ ] column set matches Saturn's, and `benchmark/metrics/task_metrics.py` computes a hit
      rate from it without modification
- [ ] agent checkpoint written, REINVENT4 summary CSV present
- [ ] wall-clock and GPU memory recorded, to size the real runs

Phase 0 is the only place the budget invariant is checked against the *real* REINVENT4
sampling loop rather than against a stubbed component. If it fails, nothing downstream is
trustworthy.

## Phase 1 — hparam sweep

One protein (`parp1`) and one antitarget pair (`6nzp_7uyt`), seeds 0–2.

| Grid | Axes | Combos |
|---|---|---|
| `hit/hparams.yaml` | σ ∈ {128,256,512} × batch ∈ {32,64} × DF ∈ {Murcko, ScaffoldSimilarity} | 12 |
| `spec/hparams.yaml` | same | 12 |
| `lead/hparams.yaml` | σ ∈ {128,512} × batch ∈ {32,64} × distance_threshold ∈ {100, 99999} × temperature ∈ {0.8,1.0,1.2} × DF bucket_size ∈ {25,1000} | **48** |

**Corrected 2026-12-04** (see `09-generator-modes-and-tuning.md` §3c–§3d and
`../2026-12-04-arubani-port/00-overview.md`). The σ ranges were `{64,128,256}` and
`{64,128}`, justified by "saturn's best is 64 on hit", which `BEST_HPARAMS.md` —
the declared source of truth — contradicts: σ=256 on hit, 512 on lead and spec. The lead
grid also gained `temperature` (Mol2Mol-only and live, and the lever this task turns on)
and a `bucket_size` axis making the diversity-filter question measurable.

**The lead grid is now larger than the lead headline run.** 48 combinations × 3 seeds ×
1000 calls = 144k oracle calls, against Phase 2 lead's 90k. Do not submit it whole before
Phase 0 produces a per-run walltime. Screen at one seed with `--search_range`, then
re-run the surviving corner at three. If it still does not fit, cut `temperature` to
{0.8, 1.2} first.

Reasoning behind the axes:

- **σ** — REINVENT4 defaults to 128; `BEST_HPARAMS.md` records Saturn's best as 256 on
  hit and 512 on lead and spec. Bracket the REINVENT4 default and Saturn's choice.
- **batch_size** — the sharpest knob under a tight budget. Smaller batch buys more
  gradient steps per oracle call, which is precisely what REINVENT4 lacks relative to
  Saturn's augmentation rounds. If REINVENT4 closes the gap at batch 32, that is itself a
  finding about *why* Augmented Memory helps.
- **diversity filter** — Murcko bucketing vs. Dice-similarity bucketing (note: upstream
  docstring says Tanimoto, code uses Dice).
- **distance_threshold** (lead only) — Mol2Mol's distance penalty damps molecules the
  prior finds unlikely, so this governs how far the agent may drift from the seed. `99999`
  effectively disables it.
- **temperature** (lead only) — live for Mol2Mol and inert for the two RNN priors
  (`setup_sampler.py` gates it on `TRANSFORMERS`). It trades analogue diversity against
  staying near the seed, which is the lead task's central tension.
- **diversity_filter.bucket_size** (lead only) — 25 (the inherited default) vs 1000 (the
  full lead budget, so the bucket never fills).

**On the DF and lead.** The earlier plan dropped the DF *axis* from the lead grid on the
reasoning that "with a single seed molecule, scaffold bucketing mostly fires on the seed's
own scaffold, which is the one we want to keep". That reasoning was right and the
conclusion was wrong: dropping the axis did not drop the filter. Both lead configs still
declared a top-level `IdenticalMurckoScaffold` with `bucket_size: 25`, which
`run_staged_learning.py:278` honours, so the hazard stayed live and merely became
unmeasured. The configs now default to a bucket as large as the budget, and the axis is
back so the question is answered rather than assumed. `history.csv` is written pre-DF, so
this was only ever an optimization hazard, never a metrics one — which is exactly why it
could sit there unnoticed.

**Never a grid axis: `sample_strategy`.** `setup_sampler.py:63` sets the beam width to
`batch_size` and `beamsearch` is deterministic, so all three seeds of such an arm would
produce identical molecules and the seed spread would be zero for this method alone.
Frozen at `multinomial`; `reinvent4/tests/test_hparam_grids.py` enforces it.

Use `--search_range 0 4` to run a slice while debugging.

## Phase 2 — headline runs

At the Phase 1 best config, `--reward_type geam`:

| Task | Targets | Seeds | Budget | Runs |
|---|---|---|---|---|
| hit | 5 proteins | 0–9 | 3000 | 50 |
| spec | 5 antitarget pairs | 0–2 | 3000 | 15 |
| lead (Mol2Mol) | 5 proteins × 3 start mols × 2 thresholds (0.4, 0.6) | 0–2 | 1000 | 90 |
| lead (LibInvent) | 14 of 15 seeds × 2 thresholds (0.4, 0.6) | 0–2 | 1000 | 84 |

LibInvent cannot run `5ht1b` start molecule 2 — no R-groups to decorate. Report lead
LibInvent on 14 of 15 seeds and say so; do not silently average over a smaller set.

Metrics come from `benchmark/metrics/task_metrics.py` unchanged: hit rate for hit, best
docking among constraint-passers for lead, mean top-10 margin for spec.

## Phase 3 — the ablations that are the actual contribution

### 3a. Augmented Memory ablation

REINVENT4 (one gradient step per oracle batch) vs. Saturn (10 augmentation rounds +
selective purge), matched budget, matched σ, matched DF, de novo RNN both sides. This is
the cleanest measurement of what Augmented Memory buys that the literature has.

Confound to control: Saturn's backbone is Mamba by default. Run Saturn's **RNN** variant
for the headline comparison, or report both and be explicit that the Mamba comparison
confounds backbone with replay.

### 3b. Curriculum

Single-stage vs. two-stage (stage 1 QED+SA only → stage 2 adds docking), matched total
budget. Tests whether spending early budget on cheap filters pays off — a question the
benchmark cannot currently ask, since no incumbent method has staged scoring.

Note from the upstream reading: REINVENT4 rebuilds its scoring cache per stage. Our
component's counter is global across stages, so the budget is honoured, but a molecule
regenerated in stage 2 **is** re-scored and does consume budget. State this in the paper.

### 3c. Seeded vs. de novo on lead (optional, high value)

Mol2Mol vs. the plain Reinvent de-novo prior on the *same* lead tasks, same budget. Isolates
what the seeded generator contributes, independent of REINVENT4-vs-Saturn. If seeding wins
clearly, that is the paper's strongest single result, because it is a capability gap rather
than a tuning difference.

## Reporting

Each phase gets a file in this directory: `05-phase0-smoke.md`, `06-phase1-sweep.md`, and
so on. Every table carries its SLURM job ids, the config that produced it, and the oracle
budget. Per `reports/README.md`: a number without provenance is not a result.
