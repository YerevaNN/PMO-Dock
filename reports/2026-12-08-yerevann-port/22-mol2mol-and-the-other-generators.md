# Mol2Mol for lead, and what LibInvent and LinkInvent are worth

**Machine:** `yerevann-cluster`. **Date:** 2026-12-15.
**Jobs:** 449665 (first attempt, failed), 449666 / 449672 (prior-blob probes),
449667 (seeded-generator feasibility), 449674 (Mol2Mol similarity by task).

## The question

The REINVENT4 lead row currently uses the de-novo Reinvent RNN and is 100 % fallback: all
27 held-out runs report their seed molecule's own docking score (`20-`, `21-`). Should
lead switch to Mol2Mol, what does that need, and are LibInvent or LinkInvent worth
adopting at all?

## 1. Nothing needs building. Mol2Mol is already the default.

This is the part that was easy to get wrong by assuming. Every piece of the Mol2Mol path
exists and has run:

| Piece | Where | State |
|---|---|---|
| Config | `reinvent4/configs/lead_m2m.json` | validated in the suite |
| Runner support | `reinvent_lead_runner.py --generator mol2mol` | the **default** |
| Prior selection | `m2m_prior_for(sim_thr)`: `.m2m_high` at ≥ 0.5, `.m2m_medium` below | in the registry, on disk |
| Validation grid | `reinvent4/lead/hparams.yaml`, 48 combinations | written, never run whole |
| Sweep launcher | `lead_sweep_array.slurm` | `GENERATOR` defaults to `mol2mol`, `CONFIG` to `lead_m2m.json` |
| Phase 2 launcher | `phase2_lead_m2m.slurm` | written, gated on `PHASE2_LEAD_CONFIG_FROZEN` |
| Runs on the real oracle | jobs 426164, 426165, 426560 | 4 of 8 arms completed, all six validation tasks |

So "what do we need to set up" is not a code question. It is a grid that has never been
run, three gaps below, and one decision.

## 2. The reason to do it: Mol2Mol solves the constraint the RNN cannot

The lead row is null for exactly one reason — nothing clears the Tanimoto 0.6 floor.
Job 449674 re-scores job 426165's Mol2Mol tree with the same per-task similarity tool
`17-` used on the RNN, seed molecule excluded by `inception_seed.lead_forms` in both:

| generator | molecules | mean Tanimoto | ≥ 0.60 | share |
|---|---|---|---|---|
| Reinvent RNN (jobs 435534 + 436257, 24 configurations) | 431,712 | ~0.112 | **1** | 0.0002 % |
| **Mol2Mol** (job 426165, 4 arms) | 71,308 | **0.6086** | **39,694** | **55.7 %** |

Per validation task:

| task | mean | sd | max | ≥ 0.60 | of | share |
|---|---|---|---|---|---|---|
| `parp1` 0 | 0.6600 | 0.0652 | 0.9318 | 10,246 | 11,988 | 85.5 % |
| `parp1` 1 | 0.6220 | 0.0732 | 1.0000 | 8,273 | 11,725 | 70.6 % |
| `fa7` 0 | 0.6666 | 0.0754 | 0.9434 | 10,013 | 11,988 | 83.5 % |
| `fa7` 1 | 0.6437 | 0.0966 | 1.0000 | 7,569 | 11,990 | 63.1 % |
| `5ht1b` 0 | 0.5533 | 0.0653 | 0.8472 | 2,641 | 12,000 | 22.0 % |
| `5ht1b` 1 | 0.5028 | 0.0804 | 0.7667 | 952 | 11,617 | 8.2 % |

> **Correction, 2026-12-16.** The two `5ht1b` rows are a **truncated** generator's. Every
> one of those runs was handed the raw charged SMILES and lost a token on the way into
> the model (§3 below; fixed in `23-`). The numbers are what the screen measured and are
> not retracted, but they must not be quoted as Mol2Mol's performance on those tasks. The
> four `parp1`/`fa7` rows are unaffected.

The screen's own scoring (job 426372, `report.html` §5) agrees from the other side:
**2.2–3.2 molecules per 1000 satisfy the whole constraint set H**, against the RNN's
**0.0**, and 39–56 % of runs fall back rather than 100 %. Arm lead scores run
**8.014–9.072** on the six validation tasks against the RNN's **6.717** — which is the
fallback floor, i.e. the seed molecules themselves.

For scale, the published Figure 2 lead validation averages are Genetic GFN 8.81,
Saturn 8.86, GenMol 9.81, ChemLlama 10.36. Mol2Mol's screen arms sit inside that band.
**This is the difference between a row that measures the generator and a row that
measures `actives.csv`.** It is not a tuning question.

Those screen arms are a *mechanism* screen, not a hyperparameter grid, 4 of its 8 arms
failed, and two arms had 4 short runs each. The numbers are a strong indication, not a
leaderboard claim.

## 3. The finding that was not expected: Mol2Mol silently truncates three seeds

`reinvent4/README.md` says *"LibInvent covers 14 of the 15 lead seeds… **Mol2Mol covers
all 15**, which is why it is the primary lead generator."* The first half is right. The
second is **wrong**, and wrong in the worst available way.

`reinvent4/tools/seeded_generator_feasibility.py` (new) checks every lead seed against
each generator's actual input requirement. Job 449667:

| split | Mol2Mol | LibInvent |
|---|---|---|
| validation (6) | **4/6** | 6/6 |
| TEST, held out (9) | **8/9** | 8/9 |

> **Correction, 2026-12-16.** These are the counts of seeds Mol2Mol can spell *as they
> are*, and they stand. They are no longer the counts of **runnable** tasks: since `23-`
> the three refusals are seeded with a neutralised copy that clears the 0.6 floor, so
> Mol2Mol is 6/6 and 9/9 runnable (job 451730).

The three refusals are the three `5ht1b` leads, and the missing tokens are
`[N@H+]` (mol 0), `[NH2+]` (mol 1) and `[NH+]` (mol 2). Mol2Mol's vocabulary is 128
tokens — four times the RNN's 34 — and it *does* carry `[N+]`, `[N@+]`, `[N@@+]`, `[n+]`,
`[nH]` and `[O-]`. It simply lacks the protonated-amine forms these three leads need.

**The RNN raises; Mol2Mol does not.** `inception.py:129` refuses an inception seed it
cannot tokenize, which is why job 427588 lost three tasks loudly. The transformer's
`Vocabulary.encode` (`models/transformer/core/vocabulary.py:82`) checks for an
`unk_token` attribute, and the shipped vocabulary **has no such attribute** (job 449672),
so it takes the other branch and **drops the token from the sequence**. Measured on the
same job:

| seed | tokens in | encoded | dropped |
|---|---|---|---|
| `5ht1b` 0 | 72 | 71 | 1 |
| `5ht1b` 1 | 26 | 25 | 1 |
| `5ht1b` 2 | 49 | 48 | 1 |
| `parp1` 0 | 32 | 32 | 0 |
| `jak2` 0 | 30 | 30 | 0 |

So the model is conditioned on a SMILES with an atom deleted — and deleting a bracket
atom from a SMILES does not merely lose an atom, it re-parses everything downstream of
it. The run completes, writes a full history, and reports a number.

**The §2 table is the damage.** The four clean tasks average 0.622–0.667 and put 63–86 %
of molecules over the floor; the two truncated ones average 0.503–0.553 and manage
8–22 %. And the ceiling moves: two of the four clean tasks reach Tanimoto **1.0000** and
the other two 0.93–0.94, while the truncated ones top out at 0.8472 and 0.7667 — the
model cannot reproduce a molecule it was never shown. (A 1.0000 is not the seed itself:
the tool removes every canonical form of the lead, so it is a distinct SMILES with
identical ECFP4 bits.)

`5ht1b` mol 0's measured maximum, **0.8472**, is to four decimals the similarity `12-`
recorded for that lead's *neutralised* form against the real one. On mol 1 the
correspondence does not hold (0.7667 observed against 0.6571 recorded), so this is one
striking match rather than a demonstrated law — but it is the right order of mechanism,
and it says the truncation is setting the ceiling rather than merely nudging it.

**`5ht1b` mol 2 is a TEST task.** A Mol2Mol leaderboard row run today would include one
held-out task where the generator was handed a molecule the benchmark did not give it,
with nothing in the output saying so.

The metric is not corrupted: `comp_pmodock` fingerprints the true lead from
`actives.csv`, so the similarity reward and the reported score are measured against the
real molecule throughout. Only the model's *input* is wrong. That is why four completed
arms looked healthy and nobody noticed.

### What the fix looks like

The pattern already exists for the RNN: `reinvent4/inception_seed.py` decides between the
lead, a repaired form and omission, and writes `inception_seed.json` beside every run so
no analysis can later assume a run was seeded when it was not. The same three-way rule
applies here — hand Mol2Mol the neutralised seed, or omit the task, and record which —
with one difference: for the RNN, stereo-stripping is free by the benchmark's own
fingerprint, whereas neutralising a `5ht1b` lead costs real Tanimoto (0.847 / 0.657 /
0.793, `12-`). So neutralising sets an honest, *recorded* ceiling instead of the current
unrecorded one.

## 4. The other two gaps

**Every lead analysis tool reads exactly three axes.** `analyze_sweep.config_key`'s
`AXES` is `(sigma, batch_size, bucket_size)`; `anova_sweep.AXIS_NAMES` is the same three;
`select_lead_config.arm_of` restates them; `validation_cells.py` and `paper_tables.py`
both import `config_key`. `lead/hparams.yaml` sweeps **five** axes — adding `temperature`
and `distance_threshold`, both Mol2Mol-only and both live. A 48-combination Mol2Mol grid
would therefore be pooled into 8 arms of 6 configurations each, silently.

This is not hypothetical: job 449674 read the screen's **4** arms and reported
"6 tasks x **2** combinations", because the screen's axes are warm-up / dock-gate /
bucket and only `bucket_size` is in the key. The collapse is already happening on real
data.

**Walltime for Mol2Mol on this machine is unmeasured.** `phase2_lead_m2m.slurm`'s sizing
is extrapolated from job 500292 on `arubani` and its own header asks for the measurement.
The screen's shards ran 1:44–2:37 at 18 runs each, which is a starting point but not the
grid's shape. Mol2Mol also packs 9 workers per card against the RNN's 18 (VRAM: 1809 MiB
against 1361), so a Mol2Mol grid is slower per oracle call than the RNN grid was.

## 5. What a Mol2Mol lead programme costs

The reference point is the RNN lead grid, not the spec grid: same budget, same six
tasks, same oracle load, one combination per shard. Job 435534 ran **~0:27 per shard**
over 12 shards — 18,000 calls each at 18 concurrent runs. Mol2Mol halves the workers
(9 against 18, VRAM 1809 MiB against 1361), so **~1 h per shard** is the honest first
estimate, and it is an estimate: no Mol2Mol run at the real 1000-call budget has been
timed on this machine. The spec grid is the wrong yardstick — its shards took 5:02–5:58
because a spec molecule docks twice (target and antitarget) and each shard held only 3
concurrent runs.

| grid | combinations | runs | oracle calls | note |
|---|---|---|---|---|
| `lead/hparams.yaml` as written | 48 | 864 | 864,000 | 4× the spec grid. Too much. |
| drop `temperature`, keep `distance_threshold` | 16 | 288 | 288,000 | keeps one Mol2Mol-only axis |
| hit/spec's three axes only | 12 | 216 | 216,000 | same space the other two families were selected over; `temperature` and `distance_threshold` frozen |

The three-axis option needs no tool change and makes the lead row selected over the same
space as hit and spec. The 16-combination option needs the axis fix in §4 first. Either
way `batch_size` deserves the RNN grid's downward range: at budget 1000, batch 64 buys
~16 gradient steps.

Order of work, cheapest first:

1. **Fix the seed truncation** (§3) and pin it with a test. Without this, three of
   fifteen tasks — one of them held out — are running on molecules nobody chose.
2. **Smoke run**, 300 calls, one task, for a real walltime on this machine.
3. **Decide the grid** (§5) and, if it sweeps a Mol2Mol-only axis, fix `config_key` first.
4. **Run the validation grid**, score it with `select_lead_config.slurm`.
5. **Freeze the row** in `BEST_HPARAMS.md` and `test_frozen_hit_config.py`, then
   `PHASE2_LEAD_CONFIG_FROZEN=1 sbatch --array=0-4 reinvent4/slurm/phase2_lead_m2m.slurm`.
6. **Re-render `21-`** with `LEAD_TEST` pointing at the Mol2Mol tree.

Steps 1–3 are hours. Steps 4–5 are the real cost.

## 6. Is switching lead to Mol2Mol fair?

It makes the REINVENT4 row two algorithms: Reinvent for hit and spec, Mol2Mol for lead.
`06-` flags this and recommends labelling the rows by variant. Two things bear on it:

- **The benchmark's other methods already change what they start from, per family.**
  GenMol's frozen lead row is `pool=seed` where its hit row is `pool=random`, and
  `genmol/scripts/exps/lead/run.py:131` shows `pool=seed` starting from
  `lead_seed_smiles(...)`. Saturn's lead row turns on `execute_hallucinated_memory` where
  its hit row leaves it off. Using the given lead as the generator's starting point is
  what the lead task is *for*.
- **The difference is that those are hyperparameters and this is a different checkpoint.**
  That is a real distinction and it is why the row should say `REINVENT4-Mol2Mol`.

`09-generator-modes-and-tuning.md` settled the mapping on 2026-10-30 — Reinvent for hit
and spec, Mol2Mol primary for lead — and the repo already enforces half of it:
`test_configs_validate.py` asserts `hit.json` and `spec.json` carry **no** `smiles_file`
and that both lead configs do. Running the RNN on lead was a later decision (2026-12-09)
taken to get one algorithm across all three families; it has now been measured, and it
measures nothing.

## 7. Mol2Mol for hit or spec: no

Mol2Mol is a seeded transformer — it needs an input molecule, and hit and spec supply
none. The only molecules available are `benchmark/actives.csv`'s lead seeds, which for
`braf` and `jak2` are the **held-out lead tasks'** seeds. Feeding those to a hit run would
invent a task the benchmark does not define and would do it with test-split molecules.
The repo already blocks it structurally (`test_configs_validate.py`, above).

A two-stage algorithm — Reinvent finds hits, Mol2Mol refines the best of them — is
legitimate and interesting, but it is a **new method** with its own budget accounting,
not a configuration change to REINVENT4. Out of scope for this leaderboard row.

## 8. LibInvent: possible, narrower, and it cannot complete the row

Implemented and never run: `--generator libinvent`, `configs/lead_libinvent.json`,
`phase2_lead_libinvent.slurm`, and `scaffold_with_attachment_points` in the runner. It
decorates the seed's Bemis-Murcko scaffold, so the shared core makes the similarity
constraint structural rather than learned.

Job 449667 confirms the README's count and locates the gap precisely: **14 of 15** seeds
have R-groups to decorate (1–4 attachment points), and `5ht1b` mol 2 — a **test** task —
is all scaffold, so the runner raises by design.

That is decisive for the leaderboard: **LibInvent cannot produce a complete Figure 3 lead
row.** Eight of the nine held-out tasks is not a row, and filling the ninth from another
generator makes the row a mixture of two algorithms within one column.

It is also a narrower question than the task asks. Fixing the Murcko scaffold guarantees
similarity by construction, which makes the 0.6 floor nearly free and turns "optimise this
lead" into "decorate this core". Worth one smoke run as an ablation if Mol2Mol
disappoints — the recipe is already in `phase2_lead_libinvent.slurm`'s header — but not
worth a tuning programme and not a candidate for the row.

## 9. LinkInvent: no, and this was already decided

`reports/2026-10-30-reinvent4-integration/09-generator-modes-and-tuning.md` settled it:
*"LinkInvent is excluded by the task definition, not by performance."* It takes **two**
warheads and designs the linker between them. `lead_seed_smiles` returns one whole
molecule, and no PMO-Dock task supplies a fragment pair. Nothing is wired for it — no
config, no `--generator linkinvent`, no launcher — and `09-` says there should not be.
`linkinvent.prior` is on disk only because `env/setup.sh` verifies all shipped priors as
an integrity check.

Adopting it would mean inventing a fragmentation rule — which bond to cut, how to pick
the two warheads — with no canonical answer. Every result would then be a property of
that rule rather than of the method, and the output keeps both warheads by construction,
so the similarity floor would be met for a reason that has nothing to do with
optimisation. **Recommend against.**

## Summary

| generator | hit / spec | lead | verdict |
|---|---|---|---|
| **Reinvent** (RNN) | the row | 100 % fallback, measures nothing | keep for hit and spec |
| **Mol2Mol** | inapplicable — no seed exists | 55.7 % of molecules over the floor, 2.2–3.2 H-passers per run | **the right lead generator**; fix §3 first |
| **LibInvent** | inapplicable | 14/15 seeds; cannot cover a held-out task | ablation at most |
| **LinkInvent** | inapplicable | needs a fragment pair no task supplies | do not adopt |

## Open items

- [ ] **Mol2Mol silently drops a token from all three `5ht1b` seeds, one of them held
      out** (job 449672). Apply `inception_seed.py`'s three-way rule to the Mol2Mol input
      and record the disposition beside each run. Until then, any `5ht1b` Mol2Mol number
      is a number for a molecule nobody chose.
- [ ] **`reinvent4/README.md` says Mol2Mol covers all 15 lead seeds.** It covers 12
      cleanly and truncates 3. Correct it next to the claim rather than in place of it.
- [ ] **`config_key` reads three axes; the Mol2Mol grid sweeps five.** Fix before any
      grid that includes `temperature` or `distance_threshold`, or freeze those two.
- [ ] **No Mol2Mol walltime exists on this machine.** `phase2_lead_m2m.slurm`'s header
      asks for the measurement and still has none.
- [ ] **`reinvent_lead_runner.prior_path` mis-resolves every Mol2Mol prior name**:
      `.m2m_high` → `<base>/m2m_high.prior`, which does not exist; the registry maps it to
      `mol2mol_high_similarity.prior`. Harmless today because only the `reinvent` branch
      calls it, and `.reinvent` → `reinvent.prior` happens to be right. Use
      `prior_registry` instead of re-deriving the mapping.
- [ ] **Inception is Reinvent-RNN only** (`setup/inception.py` guards on
      `model_type == "Reinvent"`, with an explicit upstream `FIXME`). A Mol2Mol lead row
      therefore gets no experience replay where hit and spec do. Report it; do not fix
      upstream.
