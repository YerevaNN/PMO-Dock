# Two leaderboard rows: REINVENT4-RNN and REINVENT4-Mol2Mol

**Machine:** `yerevann-cluster`. **Status:** done — 2026-12-26.

## The decision

**Decided 2026-12-26 by the user.** REINVENT4 enters the PMO-Dock leaderboard as **two
separate rows**, not one:

| Row | What it is |
|---|---|
| **REINVENT4-RNN** | the de-novo SMILES RNN prior, on all three families |
| **REINVENT4-Mol2Mol** | the molecule-to-molecule transformer prior |

Three parts to the decision, in the user's terms:

1. **The RNN's lead result is reported even though it is bad.** `38-` settles what the
   number means (`earned 0`: no reported score came from a molecule the model
   generated). It is reported as a measured result about de-novo generation under a
   similarity constraint, not suppressed.
2. **Mol2Mol does not stand in for the RNN on lead.** The earlier plan was one REINVENT4
   row whose lead cell came from whichever variant worked. That is now rejected: a row
   must be one model across the tasks it reports.
3. **Mol2Mol on hit and spec is a possibility, not a commitment.** The intent is a
   complete Mol2Mol row eventually. Nothing is scheduled.

This closes the open item **"Decide the REINVENT4 leaderboard naming policy"**, open
since `06-`, which recommended exactly this split for exactly this reason: one algorithm
across all three families has been shown not to work.

`BEST_HPARAMS.md` already anticipated it — lines 24 and 25 carry two REINVENT4 Lead rows,
one per generator — so the frozen-config table needs no change.

## What REINVENT4-RNN still needs

**Compute: nothing.** All three families are run, scored and verified.

| Family | Validation | Test | Reported |
|---|---|---|---|
| **hit** | 360-run sweep; per-cell table job 442517; grid null on all three axes | Phase 2 job 428510, scored 429048 | `braf` **2.623 %**, `jak2` **10.260 %** |
| **spec** | grid jobs 429068/429069, analysed 435095 (null on all axes); Phase 2 validation 428511, scored 429049 | Phase 2 job 428512, scored 429060 | validation **2.553** / **1.793**; test **2.421** |
| **lead** | 432-run grid, 24 arms, span 0.033 against a per-run sd of ~1.15 | Phase 2 jobs 436089 and 442598 | **8.848** (frozen row) / 8.833, **`earned 0`** |

**Every Phase 2 tree re-verified 2026-12-26**, against the counts `benchmark/splits.py`
requires: hit test **20 of 20** runs (2 targets x 10 seeds), spec test **9 of 9**, spec
Phase 2 validation **6 of 6**, lead test **27 of 27** on each of the two roots. Every one
of the 89 histories holds exactly its budget — 3000 rows on hit and spec, 1000 on lead,
**0 short, 0 long** — and every tree is uniform in its hyperparameters, matching the
frozen row it claims: `128/32/3000` on hit and spec, `512/8/1000` on lead 436089,
`128/32/1000` on the second lead root 442598.

What remains is presentation and one real code gap:

- **`paper_tables.py` has ALREADY emitted the row, under the superseded lead rule.**
  Job **446754** (`/mnt/weka/$USER/results/paper-tables/446754/rows.json`, 2026-12-14)
  carries all three figures over jobs 426193/426194/426195, 429068/429069,
  435534/436257, 428510, 428512 and 436089. Verified 2026-12-26: hit average
  **6.4417 %**, spec **2.4211**, lead **8.8111**.

  Two things about it are stale, and both are the same cause — it scores lead through
  `analyze_lead_screen.score_run`, the OLD 4-tuple rule, consumed in four places:

  1. **The lead number is the superseded metric.** 8.811 is what the old rule gives;
     the current metric (`score_lead_qedsa.py`, the 2026-12-21 filter) gives **8.848**
     on the same tree (job 488956).
  2. **It cannot say `earned`.** It is not silent — `fallback_test` records **3 of 3 on
     every one of the nine test tasks**, and `inception_test` records the dispositions
     (`omitted` on `5ht1b` [2], `stereo-stripped` on `parp1` [2]). Under the old rule
     every test run was a fallback, which carries the same message as `earned 0` by
     different bookkeeping. But the two cannot be told apart in the current output, and
     under the new rule 3 of the 27 runs are seed-wins rather than fallbacks.

  **This is the only code that must change before the RNN row can be re-emitted** — that,
  and the `--method REINVENT4-RNN` label.

### The same fix is on Mol2Mol's critical path, and matters more there

Job **504826** (`research_cpu`, COMPLETED 5 s) scores all three lead test roots under
both rules. `analyze_lead_screen.score_run` defaults to `floor="hit"`, which applies the
**per-target hit docking floor** (`parp1` 10.00, `fa7` 8.50, `5ht1b` 8.7845) on top of
QED/SA/similarity. That floor is exactly what the 2026-12-21 metric change removed.

| root | OLD rule (what `paper_tables` emits) | NEW rule (current metric) | runs differing |
|---|---|---|---|
| RNN `436089` | 8.8111 | **8.8481** | 3 of 27 |
| RNN `442598` | 8.8111 | 8.8333 | 2 of 27 |
| **Mol2Mol `463967`** | **9.5000** | **9.7704** | **7 of 27** |

**The Mol2Mol row is hurt about seven times as much as the RNN's** — 0.27 kcal/mol
against 0.04. The floor forces seven runs that found a genuinely better molecule to be
reported as fallbacks instead. On `parp1` [2] all three seeds are suppressed from
9.8 / 9.7 / 9.5 down to the seed's 8.2, a loss of about 1.5 kcal/mol per run, because
the molecules found beat their seed but not `parp1`'s hit floor of 10.00 — a bar the
seed itself does not clear either.

So this is **not RNN tidy-up deferred into Mol2Mol's way. It is Mol2Mol's own blocker**,
and the RNN row gets fixed for free alongside it. Verbatim in
`40-both-lead-rules-504826.txt`.
- **Emit the row as `--method REINVENT4-RNN`.** The tool already takes `--method`
  (`paper_tables.py:421`) and every root argument is optional, so the split costs two
  invocations, not a rewrite.
- **Three caveats must travel with the row**, each already measured and written up:
  the hit configuration is frozen on *absence* of evidence on all three axes
  (`BEST_HPARAMS.md` †); the spec metric applies none of the spec task's constraints and
  80 % of the molecules setting 2.421 fail them (`39-`); the lead cell is a seed score
  (`38-`).

## What REINVENT4-Mol2Mol still needs

**Lead is nearly done. Hit and spec do not exist.**

| Piece | State |
|---|---|
| lead validation grid | **735 of 864 cells** have a full-budget run; **36 of 48 arms clean** (job 479706). The 129 missing cells are all in the `sigma=128 / batch_size=32` corner; 0 dirty arms anywhere else |
| lead arm selection | **not final** — the re-rank over the repaired root has not been run |
| lead test | Phase 2 job **463967** at `sigma=512, batch_size=32, distance_threshold=99999, temperature=1.0, bucket_size=1000` → **9.770**, `earned 21 of 27`. 6.1 GPU-hours over 5 array tasks |
| hit | **not implemented** |
| spec | **not implemented** |

Four items, in dependency order:

1. **Re-rank the 36 clean arms and redo the `sigma` / `batch_size` marginals.** One CPU
   job, free. Coverage was confirmed by 479706; the per-arm means were never recomputed
   over the repaired data.
2. **Re-check the frozen arm.** `512/32/99999/1.0/1000` ranked 1st on all 891 runs and
   3rd on full-budget runs only (`33-`), and four `512/32` arms were among the dirty
   ones — the frozen arm is itself a `512/32`.
3. **Decide the `128/32` corner.** 342 GPU-hours under the corrected linear model,
   longest run 64.6 h, inside `research`'s 121 h MaxTime. The alternative is to declare
   it unrun and report a 36-arm grid, saying so.
4. **Then emit the row**, lead only, as `--method REINVENT4-Mol2Mol`.

**The risk between (1) and (4):** `paper_tables.py` refuses a test tree whose
`config.json` is not the configuration the validation grid selects — that check is the
whole content of "hyperparameters selected per Section 3.3". If the re-rank selects a
different arm, **job 463967 must be re-run at the new one**. At 6.1 GPU-hours measured,
that is cheap; it is a sequencing constraint, not a cost problem.

## Why Mol2Mol on hit and spec is new work, not a re-run

`reinvent4/reinvent_hit_runner.py:4` states the design plainly: *"Hit and spec share one
runner because both are de novo: the Reinvent SMILES-RNN prior ..."*. The runner has **no
`--generator` switch**; only `reinvent_lead_runner.py:159` has one
(`mol2mol | libinvent | reinvent`).

The reason is not an oversight. **Mol2Mol needs an input molecule, and hit and spec do
not define one.** On lead the input is the seed (`m2m_seed.py` chooses it and records the
disposition). Hit asks for binders of a target with no starting point at all; spec asks
for a 6nzp binder that avoids its antitargets, likewise with none.

So a Mol2Mol hit or spec row requires, before any code:

- **A decision about where the input molecule comes from** — a known active, a sample
  from a prior, a scaffold, or a pool that evolves. Every option is a deviation from the
  benchmark as the paper specifies it, and must be declared in the row, because it
  changes what the task is.
- **A check that the chosen inputs are in the Mol2Mol vocabulary.** `m2m_seed.py`
  documents a silent failure mode: the shipped vocabularies have no `unk_token`, so an
  out-of-vocabulary token is **deleted** from the input and the run proceeds normally
  around a molecule with an atom missing (jobs 449667, 449672). Three of the fifteen
  lead seeds already hit this.

A third variant exists in the wings and is out of scope unless asked for:
`reinvent4/slurm/phase2_lead_libinvent.slurm` is written but has never been run, and
there is no LibInvent result tree on this machine.

## What is not settled

- **How the RNN lead cell is presented** once `paper_tables.py` can distinguish an
  earned win from a seed win. Carried over from `38-`.
- **Whether the Mol2Mol row carries only lead in its first published form**, or waits
  for hit and spec. The decision above permits the first; it does not require it.
- **Where a Mol2Mol hit/spec input molecule would come from.** Raised here, not decided.
