# Fixing the Mol2Mol seed truncation

**Machine:** `yerevann-cluster`. **Date:** 2026-12-16.
**Jobs:** 451725 (vocabulary probe, COMPLETED), 451729 (test suite, 383 passed),
451730 (seeded-generator feasibility, COMPLETED).
**Follows:** `22-mol2mol-and-the-other-generators.md`, which found the defect.

## The defect

Mol2Mol takes the lead as model **input**: the runner writes it to `seed.smi` and
REINVENT4 re-encodes that file every RL step. The encoder is
`reinvent/models/transformer/core/vocabulary.py:82`:

```python
if token not in self._tokens:
    if hasattr(self, "unk_token") and (self.unk_token is not None):
        ohe_vect[i] = self._tokens[self[self.unk_token]]
    else:
        ohe_keep_mask[i] = False          # <- the token is DELETED
```

The shipped Mol2Mol vocabularies have no `unk_token` attribute at all (job 449672), so an
out-of-vocabulary token takes the second branch and is **dropped from the sequence**. The
run then starts normally, spends its whole budget and writes a complete `history.csv`,
having optimized around a molecule with an atom missing. Nothing in the logs says so.

This is the opposite of the de-novo RNN path, where `inception.py:129` raises — which is
why that failure was found in a week and this one survived three sweeps.

Three of the fifteen lead seeds trip it (job 449667):

| task | missing token | tokens in | encoded |
|---|---|---|---|
| `5ht1b` mol 0 | `[N@H+]` | 72 | 71 |
| `5ht1b` mol 1 | `[NH2+]` | 26 | 25 |
| **`5ht1b` mol 2** | `[NH+]` | 49 | 48 |

`5ht1b` mol 2 is a **held-out TEST task**, so a Mol2Mol leaderboard row run before this
fix would have included a test task where the generator was handed a molecule the
benchmark never gave it.

## What was ruled out first, by measurement

Job 451725 (`/mnt/weka/gsimonyan/results/tmp/m2m-vocab/probe.py`) checked every candidate
escape before any code was written. All three are dead:

| Escape | Verdict |
|---|---|
| **Another prior.** `m2m_prior_for` picks between `.m2m_high` and `.m2m_medium`; the registry offers four more. | All six Mol2Mol priors are 126–128 tokens and **not one** carries `[NH+]`, `[NH2+]`, `[NH3+]`, `[N@H+]`, `[N@@H+]` or `[nH+]`. The gap is a property of the Mol2Mol vocabulary, not of the checkpoint. |
| **Respelling the same molecule.** `[NH+]` can be written `[N+]([H])`, the hydrogen as an explicit atom — the identical molecule, so free. | `[H]` is **not in the vocabulary either**. Verified by constructing the explicit-H form of all three leads: Tanimoto 1.0000 to the lead, and still one missing token. |
| **Extending the vocabulary.** | The token embedding is sized to the vocabulary. A new token is an untrained row: it would encode without dropping and mean nothing. |

What remains is neutralising, whose cost was measured on the same job:

| task | neutralised form | Tanimoto to the real lead |
|---|---|---|
| `5ht1b` mol 0 | `Cc1nc(-c2ccc(-c3ccc(C(=O)N4CCc5cc6c(cc54)C4(CCN(C)CC4)CO6)cc3)c(C)c2)no1` | **0.8472** |
| `5ht1b` mol 1 | `FC(F)(F)c1cccc(N2CCNCC2)c1` | **0.6571** |
| `5ht1b` mol 2 | `C1=CC2=NC=C(CCCN3CCN(CCc4ccccc4)CC3)[C@H]2C=C1n1cnnc1` | **0.7931** |

All three clear the task's own similarity floor, `LEAD_SIM_THRESHOLD = 0.6`. That is the
fact the policy below turns on: the substitute is not merely "close", it is a molecule
that **itself satisfies the constraint the run is scored against**.

## The rule, and why it differs from the RNN's

`reinvent4/inception_seed.py` faced the same vocabulary problem on the RNN and chose to
**omit** the seed rather than neutralise it, because an inception memory seeded with a
0.657-similar molecule would train the agent toward something the benchmark does not
score as the lead, while the run still reported itself as seeded.

That reasoning does not carry over, for two reasons:

1. **Omission does not exist here.** For the RNN the seed is optional — drop inception
   and the run proceeds de novo. For Mol2Mol the seed *is* the model input. The choice is
   between a substitute and no run.
2. **The metric is not at risk.** `comp_pmodock` fingerprints the lead it is handed in
   `lead_smiles`, which is and stays the real molecule from `actives.csv`. So does the
   warm-up stage's `LeadSimilarity`. Only the model's input copy is substituted, and the
   substitution is recorded per run.

`inception_seed.py`'s own other argument now points the other way: *"A missing row is not
a conservative choice; it removes exactly the tasks the generator finds hardest and would
bias the lead row upward."* Refusing `5ht1b` would drop 2 of 6 validation tasks and 1 of 9
test tasks, and no complete Figure 3 lead row could be built.

So `reinvent4/m2m_seed.py` implements a ladder, stopping at the first form the vocabulary
spells:

| Rung | Cost | Used by |
|---|---|---|
| **as-is** | none | 12 of 15 leads |
| **stereo-stripped** | none — the reward fingerprints with `useChirality=False`, so the stripped molecule *is* the lead by the benchmark's measure | no current lead (`[N@H+]` stripped is `[NH+]`, equally absent), kept because it is free and a future seed may need only it |
| **neutralised** | the Tanimoto above, recorded | the three `5ht1b` leads |
| **neutralised + stereo-stripped** | ditto | none currently |
| otherwise | `UnspellableLead` | — |

And one refusal that is the actual policy line: **a substitute below the run's `sim_thr`
is refused, not used.** Seeding a run with a molecule that would not itself satisfy the
task is not a handicap, it is a different task.

## What changed

| File | Change |
|---|---|
| `reinvent4/m2m_seed.py` | **new.** The ladder, the vocabulary reader, the refusal, and the reasoning with its job ids. |
| `reinvent4/reinvent_lead_runner.py` | the `mol2mol` branch resolves the prior *first*, runs the seed through the ladder, writes the chosen SMILES to `seed.smi`, logs a warning when it is not the lead, and writes `m2m_seed.json` beside the config. |
| `reinvent4/reinvent_lead_runner.py:prior_path` | now reads REINVENT4's `prior_registry` instead of stripping the leading dot and appending `.prior`. The old rule gave `m2m_high.prior`, which does not exist; the real name is `mol2mol_high_similarity.prior`. It was never wrong in practice because only `.reinvent` was ever passed to it — but a pre-run check that loads a *different* checkpoint from the one the run loads is a trap, and this fix is what lets `m2m_seed` be called at all. |
| `reinvent4/tools/seeded_generator_feasibility.py` | reports the repair and its cost rather than just "MISSING", and now shares the runner's vocabulary code instead of carrying its own copy of the prior table. |
| `reinvent4/tests/test_m2m_seed.py` | **new**, 40 tests. |
| `reinvent4/README.md` | the "Mol2Mol covers all 15" claim corrected. It never did. |

`m2m_seed.json`, written into every Mol2Mol run directory, records the lead, the
disposition, the missing tokens, what the model was actually given, that substitute's
similarity to the lead and the `sim_thr` it was checked against — the same
self-describing pattern as `inception_seed.json`.

## Verification

**Job 451729** — the full suite, **383 passed, 1 skipped**, in 54 s. The two failures are
the pre-existing `test_paper_conformance.py` ones about `saturn` and `genetic_chemllama`
launcher seed lists; they are unrelated and unchanged. 343 tests passed before this
change, so all 40 new ones pass.

Two of them fail on the runner as it stood:

* `test_every_seed_the_runner_writes_encodes_whole` drives the real `main()` for all
  fifteen lead tasks and asserts, for the SMILES the runner actually wrote, that
  `len(vocabulary.encode(tokens)) == len(tokens)` — the encoder's own verdict, not a
  re-implementation of it.
* `test_the_raw_lead_really_is_truncated` keeps that assertion from being vacuous: the
  raw lead still loses exactly one token, still silently, and `unk_token` is still
  absent. If upstream ever gains one, this fails and the whole repair should be revisited.

**Job 451730** — the feasibility tool re-run after the fix:

```
validation        mol2mol 6/6 runnable (4/6 with the lead itself)   libinvent 6/6
TEST (held out)   mol2mol 9/9 runnable (8/9 with the lead itself)   libinvent 8/9
```

## What this means for the results already on disk

**379** Mol2Mol lead run directories exist under `/mnt/weka/gsimonyan/results`, of which
**126** were given a `5ht1b` seed. Every one of those 126 was handed the raw charged
SMILES and therefore ran on a truncated input — verified by reading `seed.smi` in the
job 426560 tree, which still holds `...[C@]4(CC[N@H+](C)CC4)...`.

Those numbers are not retracted; they are what the screen measured, and the screen's
headline conclusion (Mol2Mol clears the similarity floor where the RNN does not) rests
mostly on the clean `parp1` and `fa7` tasks. But the `5ht1b` columns of `22-`'s per-task
table — mean 0.5533 / 0.5028, 22.0 % / 8.2 % over the floor — are measurements of a
**truncated** generator and should not be quoted as Mol2Mol's performance on those tasks.
Nothing has been re-run.

## Open items

- [ ] The validation grid has still never been run. This fix was a precondition, not the
      grid.
- [ ] No Mol2Mol walltime exists at the real 1000-call budget on this machine. The
      ~1 h/shard figure in `22-` is derived from the RNN grid, not measured.
- [ ] `config_key` / `AXIS_NAMES` / `arm_of` read three axes while `lead/hparams.yaml`
      sweeps five. Job 449674 already read the screen's 4 arms as "2 combinations". This
      must be fixed before a Mol2Mol grid is analysed.
- [ ] Historical Mol2Mol run directories have no `m2m_seed.json`, so an analysis cannot
      tell a truncated run from a repaired one by reading the tree. Absence of the file
      currently means "before 2026-12-16"; if those trees are ever re-analysed, that
      needs to be an explicit check rather than a convention.
- [ ] The `5ht1b` mol 1 substitute sits at 0.6571 against a 0.6 floor. It passes, but it
      is the thinnest margin of the three, and a tier that raised `sim_thr` above 0.657
      would refuse that task outright — correctly, but the row would then be incomplete.
      At a 0.8 tier only `5ht1b` mol 0 (0.8472) would survive; mols 1 and 2 would be
      refused. `sim_04` has never been run and is unaffected: all three clear 0.4.
