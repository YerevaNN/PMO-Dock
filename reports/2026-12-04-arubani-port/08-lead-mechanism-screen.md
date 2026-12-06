# The lead mechanism screen: a free warm-up stage and a pre-docking similarity gate

**Machine:** `arubani` (see `../MACHINES.md`). **Date:** 2026-12-07.
**Status:** implemented, tested on job `500443` (188 passed, 3 skipped), **submitted as
job `500444`, which has not started.** No result in this file is a measurement of the
screen; the only measurements quoted are from earlier jobs and are labelled with them.

## Why

Lead saturates. Job `500416` ran the shipped `lead_m2m.json` on six validation tasks for
3 h 27 m and **FAILED on walltime with 4,281 of 6,000 oracle calls**; only two of its six
runs reached the 1000-call budget. The cause is structural, not configurational, and is
visible in REINVENT4's source: `runmodes/RL/learning.py:72` assigns `self.seed_smilies`
once and `:115` reads it on every step, and `Mol2MolLearning` overrides only `score()`
and `update()`, never the loop. So for all 1000 calls the model is asked for analogues of
**the same fixed x₀** while RL concentrates its output distribution — a monotonically
rising duplicate rate. Duplicates cost a step and no budget, so the run burns wall-clock
without buying calls.

Two mechanisms were proposed by the user to attack this, and a third axis interacts with
both. They are screened together as a 2 × 2 × 2 factorial at **one frozen generator
point**, rather than crossed with the 48-point generator grid — that cross is 384
combinations, 6,912 runs, and months of this machine at the only lead throughput ever
measured. Tuning 48 generator points for a mechanism that may be inert is the wrong order
of work.

## The grid

`reinvent4/lead/screen_hparams.yaml`, `exp = 4*warmup_i + 2*gate_i + bucket_i`.

| exp | warm-up | `dock_gate` | `bucket_size` |
|---|---|---|---|
| **0** | off | off | 1000 | **baseline — `lead_m2m.json` as shipped, the config of jobs 500401/500416** |
| 1 | off | off | 25 | |
| 2 | off | 0.4 | 1000 | |
| 3 | off | 0.4 | 25 | |
| 4 | on | off | 1000 | |
| 5 | on | off | 25 | |
| 6 | on | 0.4 | 1000 | |
| 7 | on | 0.4 | 25 | |

8 combinations × 6 validation tasks × 3 seeds = **144 runs = 144,000 oracle calls**.
Budget 1000, δ = 0.6, seeds (0,1,2) — all fixed by arXiv:2610.19011 §2.2, not chosen here.

Frozen, and why: `sigma` 128 (hit measured this axis null, F = 0.30, p = 0.741; 128 is the
shipped default), `batch_size` 64, `distance_threshold` 100, `temperature` 1.0 — all at
the shipped value, so exp-0 is a true control. **`batch_size` 64 contradicts hit's weak
preference for 32** (1.041×, p = 0.032, which does not survive Bonferroni): hit is
call-bound and a smaller batch buys more gradient steps per call, but lead is wall-clock
bound and halving the batch doubles the steps needed for the same 1000 calls. **This
trade is unmeasured on lead.**

## What was built

**`dock_gate`** (`comp_pmodock.py`) — refuse to dock a molecule whose Tanimoto similarity
to the lead is below the gate. Previously `_score_batch` called `vina.predict` *before*
computing similarity, so a molecule that could never clear δ = 0.6 still cost a call.
Gated molecules are excluded from `fresh` before the budget is reserved, so they cost **no
oracle call and no history row**, and score **0.0 rather than NaN** — NaN is masked out of
the RL update, while 0.0 is a real "too far" signal. `0.0` disables the gate and is the
default, so every existing config is unchanged.

Deliberately **not** defaulted to `sim_thr`: gating at the task threshold would discard
exactly the sim-0.5-with-a-strong-dock molecules that carry information. `0.4` is
saturn's own floor (`saturn/oracles/docking/geam_oracle.py:305`,
`similarity_range = [0.4, 1.0]`), so the value is borrowed from a method already in this
benchmark rather than invented.

`gate_stats.json` is written beside each `history.csv` every batch (seen / blocked /
oracle_calls). Without it a slow gated run is indistinguishable from a stalled one, and
it is rewritten each batch so a walltime kill still leaves a usable record.

**The warm-up stage** (`runner_common.apply_warmup_stage`) — a similarity-only first
stage, prepended to the stage list. It scores **no oracle calls at all**, so it is free
in budget while moving the agent into the lead's neighbourhood before the budgeted stage
starts. Termination is fixed rather than swept, so warm-up *length* is not a grid axis:
`max_score` 0.65 (above δ = 0.6 with margin, below collapse onto x₀, which is the argmax
of a similarity-only objective), `min_steps` 5, `max_steps` 300. These OR together in
REINVENT4's own loop — `learning.py:114` bounds the loop by `max_steps` and `:155` breaks
on `SimpleTerminator`, which is `step > min_steps and score >= max_score` over the batch
MEAN score (`terminators.py:46`).

`min_steps` is **5, not the schema default of 50** (`runmodes/RL/validation.py:51`). At 50
the band condition could not fire for the whole plausible length of a warm-up.

**`max_steps: 300` is a guess.** No sampling-only step rate has ever been measured on this
machine. It is a safety net, and which condition actually fired is readable from the
stage logs.

## Three things that would have broken silently

1. **`runner_common.pmodock_params` indexed `config["stage"][0]`** and `set_budget` looped
   every stage expecting a `PMODock` component. Prepending a warm-up stage breaks both.
   Fixed: the former searches for the stage carrying PMODock, the latter skips components
   without one.

2. **REINVENT4's config is `extra="forbid"`** (`reinvent/validation.py:9`), so the
   warm-up flag cannot ride along as a config key. It is carried through `expand_hparams`
   as a reserved `_warmup` key and **popped** by `apply_warmup_stage`, which is called
   unconditionally for that reason. Provenance is not lost: the warm-up is recorded in
   `config.json` as the extra stage it becomes, which is better evidence than a flag.

3. **A global diversity filter is shared across stages, and with `purge_memories: false`
   its memories are RETAINED between them** (`run_staged_learning.py:274-285`). The
   warm-up drives the agent into the lead's own Murcko scaffold, so at `bucket_size: 25`
   it would fill that bucket and hand the scoring stage a filter that is **already full** —
   the warm-up arms would be crippled by construction rather than by the mechanism under
   test. `apply_warmup_stage` therefore forces `purge_memories: true`, which is a no-op
   for the four single-stage arms and so costs the comparison nothing.

## A measured finding: REINVENT4's Tanimoto component is not the benchmark's

Job `500441` was meant to confirm that upstream's `TanimotoSimilarity`, asked for radius 2
with neither counts nor features, reproduces the benchmark's similarity. **It does not.**

| molecule | upstream | `comp_pmodock` |
|---|---|---|
| `c1ccc(cc1)C(=O)Nc1ccc(C)cc1` | 0.73077 | 0.73077 |
| `CCO` | 0.0 | 0.04 |

`reinvent/chemistry/conversions.smiles_to_fingerprints` returns **unfolded** sparse
fingerprints; `comp_pmodock.py:171,297` uses `GetMorganFingerprintAsBitVect(mol, 2, 2048)`,
**folded**, and folding collides bits. The two agree exactly where molecules are genuinely
similar and diverge in the near-zero tail, which is collision noise rather than signal.

The difference is small and would very probably not have changed a result — but a warm-up
that climbs a different hill from the one the reward and the leaderboard measure would
produce a null that means nothing. A `LeadSimilarity` component
(`reinvent4/plugins/reinvent_plugins/components/comp_lead_similarity.py`) now computes the
warm-up's score with the benchmark's own fingerprint, and
`test_upstream_tanimoto_component_is_NOT_interchangeable_with_ours` pins the measured
difference so nobody simplifies the component away.

## Tests

`reinvent4/tests/test_warmup_and_gate.py`, 18 tests. Job `500443`: **188 passed, 3
skipped** across `reinvent4/tests` and `benchmark/tests`. They pin: the gate is off by
default; gated molecules never reach the oracle, cost no budget and no history row, and
score 0.0 not NaN; `gate_stats.json` counts; out-of-range gates are refused; the `_warmup`
key is always stripped; a disabled warm-up leaves the stage list untouched; an enabled one
prepends a stage with no PMODock anywhere in it; the termination band and `purge_memories`;
that `pmodock_params` and `set_budget` survive two stages; that the grid is 8 distinct
points with exp-0 the baseline; the similarity differential above; and that a generated
two-stage config validates against upstream's own `ReinventConfig`.

One test bug worth recording: passing `dock_gate=None` explicitly fails pydantic
validation, because the field is `List[float] = None` and the default is reached by
**omission**. That is also how a config which does not mention `dock_gate` reaches the
component, so the test now omits it — testing the real default path.

## Submission

```
GRID=lead/screen_hparams.yaml COMBOS_PER_TASK=1 \
  sbatch --array=0-7%4 --time=20:00:00 --job-name=rv4_lead_screen \
  reinvent4/slurm/lead_sweep_array.slurm
```

**Job `500444`**, 8 array tasks, `--partition=a100`, 32 CPUs, 24 G, 1 GPU each.
Output under `/nfs/dgx/raid/chem/gor/results/sweeps/lead-500444/shard-N-N/`.

`%4` is forced, not cosmetic: 8 × 32 CPUs is 256 against the QOS cap of 128. Four abreast
is exactly the cap, in two waves.

`--time=20:00:00` rather than the script's 7 h default: job `500416` measured 0.344
calls/s aggregate for 6 concurrent runs on 32 CPUs, and this shape runs 9 (the VRAM cap).
Taking that aggregate **without** assuming it scales with workers — the pessimistic read —
18,000 calls per array task is 14.5 h; if it scales linearly, 9.7 h. 20 h is 1.4× the
pessimistic figure. The 7 h default sizes a 6-run screen and **500416 failed on walltime
at it**.

The screen reuses the generator sweep's script rather than copying it, because that script
carries the lead split guard — which refuses held-out (target, start-molecule) pairs — and
a duplicated guard is a guard that can diverge.

## Open items

1. **`500444` has not started.** At submission all eight A100s were held by other users
   and four earlier jobs (`500428`, `500437`, `500438`, `500439`) had been `PENDING
   (Priority)` for ~36 h. The `a100`-only, no-`priority_a100` policy is the user's
   standing decision; this is reported and waited out.
2. **`max_steps: 300` for the warm-up is unmeasured.** Replace it with a number once the
   first warmed run reports which termination condition fired.
3. **Whether the gate binds on `max_steps`.** Gated molecules cost steps and no budget, so
   a gated arm could hit the step cap where the control does not. I earlier said the slack
   must be raised pre-emptively; on the evidence that is wrong — `500416` failed on
   *walltime*, not on `max_steps` (3200 steps at batch 64), so the cap was not the binding
   constraint. `gate_stats.json` plus the row counts will settle it, and the slack is left
   alone until they do.
4. **The distinct-ratio collapse condition was dropped.** It would need a patch to the
   terminator call signature inside REINVENT4's optimisation loop, and it catches little
   the other two conditions miss: collapse onto x₀ drives mean similarity *up* through the
   0.65 band and fires that condition first. Reconsider only if warmed runs idle to 300.
5. **LibInvent has never been run.** `reinvent4/configs/lead_libinvent.json` and
   `--generator libinvent` exist and are wired, and there are zero `history.csv` files for
   it anywhere under the results tree. It is a structural answer to the same saturation
   problem — a fixed scaffold with combinatorial decoration, rather than a fixed x₀ — and
   is the cheapest untried thing in the lead programme.
6. **`reinvent4/lead/hparams.yaml` carries a stale cost figure**: "Phase 2 lead headline
   (90 runs, 90k)". Phase 2 lead is 9 held-out tasks × 3 seeds = **27** runs; 90 is 9 × 10
   and assumed ten seeds for lead. Nothing downstream is wrong — `benchmark/splits.py` and
   the conformance test are correct — but the comment would mislead.
