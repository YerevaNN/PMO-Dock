# Sizing pilots — hit, spec and lead measured separately

**Machine:** `arubani`. Jobs `500290`, `500291`, `500292`, all 2026-12-04.

Phase 0 (`500290`) sized **hit** and nothing else. Rather than extrapolate it to the
other two tasks, both were measured at the same reduced budget. That turned out to
matter: spec is **14.7×** hit's cost per oracle call, so a hit-derived walltime would
have put the spec jobs at about 20 minutes and SLURM would have killed them at the limit.

## The three measurements

Identical shape in every other respect: budget 300, one target, seed 0,
`--max_workers 1`, `--reward_type geam`, oracle in-allocation on `127.0.0.1`,
`--cpus-per-task=32 --mem=64G --gres=gpu:1`, `MAX_CONCURRENT_DOCKING=16`.

| | hit | spec | lead |
|---|---|---|---|
| Job | `500290` | `500291` | `500292` |
| Config | `hit.json` | `spec.json` | `lead_m2m.json` |
| Task | `hit.parp1` | `spec.6nzp_7uyt` | `lead.sim_06`, parp1, start mol 0 |
| Model | `.reinvent` (RNN) | `.reinvent` (RNN) | `.m2m_high` (transformer) |
| Docks per molecule | 1 @ exhaustiveness 1 | **4** @ exhaustiveness 8 | 1 @ exhaustiveness 1 |
| `sacct` Elapsed | 00:01:49 | 00:25:51 | 00:02:29 |
| Runner walltime | **105 s** | **1547 s** | **145 s** |
| Per oracle call | 0.350 s | **5.157 s** | 0.483 s | 
| Peak host RSS | 1.68 GiB | 1.75 GiB | 1.59 GiB |
| Peak GPU memory | 1361 MiB | 1359 MiB | **1809 MiB** |
| Gate | PASS | PASS | PASS |

All three passed every Phase 0 criterion: exit 0 through `BudgetExhausted`, exactly 300
rows, 300 distinct SMILES, `task_metrics.py` unmodified, checkpoint and summary written.

### What the three numbers say

- **spec costs 14.7× hit per call.** Per molecule it does 4 docks (1 against `6nzp`, 3
  stochastic repeats against the single antitarget, `docking.py:359`), both receptors at
  exhaustiveness 8 against hit's 1 — about **32×** the raw docking work. The measured
  14.7× is lower because 16-way docking concurrency absorbs roughly half. The arithmetic
  and the measurement disagree by 2×, in the direction that favours us, which is the
  argument for having run the pilot instead of multiplying.
- **lead costs 1.38× hit per call at identical docking cost.** Both dock parp1 once at
  exhaustiveness 1, so the whole difference — 0.483 s vs 0.350 s — is Mol2Mol's
  transformer sampling against the RNN's. It also carries the largest GPU footprint,
  1809 MiB, for the same reason. Still 4.4 % of a 40 GB A100.
- **Memory is flat and tiny.** 1.6–1.8 GiB across all three, and budget-independent, so
  it transfers to the full runs directly.

## Sizing applied to `slurm/{hit,lead,spec}.slurm`

All three carried `--time=4-00:00:00` and **no `--mem`** since 2026-11-07, deliberately,
pending exactly these measurements.

The unmeasured quantity is **oracle contention across the 4 workers** the production
scripts use: these pilots ran one worker. So each walltime is given as a range, and the
**pessimistic** end is what was requested — a TIMEOUT loses every run's compute, whereas
an overestimate only costs backfill position.

| Script | Runs | Per run | 4 workers parallel | 4 workers no speedup | Requested |
|---|---|---|---|---|---|
| `hit.slurm` | 50 (5 targets × 10 seeds) | 1050 s | 3.8 h | 14.6 h | `--time=20:00:00` |
| `spec.slurm` | 15 (5 pairs × 3 seeds) | 4.3 h | 17.2 h | 64.5 h | `--time=3-12:00:00` |
| `lead.slurm` | 45 (5 × 3 mols × 3 seeds) | 483 s | 1.6 h | 6.0 h | `--time=8:00:00` |

`--mem=24G` on all three: 4 workers × 1.75 GiB × 1.3 = 9.1 GiB, with room for the CUDA
context. Set explicitly because `DefMemPerCPU` here is 4000 MB, so the implicit value is
coupled to `--cpus-per-task` and halves silently if the CPU count is trimmed.

**hit drops from 4 days to 20 hours. spec does not** — at 3.5 days the original
placeholder was accidentally about right, because spec really is that expensive.
**Recommendation: split spec into one job per antitarget pair** (3 seeds each, ~13 h
pessimistic). Five 13-hour jobs backfill far sooner than one 3.5-day reservation, and a
failure costs one pair instead of all five. Not done here — it changes the script's
interface, which is the user's call.

## The lead diversity-filter hazard, now measured

`09-generator-modes-and-tuning.md` §3d reasoned from the code that the lead
`IdenticalMurckoScaffold` filter at `bucket_size: 25` might zero the training reward
after ~25 of a 1000 budget, because Mol2Mol analogues share the seed's Murcko scaffold.
It was explicit that this was reasoned, not measured. Job `500292`'s history measures it.

**The premise is confirmed, emphatically.** Of 300 molecules, **257 (85.7 %) share a
single Murcko scaffold** — the seed's — and there are only 30 distinct scaffolds in all.
At `bucket_size: 25` that bucket fills within the first few dozen qualifying molecules.

**The hazard did not fire in this run, and the reason matters more than the fact.** The
filter only buckets molecules scoring at or above `minscore` (0.4). In this pilot **not
one of the 300 molecules reached 0.4** — max reward 0.2461, median 0.1804 — so nothing
was ever added to the bucket and nothing was zeroed.

So the correct statement is neither "it zeroes the reward" nor "it turned out to be
fine". It is:

> **The hazard is latent and bites exactly when the run starts succeeding.** While the
> agent scores below `minscore` the filter is inert. The moment optimization works well
> enough to clear 0.4, an 85.7 %-concentrated scaffold distribution fills a 25-bucket
> almost immediately, and the reward collapses to zero for the rest of the budget —
> punishing the agent precisely for beginning to succeed.

That is a stronger argument for the change already made (default `bucket_size: 1000`,
with `[25, 1000]` as a measured grid axis) than the original reasoning was, and it is now
evidence rather than inference. It also means **a short pilot cannot detect this**: the
only run that can is one long enough and good enough to clear `minscore`.

Related, from the same history: `raw_vina` maxed at **9.90** against parp1's floor of
**10.00**, so **zero of 300 molecules met the docking floor**. At ~5–9 gradient steps
(300 budget at batch 32–64) that is expected and says nothing about REINVENT4's ceiling.
It does say the lead task is not trivially satisfiable, which is worth knowing before
reading any Phase 1 number.

## A bug this found in `verify_phase0.py`

The lead pilot first reported a hit rate of **89.67 %**. That was wrong, and it was my
tool's fault, not the run's.

`benchmark/tasks.py:task_name2constraints("lead.sim_06")` returns **tier-only** keys —
QED, SA, similarity — and its own comment says so: *"Tier-only keys: QED/SA/sim. Call
`lead_constraints(target, sim)` for docking floor."* The verifier called the former, so
it scored the lead run with **no docking floor at all**. With the floor applied the same
history scores **0.00 %**.

Fixed: `verify_phase0.py` now routes `lead.sim_*` through `lead_constraints(target, sim)`
and the re-run on the stored history gives 0.00 % with all four constraints listed in the
output. The failure mode is worth naming because it is the second instance of the same
mistake in one session — the first being "spec docks 6 receptors", read off the oracle's
`/health` registry of *which receptors are antitargets* rather than off the run's actual
target pair, caught by the user. **Both were a partial API read as if it were the whole
one.** The verifier now prints the constraint dict it used on every run, so an
under-constrained score is visible in the log instead of plausible.
