# Porting the REINVENT4 work to `arubani`

**Status:** `in-progress` — 2026-12-05. Steps 1–4 are done: the machine adaptation, the
environment, the config fixes, and **Phase 0, which passed**. All three tasks are sized
from measurements.

**Phase 1 for hit is finished and scored** — jobs `500294` + `500310`, 36 runs, 12
combinations × 3 seeds. **No configuration is distinguishable from any other** (ANOVA
F = 0.81, p = 0.63); see `06-phase1-hit-sweep-results.md`. All twelve result directories
now sit together under
`/nfs/dgx/raid/chem/gor/results/reinvent4/hit/2026-12-04-hparam/exp-0…exp-11`.

**The programme is now aimed at the leaderboard** (`07-validation-to-leaderboard.md`).
On 2026-12-05 the user decided that **spec inherits hit's configuration rather than
being swept** — its grid is the same three flat axes and costs 27–60 full-machine hours,
more than the whole test programme — and that **the lead sweep gains a
`PenalizeSameSmiles` arm**. REINVENT4 now has hit and spec rows in `BEST_HPARAMS.md`,
both marked for what they are; the lead row is `pending`. The lead sweep is gated on job
`500362`, which checks whether the lead metric is non-degenerate at its real budget —
the Phase 0 lead pilot scored 0 of 300.

**2026-12-07 — all five GPU jobs are queued behind another user's 5-day array**
(`500428`, `500437`, `500438`, `500439`, `500444`; SLURM estimates 2026-12-12). The user
reaffirmed waiting rather than using `priority_a100`. The wait was spent on the launcher
conformance audit (`09-launcher-conformance-audit.md`), which found and fixed three
defects, one of them a `genetic_chemllama` launcher giving **lead a 3× budget**. A GPU
backlog does **not** block CPU-only jobs: the test suite ran in 11 s as job `500455`.

**2026-12-08 (later)** — the REINVENT4 launchers were made machine-portable so the
queued experiments can be run elsewhere while `arubani` is blocked
(`11-porting-the-experiments.md`). Paths now come from one profile per machine
(`reinvent4/slurm/machines/<name>.env`), script bodies are machine-neutral, and
`reinvent4/slurm/preflight.sh` checks a new machine before anything is queued.

**2026-12-08** — the audit was extended to the other three methods
(`10-audit-saturn-genmol-genetic-gfn.md`). `saturn` and `genmol` are clean; `genetic_gfn`
had a lead submitter defaulting to **10x the protocol's oracle spend** (3000 calls × 10
seeds, where lead is 1000 × 3) and a lead array running **δ = 0.4** alongside 0.6. Both
fixed; no `genetic_gfn` lead result exists on this machine, so neither produced a number
here.

**Machine:** `arubani` (see `../MACHINES.md`, row added by this work). Every job id in
the pre-existing REINVENT4 reports — `370266`, `370267`, `370454`, `374914` — belongs to
`yerevann-cluster` and means nothing here.

## Goal

Continue the REINVENT4 integration on a second machine. The branch carries `CLAUDE.md`,
`.claude/` and `reports/`, all of which described `yerevann-cluster`: SLURM partitions
`research`/`research8`/`research_cpu`, large files under `/mnt/weka/$USER`, a login node
cgroup-capped at 4 GiB, H100/80 GB cards. None of that is true on `arubani`. Step 1 is
to find out what this machine actually is and make the repo's facts match it, as its own
commit, before any compute.

## What `arubani` turned out to be

The full field list is in `../MACHINES.md`. The five facts that changed decisions:

1. **There is no login node.** You log straight into `dgx`, which is also the only
   compute node, and the shell has **no cgroup memory cap** (`memory.max = max`, ~1.0 TB
   visible). The repo's "the login node will OOM-kill a conda solve" warning is simply
   false here. SLURM is still mandatory — `dgx` is shared with other users' jobs (there
   was a 3-day `gaussian_job` holding 100 CPUs during this survey) — but the *reason* is
   contention, and saying otherwise would have taught the next reader something wrong.
2. **One usable partition, `a100`.** The cluster advertises `all`, `a100`, `h100`,
   `priority_a100`, `priority_h100`, but the `h100` node has been
   `DOWN+DRAIN+NOT_RESPONDING` since 2026-08-14. That also disqualifies `all`, which
   spans both: a job placed there can land on a node that will never start it.
   `priority_a100` (`PriorityJobFactor=2000`) is this machine's `premium` — only on
   explicit instruction.
3. **There is no CPU-only partition.** `research_cpu` has no equivalent. The CPU-only
   shape here is `--partition=a100` with `--gres` omitted.
4. **`/mnt/weka/$USER` does not work.** WekaFS *is* mounted (410 T, 14 T free) and
   readable, but `/mnt/weka/gor` does not exist and this account cannot create it.
   `$HOME` (`/auto/home/gor`, NFS) is at **98 %** with 20 G free — far too tight for a
   1.5 GB checkout plus an 8 GB env, and forbidden by `CLAUDE.md` regardless. The real
   scratch is `/raid`, `dgx`'s node-local 14 T RAID (767 G free), exported to the rest of
   the cluster as `/nfs/dgx/raid`. The user already has `/raid/chem/gor` with 1.2 T of
   prior PMO-Dock output in it.
5. **A100 40 GB, not H100 80 GB, and `DefMemPerCPU` 4000 MB, not 8192.** Both halve
   something a ported script silently assumes: the VRAM packing ceiling, and the memory a
   script with no `--mem` receives.

### What was not invented

`arubani` *does* run SLURM (23.11.1, `ClusterName = arubani`), so the scheduler-shaped
parts of the repo port over unchanged. Only the partition names, the path roots and the
hardware numbers needed replacing.

### Where the local conventions came from

`/auto/home/gor/projects/Even-More-PMO` is this machine's predecessor checkout, and its
SLURM scripts are the de-facto local standard: `--partition=a100`,
`--output=/nfs/dgx/raid/chem/gor/results/slurm_logs/<job>/%j.out`, oracle env
`$HOME/miniforge3/envs/genmol`. The adaptation follows them rather than inventing a
parallel layout, so REINVENT4's output lands beside saturn's and genmol's.

## What changed (commit 1, machine adaptation)

| File | Change |
|---|---|
| `reports/MACHINES.md` | New `arubani` row, with the two silent-difference warnings and the Open Babel caveat |
| `CLAUDE.md` | Partition policy, path rules and the login-node claim rewritten for `arubani`; a banner saying which machine it describes |
| `.claude/skills/experiment-design/references/slurm-resources.md` | Hardware table (A100/40 GB, 256 CPU, 1.0 TB), partition table, `DefMemPerCPU`, `MaxArraySize`; the H100 worked examples kept but labelled as `yerevann-cluster` measurements |
| `.claude/skills/experiment-design/SKILL.md` | Partition-choice table, the `#SBATCH` template, `%u` note, `--mem` requirement |
| `.claude/skills/{research-workflow,test-design}/SKILL.md`, `.claude/agents/{experiment-designer,test-author}.md` | Same policy, restated per file |
| `.claude/skills/experiment-design/scripts/calibrate.sh` | Suggested partition line |
| `reports/README.md` | Partition section and scratch-path table made per-machine instead of hardcoding one cluster |
| `reinvent4/slurm/*.slurm`, `reinvent4/env/setup.sh`, `reinvent4/README.md` | See below |

### The hardcoded paths `MACHINES.md` flagged

- **`#SBATCH --output`/`--error`** — were `/mnt/weka/gsimonyan/results/slurm_logs/...`.
  Now `/nfs/dgx/raid/chem/%u/results/slurm_logs/<job>/%j.{out,err}`. `%u` is the portable
  form: `#SBATCH` lines do not expand `$USER` or any other environment variable. The
  directories must exist before submission or the job fails to start; they were created.
- **`ORACLE_PY` (`smoke.slurm:34`)** — was `/home/gsimonyan/envs/vina-oracle/bin/python`.
  Now `$HOME/miniforge3/envs/genmol/bin/python`, verified to import flask 3.1.2 and
  rdkit 2023.09.5 and to resolve Open Babel 3.1.0. `smoke.slurm`'s oracle log path was
  hardcoded to the same user's weka tree; it now derives from `SCRATCH_ROOT` and creates
  its own directory.
- **`PROJECT_ROOT` defaults** — were `/home/gsimonyan/PMO-Dock`. Now
  `$HOME/projects/PMO-Dock`, so no username is baked in. Still env-overridable.
- **`WEKA_ROOT` → `SCRATCH_ROOT`**, defaulting to `/nfs/dgx/raid/chem/$USER`. The new
  name honours `WEKA_ROOT` as a fallback
  (`${SCRATCH_ROOT:-${WEKA_ROOT:-/nfs/dgx/raid/chem/$USER}}`), so an exported
  `WEKA_ROOT` from the other cluster keeps working and nothing there breaks. Calling a
  `/raid` path `WEKA_ROOT` would have been the misleading option.
- **`source /mnt/weka/shared-cache/miniforge3/...`** — that path *does* resolve here, but
  it holds other people's envs. Now `${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}`.
- **Partitions** — `research` and `research_cpu` → `a100`; `setup.slurm` and
  `tests.slurm` keep no `--gres`, which is the CPU-only shape here. The stale "login node
  is capped at 4 GiB" comments in `setup.slurm` and `env/setup.sh` were replaced with the
  real reason to use the scheduler on this machine.

**Deliberately not touched:** `benchmark/slurm/run_tests.slurm` and
`genetic_chemllama/slurm/*.slurm` still carry `--partition=research` and
`/mnt/weka/gsimonyan/...` log paths and **will fail here**. They are recorded in the
`arubani` row of `MACHINES.md` and left for whoever first needs them, rather than
speculatively rewritten in a commit about REINVENT4.

## Open items

- [x] **Step 2: environment.** Job `500287`, COMPLETED in 8 m 45 s, `MaxRSS` 10.4 GiB.
      Env at `/nfs/dgx/raid/chem/gor/envs/reinvent4`: torch 2.5.1+cu124, reinvent 4.5.11,
      numpy 1.26.4, **rdkit 2026.09.3** (2026.09.1 on `yerevann-cluster` — the pin is
      `>=2021`, so the machines are not on an identical toolchain).
- [x] **Step 2: tests.** Job `500288`: **54/54 passed** on `arubani`. Job `500289`
      re-ran the 16 grid tests verbosely to confirm the 3 schema tests *executed* rather
      than skipped — that is what verifies `parameters.temperature` and
      `diversity_filter.bucket_size` survive `ReinventConfig(extra="forbid")`.
- [x] **Step 3: the four config fixes** — commit `e5731ee`, with
      `reinvent4/tests/test_hparam_grids.py` pinning them.
- [x] **Step 4: Phase 0 smoke PASSED** — job `500290`. See `01-phase0-smoke-passed.md`.
      spec and lead pilots `500291`/`500292` passed the same gate; see `02-sizing-pilots.md`.
- [x] `reinvent4/slurm/{hit,lead,spec}.slurm` are sized from `500290`–`500292`:
      20 h / 3.5 d / 8 h and `--mem=24G`. The walltimes assume **no** speedup from the 4
      workers, because oracle contention at 4 workers is unmeasured and a TIMEOUT loses
      everything. See `02-sizing-pilots.md`.
- [ ] **Decision for the user: split `spec.slurm` per antitarget pair?** Five ~13 h jobs
      backfill far sooner than one 3.5-day reservation and fail independently. Not done —
      it changes the script's interface.
- [x] **Decision for the user: submit Phase 1?** **hit: yes, job `500294` is running**
      (12 combinations × 3 seeds on parp1, 108k oracle calls, 16 h requested) via the new
      self-contained `reinvent4/slurm/hit_sweep.slurm`. See
      `03-phase1-hit-sweep-submitted.md`.
- [ ] **Still undecided: Phase 1 for spec and lead.** spec costs 14.7× hit per call. The
      lead grid is 48 combinations / 144k oracle calls at 3 seeds, larger than its own
      Phase 2 headline run; `lead/hparams.yaml` carries a screening recipe.
- [ ] **Oracle contention at `--max_workers 4` is unmeasured.** The pilots ran one
      worker. Measuring it (one run at 1 worker vs 4, comparing seconds per RL step)
      would likely cut the hit request from 20 h to nearer 6 h.
- [ ] **Open Babel is 3.1.0 here**, while `benchmark/docking_oracle/start_oracle.sh`
      asks for 3.1.1 and warns a pin mismatch changes docking scores. 3.1.0 is what every
      existing `arubani` result used, so it is the right choice *here*, but docking
      numbers from the two machines are not comparable molecule-for-molecule. **Read off
      the scripts and the installed binary, not measured.**
- [ ] `calibrate.sh` still takes worst-case `Elapsed` across all job states, so
      `TIMEOUT`/`CANCELLED` rows inflate its suggestion. Known and unfixed; see
      `../2026-11-07-claude-agent-system/00-overview.md`. Its suggested `#SBATCH` block
      now names a partition, which fixes the second of the two recorded bugs.
- [ ] There is **no REINVENT4 job history on any machine** to calibrate from. Phase 0 is
      what creates it.

## Index

| File | Contents |
|---|---|
| `00-overview.md` | This file: what `arubani` is and what had to change for it |
| `01-phase0-smoke-passed.md` | Phase 0, job `500290` — the gate, the five criteria, the first numbers REINVENT4 has ever produced |
| `02-sizing-pilots.md` | hit/spec/lead measured separately (`500290`–`500292`), the sizing applied to the three production scripts, the lead diversity-filter hazard measured at last, and a bug this found in my own verifier |
| `03-phase1-hit-sweep-submitted.md` | Phase 1 hit sweep, job `500294` — what was submitted, how it was sized, and the contention number it will produce. **No results in it.** |
| `04-resource-utilisation.md` | What the sweep jobs actually used (54.5% of reserved CPUs, GPUs at 0%), the two causes, the re-shaped array — and the probe that found **the docking oracle does not reproduce at a fixed seed** |
| `05-oracle-saturation.md` | The oracle's ceiling measured (~16 calls/s on ~128 cores) and found **almost independent of job shape**; supersedes `04` §3, and corrects an aggregate-throughput error |
| `06-phase1-hit-sweep-results.md` | **The sweep's results.** 36 runs, 12 combinations x 3 seeds: no configuration is distinguishable from any other (ANOVA F=0.81, p=0.63) |
| `07-validation-to-leaderboard.md` | The route to `BEST_HPARAMS.md`: what the remaining programme costs, why spec's config is inherited rather than swept, and why the lead filter arm is two grids instead of one crossed grid |
