# Porting the REINVENT4 work to `arubani`

**Status:** `in-progress` — 2026-12-04. Step 1 (machine adaptation) is done and
committed. Nothing has been submitted on this machine yet.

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

- [ ] **Step 2: environment.** `sbatch reinvent4/slurm/setup.slurm` has not been
      submitted. No REINVENT4 env exists on `arubani`.
- [ ] **Step 2: tests.** `reinvent4/slurm/tests.slurm` not submitted. 21/21 passed on
      `yerevann-cluster` (job `370267`); that says nothing about this machine.
- [ ] **Step 3: the four config fixes** (σ ranges, the lead `IdenticalMurckoScaffold`
      filter, `temperature`, `randomize_smiles`) — not started.
- [ ] **Step 4: Phase 0 smoke.** REINVENT4 has still never run, on any machine. No
      walltime and no peak-memory number exists anywhere.
- [ ] `reinvent4/slurm/{hit,lead,spec}.slurm` remain at `--time=4-00:00:00` with **no
      `--mem`**, which on this machine's `DefMemPerCPU=4000` means 40 G for their
      `--cpus-per-task=10`. Both are Phase 1's to size, from Phase 0's measurements.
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
| `00-overview.md` | This file |
