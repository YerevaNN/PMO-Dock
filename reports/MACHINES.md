# Machines

Which cluster a piece of work was done on. Every report's `00-overview.md` carries a
**Machine:** line naming one of the short names below, so a result can always be traced
to the hardware and the filesystem that produced it.

Add a row here before using a new short name. Keep the short name stable — it is what
reports cite.

## `yerevann-cluster`

The cluster all work through 2026-12-04 was done on. Everything in this notebook dated
up to and including 2026-12-04 belongs to this machine unless its report says otherwise.

| | |
|---|---|
| Short name | `yerevann-cluster` |
| Login node | `cluster`, Ubuntu 24.04.4 LTS |
| Scheduler | SLURM, controller `bcm11-headnode` (`ClusterName = slurm`) |
| GPU nodes | `gpu01`–`gpu06`, 8× H100 + 96 CPU each |
| Other nodes | `ap-rtx`, 1× RTX A6000 |
| Allowed partitions | `research` (7 nodes), `research8` (9), `research_cpu` (9) |
| Forbidden partitions | `defq`, `all*`, `students`, `rtx` — present in `sinfo`, never to be used |
| `$HOME` | `master:/home/$USER` over NFS v4 — **shared across all nodes** |
| Scratch / large files | `/mnt/weka` — WekaFS `YSU-CLUSTER-FS1`, 410 T, **shared across all nodes** |
| Repo checkout | `/home/gsimonyan/PMO-Dock` |
| Conda envs | `/mnt/weka/gsimonyan/envs/{reinvent4,saturn,genmol,vina-oracle,chemllama-test}` |
| Upstream checkouts, priors | `/mnt/weka/gsimonyan/large-assets/` |
| Results | `/mnt/weka/gsimonyan/results/` |
| SLURM logs | `/mnt/weka/gsimonyan/results/slurm_logs/<job-name>/<jobid>.{out,err}` |
| Shared conda | `/mnt/weka/shared-cache/miniforge3` |

**Both `$HOME` and `/mnt/weka` are network-mounted**, so moving between nodes of this
cluster needs no file transfer. Capacity as of 2026-12-04: `$HOME` 877 G at **99 %** full
(12 G free), `/mnt/weka` 410 T at **97 %** (14 T free).

Machine-specific values hardcoded in the repo, which a second machine must adapt:

- `reinvent4/slurm/*.slurm` — `#SBATCH --output=/mnt/weka/gsimonyan/...` (SBATCH
  directives cannot expand `$USER`; SLURM's `%u` pattern is the portable form)
- `reinvent4/slurm/*.slurm` — `PROJECT_ROOT="${PROJECT_ROOT:-/home/gsimonyan/PMO-Dock}"`
  (env-overridable, so harmless)
- `reinvent4/slurm/smoke.slurm:34` — `ORACLE_PY` defaults to
  `/home/gsimonyan/envs/vina-oracle/bin/python`, a `$HOME` path, although a weka copy
  exists at `/mnt/weka/gsimonyan/envs/vina-oracle`
- `saturn/{hit/configs/hit_best.json, lead/config/lead_best.json, spec/spec_best.json}` —
  logging paths still pointing at `/auto/home/gor/projects/Even-More-PMO/...`, stale from
  an earlier machine. Log destinations only; they do not affect results.
- `CLAUDE.md` and `.claude/skills/experiment-design/references/slurm-resources.md` encode
  this cluster's partition policy.

## `arubani`

The second machine. Work dated 2026-12-04 and later says which machine it ran on; where
a report names none and is dated on or before 2026-12-04, it is `yerevann-cluster`.
Measured 2026-12-04 with `sinfo`, `scontrol show {partition,node,config}`, `df`, `mount`.

| | |
|---|---|
| Short name | `arubani` |
| Login node | **none** — you log straight into `dgx`, which is also the only compute node. Ubuntu, kernel 5.15.0-1042-nvidia |
| Scheduler | SLURM 23.11.1, `ClusterName = arubani`, `sched/backfill`, `select/cons_tres` (`CR_CPU_MEMORY`), `DefMemPerCPU = 4000` MB, `MaxArraySize = 1001` |
| GPU nodes | `dgx` — 8× A100-SXM4-**40 GB**, 256 logical CPUs (2 sockets × 64 cores × 2 threads), 1,031,846 MB (~1.0 TB) RAM |
| Other nodes | `h100` — 8× H100, 224 CPUs, 2.0 TB. **`DOWN+DRAIN+NOT_RESPONDING` since 2026-08-14** (`Reason=before moving to cluster`). Treat as absent. |
| Allowed partitions | `a100` (default, `dgx` only). It is the **only** usable partition while `h100` is down. |
| Priority partitions | `priority_a100`, `priority_h100` — `PriorityJobFactor=2000`. This machine's analogue of `premium`: **only when the user says so in advance.** |
| Forbidden partitions | `all` (spans the dead `h100`, so a job can land nowhere), `h100`, `priority_h100` |
| CPU-only partition | **none.** A CPU-only job is `--partition=a100` with no `--gres`. |
| **Per-user QOS cap** | QOS `normal`: **`cpu=128, mem=500G` per user**, across all of that user's running jobs (`sacctmgr show qos`). Measured 2026-12-04 when the 9th task of a 9-task array held at `QOSMaxCpuPerUserLimit` with 8 running. So **8 concurrent jobs of 16 CPUs is the ceiling**, whatever the node has idle, and a wider array simply queues. A QOS `deadline` exists at `Priority=5000` with no TRES cap; nothing is known about who may use it, so do not. |
| Partition time limits | `MaxTime=UNLIMITED` on every partition; `DefaultTime=1-00:00:00` on `a100`/`h100`, none on `all`/`priority_*`. Still set `--time` — a tight one backfills sooner. |
| `$HOME` | `/auto/home/$USER`, NFS v4 from `ap.yc2.io`. 916 G, **20 G free (98 %)** — too full for envs or checkouts. |
| Login-node memory cap | **none.** `memory.max = max`; the shell sees the node's full ~1.0 TB. The reason to use SLURM here is contention, not OOM — `dgx` is shared with other users' jobs. |
| Scratch / large files | `/raid` — node-local ext4 RAID on `dgx`, 14 T, **767 G free (95 %)**. Exported to the rest of the cluster as `/nfs/dgx/raid`. **Not** a shared filesystem: it is one node's disk, reachable from elsewhere over NFS. |
| User scratch root | `/nfs/dgx/raid/chem/$USER` (= `/raid/chem/$USER` on `dgx` itself). Scripts use the `/nfs/dgx/...` form so they work from either node. |
| `/mnt/weka` | Mounted (WekaFS `YSU-CLUSTER-FS1`, 410 T, 14 T free) and **readable**, but `/mnt/weka/gor` does not exist and this account cannot create it. Not usable for results here. `/mnt/weka/shared-cache/miniforge3` is readable. |
| Repo checkout | `/auto/home/gor/projects/PMO-Dock` |
| Conda root | `/auto/home/$USER/miniforge3` (the user's own; `/mnt/weka/shared-cache/miniforge3` also resolves but holds other people's envs) |
| Oracle env | `/auto/home/gor/miniforge3/envs/genmol` — flask 3.1.2, rdkit 2023.09.5, **Open Babel 3.1.0**, qvina02 from `benchmark/docking_oracle/docking_grids/`. Every docking number produced on this machine came from it. |
| Conda envs (planned) | `/nfs/dgx/raid/chem/gor/envs/reinvent4` |
| Upstream checkouts, priors | `/nfs/dgx/raid/chem/gor/large-assets/` |
| Results | `/nfs/dgx/raid/chem/gor/results/` |
| SLURM logs | `/nfs/dgx/raid/chem/gor/results/slurm_logs/<job-name>/<jobid>.{out,err}` |

**Two things differ from `yerevann-cluster` in ways that silently change numbers:**

- **A100 40 GB, not H100 80 GB.** The packing ceiling in
  `.claude/skills/experiment-design/references/slurm-resources.md` halves. Per-GPU fair
  share is 32 CPUs and ~126 GB RAM (256 CPUs / 1.0 TB ÷ 8), not 28 CPUs / ~256 GB.
- **`DefMemPerCPU` is 4000 MB, not 8192.** A script with no `--mem` gets half the memory
  it would have had there for the same `--cpus-per-task`. Set `--mem` explicitly.
- **A per-user cap of 128 CPUs exists and is not announced anywhere.** It does not appear
  in `sinfo`, and a job that hits it sits in `PENDING` with reason
  `QOSMaxCpuPerUserLimit` while the node shows CPUs idle — which reads exactly like the
  scheduler being unfair rather than like a limit being enforced. It bounds how wide any
  array can run: 128 / `--cpus-per-task`.

Open Babel here is **3.1.0**, while `benchmark/docking_oracle/start_oracle.sh` asks for
3.1.1 and warns that a pin mismatch changes docking scores. 3.1.0 is what every existing
result on this machine used, so it is the consistent choice *here*; docking scores from
`arubani` are **not** comparable molecule-for-molecule with scores from
`yerevann-cluster`. Not measured — read off the two scripts and the installed binary.

Machine-specific values hardcoded in the repo, from the `arubani` side:

- `reinvent4/slurm/*.slurm` — adapted 2026-12-04: `--partition=a100`,
  `--output=/nfs/dgx/raid/chem/%u/results/slurm_logs/...` (`%u`, so no username is baked
  in), `PROJECT_ROOT` defaults to `$HOME/projects/PMO-Dock`, `WEKA_ROOT` renamed to
  `SCRATCH_ROOT` (it honours `WEKA_ROOT` as a fallback, so the other cluster's scripts
  and exports keep working), `CONDA_SH` defaults to `$HOME/miniforge3`.
- `reinvent4/slurm/smoke.slurm` — `ORACLE_PY` now defaults to
  `$HOME/miniforge3/envs/genmol/bin/python`.
- `saturn/{hit/configs/hit_best.json, lead/config/lead_best.json, spec/spec_best.json}` —
  logging paths point at `/auto/home/gor/projects/Even-More-PMO/...`. That is this
  machine's predecessor repo, so the paths resolve here; they are still stale. Log
  destinations only.
- `benchmark/slurm/run_tests.slurm`, `genetic_chemllama/slurm/*.slurm` — still carry
  `--partition=research`/`research_cpu` and `/mnt/weka/gsimonyan/...` log paths. **Not
  adapted**; they will fail here. Fix when first needed, not speculatively.

## Adding a machine

1. Add a row above with its short name and the same fields.
2. Adapt `CLAUDE.md` (partition policy, paths) and
   `.claude/skills/experiment-design/` on that machine.
3. Put the **Machine:** line in every new report written there.
4. If a single investigation spans two machines, say so per result — the job id and node
   belong next to the number, not just at the top of the file.

## Adding a machine

Since 2026-12-08 the REINVENT4 launchers read their paths from
`reinvent4/slurm/machines/<name>.env`, selected by SLURM's `ClusterName`. Adding a
machine means writing that file and adapting each script's `#SBATCH` block — nothing in
a script body. `reinvent4/slurm/preflight.sh` checks both against the machine before
anything is queued. The procedure is
`reports/2026-12-04-arubani-port/11-porting-the-experiments.md`.

**Add a row above before using a new short name**, and record the machine's Open Babel
version in it: docking scores are not comparable molecule-for-molecule across versions,
so a leaderboard row must come from a single machine.
