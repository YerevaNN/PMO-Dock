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

## Adding a second machine

1. Add a row above with its short name and the same fields.
2. Adapt `CLAUDE.md` (partition policy, paths) and
   `.claude/skills/experiment-design/` on that machine.
3. Put the **Machine:** line in every new report written there.
4. If a single investigation spans two machines, say so per result — the job id and node
   belong next to the number, not just at the top of the file.
