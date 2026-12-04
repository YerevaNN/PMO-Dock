# PMO-Dock

A molecular-optimization benchmark (hit / lead / spec tasks against docking oracles)
with several generative methods adapted to it: `saturn/`, `genmol/`, `genetic_gfn/`,
`genetic_chemllama/`, `reinvent4/`. Shared evaluation lives in `benchmark/`.

## Working here

Start multi-step work by loading the **`research-workflow`** skill — it routes to the
right specialist and names the pipeline. See `.claude/README.md` for the full system.

| Need | Skill |
|---|---|
| Write up what happened | `reporting` |
| Size or write a SLURM job | `experiment-design` |
| Make results trustworthy | `test-design` |
| Clean a diff before committing | `commit-refactor` |

## Standing constraints

> **This file describes `arubani`** — the machine this checkout sits on. The repo is
> shared with `yerevann-cluster`, where the partitions and paths below are *wrong*.
> `reports/MACHINES.md` is the per-machine source of truth; re-read it before trusting
> anything here on a machine you have not checked.

- **Everything runs through SLURM.** There is no separate login node on `arubani` — you
  are logged into `dgx`, the compute node itself, and the shell has **no cgroup memory
  cap**. SLURM is still mandatory, because `dgx` is shared with other users' jobs, not
  because a solve would OOM.
- **Partition: `a100`.** It is the only usable one — the `h100` node has been
  `DOWN+DRAIN` since 2026-08-14, which also rules out `all` (a job there can land
  nowhere) and `h100`. `priority_a100` is this machine's `premium`: **only when the user
  says so in advance.** The partition goes in the `#SBATCH --partition=` line, never an
  `sbatch --partition=` override. A long queue is to be reported and waited out.
- **There is no CPU-only partition.** A CPU-only job is `--partition=a100` with no
  `--gres`.
- **Set `--mem` explicitly.** `DefMemPerCPU` is 4000 MB here, so a script without `--mem`
  silently couples its memory to its CPU count — and gets half what the same script got
  on `yerevann-cluster`.
- **All large files under `/nfs/dgx/raid/chem/$USER`** — checkouts, conda envs,
  checkpoints, results. Never in the repo. Never in `$HOME`: it is 98 % full (20 G free).
  `/mnt/weka` is mounted but `/mnt/weka/$USER` is **not creatable by this account**.
  `/nfs/dgx/raid` is `dgx`'s node-local RAID exported over NFS, not a cluster filesystem;
  scripts use the `/nfs/dgx/...` form so they resolve from either node.
- **Everything done gets written up** in `reports/` (see `reports/README.md`), with a
  **Machine:** line naming `arubani`. Numbers carry their job id, config and budget, or
  they are not results.
- **Unverified is stated as unverified.** "Not run yet", "ran but not checked" and
  "verified on job N" are three different claims.

## Layout

| Path | What |
|---|---|
| `benchmark/` | Shared evaluators, property computers, docking oracle, actives |
| `<method>/` | One directory per method: runners, configs, `slurm/`, `tests/` |
| `reports/` | Lab notebook (tracked on `reinvent4`) |
| `reports/MACHINES.md` | What each machine is; cited by every report's **Machine:** line |
| `/nfs/dgx/raid/chem/$USER/results/` | All experiment output |
| `/nfs/dgx/raid/chem/$USER/results/slurm_logs/<job-name>/<jobid>.{out,err}` | Job logs |
| `/auto/home/$USER/miniforge3/envs/genmol` | The docking oracle's env on this machine |
