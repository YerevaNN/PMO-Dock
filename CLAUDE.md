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

- **Everything runs through SLURM.** The login node is cgroup-capped at 4 GiB and will
  OOM-kill a conda solve.
- **Partitions:** `research` (1–7 GPUs), `research8` (full 8-GPU node), `research_cpu`
  (CPU-only). `premium` only when the user says so in advance. **No other partition** —
  not `all`, `defq`, `students` or `rtx` — even when one is idle and `research` has a
  day-long queue. It goes in the `#SBATCH --partition=` line, never an
  `sbatch --partition=` override.
- **All large files under `/mnt/weka/$USER`** — checkouts, conda envs, checkpoints,
  results. Never in the repo, never in `$HOME`.
- **Everything done gets written up** in `reports/` (gitignored; see
  `reports/README.md`). Numbers carry their job id, config and budget, or they are not
  results.
- **Unverified is stated as unverified.** "Not run yet", "ran but not checked" and
  "verified on job N" are three different claims.

## Layout

| Path | What |
|---|---|
| `benchmark/` | Shared evaluators, property computers, docking oracle, actives |
| `<method>/` | One directory per method: runners, configs, `slurm/`, `tests/` |
| `reports/` | Lab notebook, gitignored |
| `/mnt/weka/$USER/results/` | All experiment output |
| `/mnt/weka/$USER/results/slurm_logs/<job-name>/<jobid>.{out,err}` | Job logs |
