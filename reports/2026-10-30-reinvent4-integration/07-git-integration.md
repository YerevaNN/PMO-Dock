# Git integration — 2026-11-08

Local `main` and `origin/main` had diverged by one commit each, on top of `a4180fa`.

| Side | Commit | Files |
|---|---|---|
| Remote only | `1a9dbbd` | `BEST_HPARAMS.md`, README task wording, method best-config cleanups |
| Local only | `3d44e03` (rewritten as `1c1ad8c`) | lazy OpenBabel import in `benchmark/docking_oracle/docking.py`, `.gitignore` entries for `reports/`, `.claude/`, and the REINVENT4 checkout paths |

Those two commits do not touch the same files, so the local commit was rebased onto
`origin/main` and pushed. `origin/main` is `1c1ad8c`. A regular push was enough; the
rewritten commit had never been on the remote.

Rejected alternative: merging `origin/main` into local `main`. That would have left the
remote hparams commit beside the OpenBabel commit instead of underneath it, and the
request was to put the committed local work on top of the remote.

The README stash (REINVENT4 mentioned as a fifth method) and the untracked `reinvent4/`
tree were kept off `main`. They are commit `6f46d83` on branch `reinvent4`, tracking
`origin/reinvent4`. The stash applied cleanly onto the updated README (remote Open Babel
3.1.1 note and `BEST_HPARAMS.md` pointer both kept). The stash was dropped after that
commit. A local safety ref `backup/main-before-integrate` still points at the pre-rebase
`3d44e03`.

## Experiments on `reinvent4`

The experiment definitions that were untracked are in `6f46d83`. They have not been
submitted, so there are no new job ids and no new numbers.

| Script | What it runs | Budget |
|---|---|---|
| `reinvent4/slurm/smoke.slurm` | hit, `parp1`, seed 0, own docking service on the node | 300 |
| `reinvent4/slurm/hit.slurm` | 5 proteins, seeds 0–9, reward `geam` | 3000 |
| `reinvent4/slurm/spec.slurm` | 5 antitarget pairs, seeds 0–2, reward `geam` | 3000 |
| `reinvent4/slurm/lead.slurm` | Mol2Mol, 5 proteins × start mols 0–2 × seeds 0–2, sim 0.6 | 1000 |

Hparam grids are `reinvent4/hit/hparams.yaml` (12), `reinvent4/spec/hparams.yaml` (12),
and `reinvent4/lead/hparams.yaml` (8). Passing `--hparam_config` to the matching script
is the sweep; the scripts' defaults are the headline grids, not a frozen best. Nothing
is frozen, and `BEST_HPARAMS.md` on `main` does not have a REINVENT4 row. That stays
true until a sweep produces one.

Phase 0 is still the gate. The 2026-11-04 smoke (`370454`) failed and the fixes are in
this commit; the re-run is not submitted. Do not launch hit/lead/spec until that re-run
shows `history.csv` with exactly 300 data rows.
