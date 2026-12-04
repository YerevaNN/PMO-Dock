# Branch state re-check — 2026-12-04

Re-verified rather than assumed. The 2026-11-07 picture (`reinvent4/` untracked on
`main`, dirty working tree) is **no longer true** — it was resolved on 2026-11-08 and
has stayed resolved.

## What is where, now

```
main                 cfb537f   == origin/main          working tree clean
reinvent4            f2ebe22   == origin/reinvent4     7 commits ahead of main
scale                c5dd24a   == origin/scale
backup/main-before-integrate  3d44e03  (local safety ref, pre-rebase)
```

`git status` is clean. Nothing is untracked anywhere in the repo — the only files
physically under `reinvent4/` in this checkout are stale `__pycache__/*.pyc` from the
2026-10-28 / 2026-11-17 runs, which `.gitignore` already covers.

The whole REINVENT4 method directory — 25 files, 2564 insertions — lives **only** on
branch `reinvent4`:

| On `reinvent4`, not on `main` | |
|---|---|
| `reinvent4/` | README, `__init__.py`, 4 configs, `env/setup.sh`, 3 hparam grids, plugin component, 2 runners + `runner_common.py` + `reinvent_launch.py`, 6 SLURM scripts, 3 test files |
| `README.md` | the rows naming REINVENT4 as a fifth method |

`git cherry main reinvent4` shows only **three** commits genuinely unique to the branch —
`27cd373` (the integration itself), `439cd91` and `21b9c06` (README task-table work). The
other four are patch-equivalent to commits already on `main`; the branch was rebased onto
`main` and the duplicates are cosmetic, not divergence.

## Risk assessment

The 2026-11-07 risk — *a whole method directory living untracked on `main`* — is gone.
The code is committed and pushed to `origin/reinvent4`, so it is backed up and
reviewable. What remains is milder and worth naming anyway:

1. **`main` does not build the benchmark it documents.** `main`'s `README.md` describes
   four methods; the paper's claim is five. Anyone who clones `main` cannot run
   REINVENT4 at all. That is a correctness gap in the default branch, not a data-loss
   risk.
2. **The branch is drifting.** `main` has moved four commits since the integration
   (docking semaphore, vLLM generation backend, task-table edits) and `reinvent4` carries
   rebased copies of them. Every further week of `main`-only work makes the eventual
   merge wider, and the two branches already disagree about `README.md`.
3. **Nothing on the branch has ever executed.** See `09-generator-modes-and-tuning.md` —
   the Phase 0 gate was never passed, so merging would put unexercised code on `main`.

Risks 1 and 2 argue for merging soon; risk 3 argues for passing Phase 0 first. They are
not in conflict: Phase 0 is one short job.

## Recommendation (not acted on — needs the user's go-ahead)

Keep `reinvent4` as the feature branch, run Phase 0 **on the branch**, then
fast-forward-merge into `main` once `history.csv` shows exactly 300 rows. Rationale:

- A feature branch is right while the method is unproven; merging unexecuted code into
  `main` is what the Phase 0 gate exists to prevent.
- But the branch should not outlive the gate. Once Phase 0 passes, REINVENT4 is a method
  like the other four and belongs on `main` beside them — the benchmark's whole premise
  is that the five are directly comparable, and that is hard to defend when one lives on
  a side branch.
- Merging is low-risk: `reinvent4` is a strict superset of `main`'s tree (`git diff
  main reinvent4` touches only `README.md` plus new files under `reinvent4/`). No
  existing method's code is modified.

**Not done in this session.** No commit, no push, no branch created or switched.

### Secondary cleanup, same caveat

- `backup/main-before-integrate` (`3d44e03`) has served its purpose — the rebase landed
  on 2026-11-08 and `origin/main` has moved four commits past it. It can be deleted
  whenever the user says so.
- The stale `reinvent4/__pycache__` in this checkout is harmless but misleading: it makes
  `ls reinvent4/` on `main` look like a half-present method directory. `find reinvent4
  -name '__pycache__' -exec rm -rf {} +` clears it.
