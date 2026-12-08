# Both suites are green on `arubani` and red here, at the same commit

**Machine:** `yerevann-cluster`. **Date:** 2026-12-08.
**Status:** diagnosed, **not fixed** — the fix is a judgement call, recorded below.

## What happened

Both suites were run here through SLURM, on `f2aaa8a`, the commit `arubani` reported
green:

| Suite | `arubani` | here |
|---|---|---|
| `benchmark/` | 107 passed (job `500479`) | **105 passed, 2 failed** (job `426159`) |
| `reinvent4/` | 215 passed (job `500481`) | **213 passed, 2 failed** (job `426158`) |

Same two tests fail in both, both in `benchmark/tests/test_paper_conformance.py`:

- `test_no_launcher_hardcodes_a_non_paper_seed_list`
- `test_no_slurm_script_comments_inside_a_line_continuation`

## Root cause: the tests scan the filesystem, not the repo

The failures name four files:

```
saturn/run_saturn_hit.slurm:30: #--hparam_config /home/molopt/Even-More-PMO/... \
genetic_chemllama/run_genetic_hit.slurm:  --seeds 1 2 3 4 5\
genetic_chemllama/run_genetic_lead.slurm: --seeds 1 2 3 4 5 \
genetic_chemllama/run_genetic_spec.slurm: --seeds 1 2 3 4 5 \
```

All four are **untracked and gitignored** (`.gitignore:60`, `*.slurm`):

```
$ git ls-files --error-unmatch saturn/run_saturn_hit.slurm
error: pathspec '...' did not match any file(s) known to git
$ git check-ignore -v saturn/run_saturn_hit.slurm
.gitignore:60:*.slurm   saturn/run_saturn_hit.slurm
```

`_shell_launchers()` globs the working tree, so it sees them. `arubani`'s checkout does
not contain them — they are leftovers that predate this repo on this machine, pointing at
`/home/molopt/Even-More-PMO/...`, a path that does not exist here either.

So the suite's verdict is **not a property of the commit**. It depends on what junk is
lying in the working tree, which is the one thing a test result must not depend on if two
machines are to agree about whether a tree is sound.

## The failures are real defects, in dead files

Worth saying plainly, because "it is only untracked" is not the same as "it is fine".
`saturn/run_saturn_hit.slurm` genuinely is broken in the way the test says: line 29 ends
in `\`, line 30 is a comment, so the command truncates — the exact bug the test was
written for after it was found in `hit_sweep.slurm`. It also carries
`#SBATCH --partition=all`, which this project's partition policy forbids outright.

It is dead, not merely untracked: its paths are another machine's. Nothing in this branch
can run it.

## What was not done, and why

Three options, none taken without the user:

1. **Delete the four files.** They are the user's untracked files. Deleting someone's
   working-tree files to turn a test green is not a decision to take silently.
2. **Fix them in place.** They are gitignored, so the fix would not reach `arubani` or
   any other machine, and the next checkout differs again. It cures the symptom on
   exactly one filesystem.
3. **Scope `_shell_launchers()` to `git ls-files`.** This is the real fix: it makes the
   test a statement about the repository, which is what it is meant to be, and makes the
   two machines agree. The cost is that a launcher someone forgot to `git add` would stop
   being caught — which is a smaller loss than it sounds, since such a file is invisible
   to every other machine anyway.

**Recommended: 3, with 1 as housekeeping afterwards.** Not applied: changing what a
conformance test covers, in the middle of a port, to make a red suite go green is exactly
the change that should be made deliberately and not by the person who wants the green.

## What this does NOT cast doubt on

Nothing in REINVENT4. `reinvent4/`'s own 213 tests pass, and the two failures are
confined to a filesystem scan over four files no method in this branch reads. The smoke
run (`03-`) exercised the real path end to end and passed every criterion.
