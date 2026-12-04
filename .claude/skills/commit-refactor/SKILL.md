---
name: commit-refactor
description: Clean up newly written code immediately before committing — remove duplication and dead scaffolding, reuse what the repo already has, tighten names and docstrings, and verify behaviour is unchanged. Use when about to commit or push, when asked to clean up / tidy / polish / optimize code, or after a feature is working but before it is reviewed.
---

# Pre-commit refactor

Run on the **diff**, not the repo. The unit of work is "what is about to be committed".

The constraint that outranks every cleanup below: **in a benchmark, a refactor that
changes numerical behaviour silently invalidates every result produced before it.**
Behaviour preservation is not a nice-to-have here; it is the whole job.

## 1. Scope the diff

```bash
git status --short
git diff                      # unstaged
git diff --cached             # staged
git diff --stat main...HEAD   # on a branch
```

Only files in that list are in scope. Reformatting untouched code buries the real change
in noise and makes the diff unreviewable — never do it, however tempting.

## 2. Establish the behaviour baseline — before touching anything

You cannot claim a refactor is safe without a before/after comparison:

```bash
PYTHONPATH=$PROJECT_ROOT pytest <method>/tests -q   # must be green BEFORE
```

If the new code has no tests, stop and write them first (see the `test-design` skill).
Refactoring untested code is editing in the dark. If a full check needs a GPU, note that
the verification is partial and say so in the commit message.

## 3. The passes, in order

### Reuse before writing
The most valuable pass and the easiest to skip. Before accepting any new helper, search
for it:

```bash
grep -rn "def <similar_name>" --include=*.py .
```

This repo has shared machinery that new code keeps reimplementing: `benchmark/` property
computers, `benchmark/experiment_utils.py` (`get_log_dir`, `get_job_dir`),
`benchmark/actives_loader.py`, and each method's `runner_common.py`. A metric
reimplemented per method is not a cleanup problem, it is a **comparability bug** — the
methods are no longer measured by the same ruler.

Match existing naming when adding a parallel implementation: `sim_thr` because
`genmol_lead_runner.py` already calls it that, not a third spelling of the same idea.

### Duplication
Three or more near-identical blocks → one function. Two → usually leave them; premature
abstraction over two call sites costs more than it saves, and a config-driven helper
with five booleans is worse than the duplication it replaced.

### Dead scaffolding
Debug prints, commented-out experiments, unused imports and variables, `TODO`s that were
done, parameters nothing passes, files nothing imports. Commented-out code is the worst
offender — git remembers it; delete it.

### Correctness-adjacent cleanups
These overlap with real bugs and are worth the attention:

- Swallowed errors — `except: pass`, a helper returning `None` on failure where the
  caller cannot tell. In a sweep this turns into a green job with no results.
- Ignored return values — the exit-code bug this repo hit: `run_all()` returned a
  failure count that both runners discarded, so a sweep where every job died exited 0.
- Mutable default arguments; shared mutable state across workers.
- Resources not closed; subprocesses not reaped.
- Hardcoded values that belong in config — a threshold, a path, a budget. If a run might
  reasonably want a different value, it is an argument with a documented default.

### Naming and docstrings
Names say what the thing *is*, not how it is implemented. Every non-obvious function
gets a docstring saying what it does and **why it exists** if that is not obvious —
especially a workaround, which must name what it works around:

```python
def run_one(cfg_path: str, seed: int) -> int:
    """Run a single REINVENT4 job at a given seed.

    Launched through ``reinvent4.reinvent_launch`` rather than ``reinvent.Reinvent``:
    REINVENT4 v4.5.11's own ``--seed`` is inert, and the config key that would feed it
    is rejected by ``ReinventConfig(extra="forbid")``.
    """
```

Comments explain *why*. A comment restating the code is noise; a comment explaining a
non-obvious constant, a deliberate omission or a surprising ordering is the most
valuable line in the file.

### Structure
Type hints on public signatures. Early returns over deep nesting. Constants named and
lifted to module scope with a comment on where the value came from. Functions doing one
thing — but splitting a 60-line function that reads top-to-bottom into six 10-line
functions that do not is a loss, not a win.

## 4. Verify behaviour is unchanged

```bash
PYTHONPATH=$PROJECT_ROOT pytest <method>/tests -q   # green AFTER, same count
git diff                                            # read every hunk yourself
```

Each hunk must answer: *does this change what the program computes?* If yes, it is not a
refactor — it is a change, and it needs its own justification, its own test, and its own
line in the commit message. Separate the two into separate commits where you can.

**Anything touching numerics, seeding, RNG order, the oracle budget, iteration order over
a set or dict, or float accumulation order is a behaviour change until proven otherwise.**
Re-run the relevant smoke test, not just the unit tests.

## 5. Commit

Message: what changed and *why*, present tense, wrapped at 72 columns. Call out
explicitly anything that was not verified.

```
Add REINVENT4 lead runner with configurable similarity threshold

The threshold was a hardcoded tier table; it is now --sim_thresholds, defaulting
to 0.6, with the Mol2Mol prior derived from it (cutoff 0.5) and --m2m_prior as an
escape hatch.

Tests: 38 passed (job 374913, research_cpu). The GPU smoke run is queued, so the
end-to-end path is unverified.
```

End with the attribution line the session requires.

## Deliberately out of scope

- Reformatting files the diff does not touch.
- Renaming public APIs other code depends on, as part of a cleanup commit.
- Performance work without a measurement showing the hot spot.
- Adding abstraction for a second caller that does not exist yet.
- "While I was in there" fixes — valuable, but they belong in their own commit.

## Checklist

- [ ] Scope is the diff only
- [ ] Tests green before *and* after, same count
- [ ] Every hunk read; none changes what is computed
- [ ] Nothing reimplements existing shared benchmark code
- [ ] No swallowed errors, no discarded return values
- [ ] Hardcoded run parameters lifted to arguments with documented defaults
- [ ] Commit message states what was *not* verified
