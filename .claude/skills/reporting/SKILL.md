---
name: reporting
description: Record work in the gitignored reports/ lab notebook — investigations, design decisions, environment builds, experiment runs, analyses, failures. Use whenever something was implemented, tested, run, benchmarked, debugged or decided and the reasoning is not already captured; when starting a new line of work that needs a report directory; when a SLURM job finishes and its numbers need recording; or when asked to "write this up", "report", "document what we did", or "update the notes".
---

# Reporting

Code records *what*. This records *why*, *what else was tried*, and *what came out*.
If a decision cost more than ten minutes, or a number will be cited later, it goes here.

The authoritative layout spec is `reports/README.md` — read it before writing. This skill
is the procedure; that file is the contract.

## Decide: new directory or existing?

```
Is there an open reports/<date>-<slug>/ whose Goal covers this work?
  yes -> add a numbered detail file there; update 00-overview.md
  no  -> create reports/<YYYY-MM-DD>-<topic-slug>/ with 00-overview.md
```

Date the directory by when the *work* started, not today. A long effort keeps its
original directory and grows files — never spawn a second dated directory for day two of
the same investigation.

## Creating a directory

`00-overview.md` is mandatory and is the only file a reader must open:

```markdown
# <Title>

**Status:** in-progress | blocked | done | abandoned — <YYYY-MM-DD>

## Goal
<Two or three sentences: the question this work answers.>

## Outcome
<What is now true. Leave "Not yet — in progress." while running.>

## Where things live
| What | Where |
|---|---|
| Code | `path/in/repo/` |
| Configs | `path/to/configs/` |
| Results | `/mnt/weka/$USER/results/...` |
| SLURM logs | `/mnt/weka/$USER/results/slurm_logs/<job-name>/` |
| Job ids | 374913 (tests, COMPLETED), 374914 (smoke, PENDING) |

## Index
| File | Covers |
|---|---|
| `01-....md` | ... |

## Open items
- [ ] <what is not done, phrased so someone else could pick it up>
```

Then add one row to the Index table in `reports/README.md`.

## Detail files

`NN-<name>.md`, numbered in the order someone should read them. One file, one subject.
Recurring kinds and what each must carry:

| Kind | Must contain |
|---|---|
| Upstream research | Versions/tags/commits pinned, DOIs for papers, what the code actually does vs. what the paper claims |
| Design decision | Options considered, the one chosen, **why the others were rejected** |
| Environment build | Exact env path, how it was created, every dependency that had to be pinned and why |
| Experiment run | Job id, config path, budget, seeds, wall-clock, peak RSS, result paths, pass/fail against a stated criterion |
| Analysis | Input result paths, the statistic computed, the uncertainty, the claim it supports |
| Failure | Symptom, root cause with `file.py:line`, fix, and **why existing tests missed it** |

## Non-negotiables

- **Numbers carry provenance.** A result without its job id, config and budget is not a
  result. Write "3.42 kcal/mol (job 374914, `configs/hit.json`, budget 3000, seed 0)".
- **Record what failed.** The rejected approach plus the reason is the expensive part.
  A report that only describes the path that worked has thrown away most of its value.
- **State uncertainty.** "Not run yet", "ran but not verified", and "verified on job
  374914" are three different claims and must read as three different claims. Never
  smooth an unverified thing into a verified one.
- **Dates absolute.** `2026-11-07`, never "yesterday".
- **Link, don't copy.** `reinvent4/runner_common.py:42`, not a pasted function.
- **Nothing large in `reports/`.** Checkouts, checkpoints, envs and raw results live
  under `/mnt/weka/$USER`; reference the path.

## Updating an existing report

When a run lands or a decision changes:

1. Append to the relevant detail file (or add a new numbered one) — do not rewrite
   history. If something earlier turned out wrong, add a dated correction next to it
   rather than silently editing it; the wrong belief and when it was held are data.
2. Update `00-overview.md`: Status line, Outcome, new job ids, Index row, Open items.
3. If the directory's status reached `done` or `abandoned`, update the row in
   `reports/README.md`.

## Self-check before finishing

- [ ] Could a colleague re-run this from the report alone?
- [ ] Does every number name the job that produced it?
- [ ] Is at least one rejected alternative written down?
- [ ] Is anything unverified marked as unverified?
- [ ] Is `00-overview.md`'s Status line current?
