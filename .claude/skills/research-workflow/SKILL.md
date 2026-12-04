---
name: research-workflow
description: Route work in this benchmark repo to the right specialist — reporter, experiment-designer, test-author, refactorer — and run the standard pipeline from design through tests, SLURM run, write-up and commit. Use at the start of any multi-step task here: adding a method, running a sweep, fixing a bug, preparing a commit, or when unsure which skill or agent applies.
---

# Research workflow

This repo has four specialists. This file decides which one does what, and in what
order. You are the orchestrator: you hold the context, they do the work.

| Need | Skill | Agent |
|---|---|---|
| Write up what happened | `reporting` | `reporter` |
| Size and write a SLURM job | `experiment-design` | `experiment-designer` |
| Make results trustworthy | `test-design` | `test-author` |
| Clean a diff before committing | `commit-refactor` | `refactorer` |

## Inline or delegate?

**Do it yourself** (invoke the skill directly, no agent) when the work is a handful of
tool calls: one report section, one `#SBATCH` line to fix, one test, one function to
tidy. Spawning an agent for that costs more than it saves and loses your context.

**Delegate to an agent** when the work is substantial and self-contained: a full
write-up across several files, sizing a whole sweep from `sacct` history, a test suite
for a new method, a cleanup pass over a large diff. Delegate also when you want a read
that is not anchored on your own conclusions — then give the agent the code, not your
diagnosis.

**Rules for delegating here:**

- An agent sees only its prompt. Give it the files, the constraints and what done looks
  like. If you cannot write that brief, you do not understand the task well enough yet.
- Never two writers on the same files. Parallelise across disjoint file sets only.
- You see only the agent's summary. Verify anything load-bearing yourself before telling
  the user it is done — an agent's report is a claim, not proof.
- Agents do not submit SLURM jobs, commit, or push. Those need the user. The agents are
  built to hand the command back; you present it.

## The standard pipeline

```
   understand          -> you, or Explore for a broad sweep
   design the run      -> experiment-design skill / experiment-designer
   implement           -> you
   tests               -> test-design skill / test-author
   cheap checks        -> SLURM, CPU-only shape (seconds)
   smoke run           -> SLURM with a GPU, reduced budget
   write up            -> reporting skill / reporter
   clean the diff      -> commit-refactor skill / refactorer
   commit              -> you, with the user's go-ahead
   full run            -> SLURM, sized from the smoke run's measurements
   write up results    -> reporting skill / reporter
```

Do not skip the smoke run to save time. In this repo, environment breakage — a missing
OpenBabel, a torch/CUDA mismatch, an inert `--seed` flag — has cost more days than logic
bugs, and a green unit suite does not catch any of it.

Do not skip the write-up because the work "isn't finished". The notes are most valuable
while the dead ends are still fresh.

## Standing constraints

These hold for every task in this repo, whoever does it:

- **Everything runs through SLURM.** The partition policy is per-machine; read
  `CLAUDE.md` and `reports/MACHINES.md` for the machine you are on. On `arubani` it is
  `a100` and nothing else (`priority_a100` only when the user says so in advance; there
  is no CPU-only partition — drop `--gres` instead). It goes in the
  `#SBATCH --partition=` line, never an `sbatch --partition=` override, however long the
  queue.
- **All large files under the machine's scratch root** — checkouts, envs, checkpoints,
  results. Never in the repo, never in `$HOME`. On `arubani` that is
  `/nfs/dgx/raid/chem/$USER`.
- **Everything done gets reported** in the gitignored `reports/` tree.
- **Numbers carry provenance** — job id, config, budget — or they are not results.
- **Unverified is stated as unverified.** Never round "ran but not checked" up to
  "verified".

## Common entry points

| The user says | Do this |
|---|---|
| "add method X to the benchmark" | Full pipeline. Report directory first — upstream research goes in it as you read. |
| "run the sweep" | `experiment-design` for sizing and packing → submit on their go-ahead → `reporting` when it lands |
| "it failed / it's still queued" | Read the logs and `sacct` yourself. Over-request? → `experiment-design`. Logic? → fix, then a regression test. Either way it gets a failure write-up. |
| "commit this" | `commit-refactor` → tests → propose the message → commit on their go-ahead |
| "is this correct?" | `test-design`. The answer is a test that would fail if it were not. |
| "write it up" | `reporting` |

## Finishing

Before telling the user a task is done:

- [ ] Did everything that ran, run through SLURM?
- [ ] Is every number attached to its job id?
- [ ] Is the report updated, including the `00-overview.md` status line?
- [ ] Is anything unverified said to be unverified?
- [ ] Is there an open item written down for whatever is left?
