# Reports

Working notes for PMO-Dock: what was investigated, what was decided and why, what was
run, and what came out. Gitignored on purpose — the repo stays code-only, and these are
the lab notebook beside it.

If a decision cost more than ten minutes to reach, it belongs here. Code shows *what* a
thing does; these files are the only record of *why* it is that way and what was ruled
out along the way.

## Layout

```
reports/
  README.md                       <- this guide
  MACHINES.md                     <- the machines work is done on; cited by every overview
  <YYYY-MM-DD>-<topic-slug>/      <- one directory per investigation or experiment
    00-overview.md                <- always present: what, why, status, where things live
    NN-<name>.md                  <- detail files, numbered in reading order
```

Directory names are `YYYY-MM-DD-topic-slug`, dated by when the work *started*. The slug
is two to four words, kebab-case: `2026-10-30-reinvent4-integration`, not
`2026-10-30-work`. A long-running effort keeps its original directory and grows new
numbered files rather than spawning a new dated directory each day.

## What goes in each directory

**`00-overview.md` is mandatory** and is the only file someone has to read. It carries:

- **Status** — one of `in-progress`, `blocked`, `done`, `abandoned`, with a date.
- **Machine** — the short name of the machine the work was done on, from `MACHINES.md`.
  Mandatory. Write `none` for work that used no compute. If an investigation spans two
  machines, say so here and name the machine beside each individual result.
- **Goal** — what question this work answers, in two or three sentences.
- **Outcome** — what is now true. Empty while `in-progress`.
- **Where things live** — repo paths touched, weka paths, SLURM job ids, result dirs.
- **Index** — one line per detail file.

Detail files are free-form but should each cover one thing: upstream research, a design
decision, an environment build, an experiment run, an analysis. Number them in the order
someone should read them.

## Conventions

- **Record what failed.** A rejected approach with the reason is worth more than a clean
  description of the one that worked. Dead ends are the expensive part.
- **Link, don't copy.** Reference repo files as `path/to/file.py:line`. Reference weka
  paths in full. Don't paste code that already exists in the repo.
- **Dates absolute.** "2026-10-30", never "yesterday" or "last week".
- **Numbers with provenance.** A result gets its SLURM job id, the config that produced
  it, and the oracle budget. A number without provenance is not a result.
- **Machines are provenance too.** Job ids are only unique within one cluster, and
  walltime and memory numbers do not transfer between them. Every overview names its
  machine; a report whose results came from more than one names the machine per result.
- **Uncertainty stated.** If something was not verified, say so. "Not run yet" and
  "verified on job 370184" are different claims and must look different.

## Where large things live

Nothing big goes in `reports/`. Checkouts, model checkpoints, conda envs and raw results
live under `/mnt/weka/$USER`:

| What | Path |
|---|---|
| Experiment results | `/mnt/weka/gsimonyan/results/<method>/...` |
| SLURM logs | `/mnt/weka/gsimonyan/results/slurm_logs/<job-name>/<jobid>.{out,err}` |
| Upstream checkouts, priors | `/mnt/weka/gsimonyan/large-assets/<project>/` |
| Conda envs | `/mnt/weka/gsimonyan/envs/<name>` |

Reports point at those paths; they never hold copies.

## Running things

Everything goes through SLURM — no long-running work on the login node. Login shells here
are cgroup-capped at 4 GiB, which is enough to OOM-kill a conda solve. Submission scripts
live beside the code they run, e.g. `reinvent4/slurm/*.slurm`.

## Index

| Directory | Topic | Status |
|---|---|---|
| `2026-10-30-reinvent4-integration/` | Adding REINVENT4 as a fifth benchmark method | blocked (Phase 0 smoke) |
| `2026-11-07-claude-agent-system/` | Skills and agents under `.claude/` for reporting, SLURM design, testing, refactoring | done |
| `2026-11-05-reinvent4-seminar/` | Reading plan + per-paper notes for a seminar on REINVENT4 | in-progress |

That directory's `06-reinvent-lineage-bibliography.md` is the reading list for the whole
REINVENT line (v1-v4, every prior, every RL variant), with DOIs.

## SLURM partitions

Only these, chosen by the job's resource shape:

| Partition | For |
|---|---|
| `research` | regular GPU jobs (one or a few GPUs) |
| `research8` | jobs that need a full 8-GPU node |
| `research_cpu` | CPU-only jobs |
| `premium` | deadlines or other extraordinary situations, **only when the user says so in advance** |

No other partition, including `rtx`, `all`, `defq` and `students` — even when one is idle
and `research` has a day-long queue. The partition belongs in the `#SBATCH --partition=`
line of the script, never in an `sbatch --partition=` override. A long queue is something
to report and wait out, not to route around.
