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
live under the machine's scratch root — `$SCRATCH` below, which is
`/nfs/dgx/raid/chem/$USER` on `arubani` and `/mnt/weka/$USER` on `yerevann-cluster`
(`MACHINES.md` has both):

| What | Path |
|---|---|
| Experiment results | `$SCRATCH/results/<method>/...` |
| SLURM logs | `$SCRATCH/results/slurm_logs/<job-name>/<jobid>.{out,err}` |
| Upstream checkouts, priors | `$SCRATCH/large-assets/<project>/` |
| Conda envs | `$SCRATCH/envs/<name>` |

Reports point at those paths **expanded in full**, with the machine named; they never
hold copies.

## Running things

Everything goes through SLURM. *Why* differs by machine and is worth knowing: on
`yerevann-cluster` the login node is cgroup-capped at 4 GiB and will OOM-kill a conda
solve; on `arubani` there is no login node at all — you are on `dgx`, the compute node,
uncapped, sharing it with other users' jobs. Neither is a reason to run heavy work
outside the scheduler. Submission scripts live beside the code they run, e.g.
`reinvent4/slurm/*.slurm`.

## Index

| Directory | Topic | Status |
|---|---|---|
| `2026-10-30-reinvent4-integration/` | Adding REINVENT4 as a fifth benchmark method | blocked (Phase 0 smoke) |
| `2026-11-07-claude-agent-system/` | Skills and agents under `.claude/` for reporting, SLURM design, testing, refactoring | done |
| `2026-11-05-reinvent4-seminar/` | Reading plan + per-paper notes for a seminar on REINVENT4 | in-progress |
| `2026-12-04-arubani-port/` | Porting the REINVENT4 work to the `arubani` machine | in-progress |
| `2026-12-05-oracle-determinism/` | Why the docking oracle does not reproduce at a fixed seed; the seeded backend, kept opt-in | done |
| `2026-12-08-yerevann-port/` | Porting the REINVENT4 experiments back to `yerevann-cluster`, and running them there | in-progress |
| `2026-12-24-genetic-rl-chemllama/` | A genetic + RL algorithm (FAME) on ChemLlama for the lead tasks. The evolutionary prompting carries it; the RL and gating on top are **not established** across four backbones (margin +0.081, t = 1.11 pooled, job 495166) or across budgets (+0.400 at 1000 calls, +0.367 at 10000, job 499329), and the earlier "helps a weak prior only" reading was refuted by the 3B checkpoint. **The oracle budget is the lever** and it is worth the same ~+0.97 to the plain baseline as to the full algorithm; ten times the protocol budget still lands 0.112 below the published ChemLlama test row. Two late defects found in the apparatus itself (`15-`): the baseline was stopping early, having spent 69-92 % of its budget against the algorithm's 100 %, and **a seed does not reproduce a run** here at all. Rerunning the baseline without the early stop (arm A0P) **removes 61 % of the algorithm's test margin** — A4 − A0P is +0.372 (t 1.96) on the split the arm was selected on and **+0.085 (t 0.64) on the held-out split**, and the corrected baseline is *ahead* of A4 on the six tasks every method covers (10.694 vs 10.600). **GenMol's runner carries the same defect with half the grace** and it fired in our own runs; Saturn's and Genetic GFN's do not. A graph-edit operator solves the binding constraint and still does not help. **Reopened 2026-12-26:** 87.8 % of the docking budget is spent on molecules that fail a constraint computable without the oracle, and `fa7_06_1` docks 1000 molecules while finding *zero* that the metric may score — arm A7 screens before paying for docking (`16-`). **The smoke run works**: on that cell, at 400 of the 1000 calls, A7 docked 78 feasible molecules where the baseline docked 0, and its best beat the seed fallback by +1.00 (job 501709). Validation pending (502626, 502627). The screen costs 24.7x the GPU time per oracle call, and no other method in this repository filters at all. **The frozen-configuration leaderboard is not a fair race** (`17-`): ChemLlama frozen exp-7 spent 905 of its 1000 oracle calls with one seed on 133, a GenMol cell died on a single molecule, and Saturn's stored summary records no call count at all — our arms spent ~998. The loose stall rule's real cost is that it **cannot tell a converged search from a broken generator**: 23 runs in one directory produced 2-5 molecules a pass and were quietly written out as finished (`15-` §12). The two duplicated `property_computers` copies were differentially tested and **agree exactly**, and the `None`-fingerprint open item had already been fixed (`18-`). **The arm selection that chose A4 was not a fair race either** (`15-` §13): A2 spent 72.7 % of the sweep's budget and A3 87.3 % against A4's 99.9 %, and both report `parp1_06_0`'s bare fallback after dying at 154-643 calls; their full-budget deficit on `5ht1b_06_0` stands, their averages do not. And **one of the nine lead test tasks discriminates nothing**: `fa7_06_2` reports its 8.50 seed floor for every arm, `braf_06_0` for one or two seeds of three, so the split has eight live tasks, not nine (`16-` §6). **And the published rows are not computed under this repository's metric** (`17-` §4): Saturn's published `braf_06_0` is 9.07 against a 9.300 seed floor, a number our rule cannot produce, so every comparison here against a published figure is approximate. Re-docking all fifteen seed floors confirms twelve within ±0.35 but shows **`5ht1b_06_0`'s seed does not dock here at all** (0.00 against a recorded 4.50, five repeats, sd 0), a floor that carries 0.75 of three published validation rows. First place across all nine test tasks (though not on the six-task common subset after the baseline correction) against every method's own stored runs; below the published ChemLlama and GenMol rows, which their own frozen runs do not reach either — but the published lead figures are per-task ceilings that no frozen-config run reaches, the original implementation's own included. **Isolated onto branch `chemllama-fame` on 2026-12-27** (60 files, two commits, not pushed) so the REINVENT4 merge into `main` cannot carry it; the `None`-fingerprint crash fix is a separate self-contained commit offered to `main` on its own merits (`19-`) | in-progress |

That directory's `06-reinvent-lineage-bibliography.md` is the reading list for the whole
REINVENT line (v1-v4, every prior, every RL variant), with DOIs.

## SLURM partitions

**Per-machine.** `MACHINES.md` carries the allowed and forbidden partitions for each
one, and `CLAUDE.md` restates the policy for the machine this checkout is on. They do
not transfer: `arubani` has `a100` and nothing else, `yerevann-cluster` has
`research`/`research8`/`research_cpu`.

What is the same everywhere: the partition belongs in the `#SBATCH --partition=` line of
the script, never in an `sbatch --partition=` override; a partition not on the machine's
allowed list is not used even when it is idle and the allowed one has a day-long queue;
and a long queue is something to report and wait out, not to route around.
