# Claude agent/skill system for PMO-Dock

**Status:** done — 2026-11-07

**Machine:** `yerevann-cluster` (see `../MACHINES.md`).

## Goal
Turn the working practices this repo arrived at the hard way — SLURM sizing, the
`reports/` notebook, invariant testing, pre-commit cleanup — into skills and agents that
apply automatically, here and in other projects.

## Outcome
Five skills, four agents, one optional hook, and a root `CLAUDE.md`. Verified: frontmatter
valid, `calibrate.sh` runs against real `sacct` data, and one agent brief run end to end
against `reinvent4/slurm/hit.slurm`.

**Registration confirmed 2026-11-07** in a session started after the files existed: all
five skills list and load, all four agents list, and `reporter` was spawned end to end.
Three agents are registered but not yet behaviourally spot-checked, and two `calibrate.sh`
defects were found by that test and have since been fixed — see
`01-registration-test.md` and Open items.

## Where things live
| What | Where |
|---|---|
| System | `.claude/` (committable; not gitignored) |
| Entry point for humans | `.claude/README.md` |
| Always-loaded conventions | `CLAUDE.md` |

| Skill | Agent | Covers |
|---|---|---|
| `research-workflow` | — (orchestrator; main session) | Routing, pipeline, standing constraints |
| `reporting` | `reporter` | The `reports/` notebook |
| `experiment-design` | `experiment-designer` | Partitions, sizing, GPU packing, sbatch |
| `test-design` | `test-author` | Invariants, schema validation, differential tests |
| `commit-refactor` | `refactorer` | Pre-commit cleanup, behaviour preservation |

## Index
| File | Covers |
|---|---|
| `01-registration-test.md` | 2026-11-07 registration test in a fresh session: all 5 skills and 4 agents register and load; cross-reference audit; cluster facts re-verified; two `calibrate.sh` defects |

## Design decisions
- **Knowledge in skills, agents as thin wrappers.** An agent is one paragraph of role
  plus "load skill X". Avoids two copies of the rules drifting apart, and lets the main
  session use the same knowledge inline for small work without paying for a subagent.
- **Orchestrator is a skill, not an agent.** Only the main session has the Agent tool, so
  an orchestrator agent could not actually delegate. Rejected.
- **Agents do not submit, commit or push.** They prepare and hand back. Nothing in the
  system takes an outward-facing action on its own.
- **Hook off by default.** `.claude/hooks/pre-commit-guard.sh` can force the refactor
  pass on every `git commit`, but enabling it is the user's call — a mis-set hook blocks
  a core workflow. Documented in `.claude/README.md`.

## Cluster facts measured today
`sinfo`, `scontrol show node gpu01`, `scontrol show partition research`:

- gpu01–09: 8 × H100 80 GB, 224 logical CPUs, 2.0 TB RAM, `TmpDisk=0`. Fair share per
  GPU: 28 CPUs, ~256 GB.
- `research` / `research8` / `research_cpu`: `MaxTime=15-00:00:00`, `DefaultTime=4:00:00`.
- **`premium` does not exist** (`scontrol show partition premium` → not found). It would
  have to be created before it can be used.
- `DefMemPerCPU=8192` — a script with no `--mem` silently gets 8 GB × CPUs.
- `TRESBillingWeights=CPU=1,GRES/gpu:h100=28` — CPUs 1–28 on a 1-GPU job are free.

## Verification
| Check | Result |
|---|---|
| Frontmatter on all 9 skill/agent files | valid; `name` matches dir/filename |
| `.claude/` and `CLAUDE.md` committable | yes — `git check-ignore` clears both |
| `calibrate.sh` on real data | works; see correction below |
| `pre-commit-guard.sh` dry run | passes non-commits through, intercepts `git commit` |
| Agent brief end to end | ran on `reinvent4/slurm/hit.slurm`, produced correct sizing and found 8 skill defects |
| Skill examples are real repo code | each verified against the file it cites |

**Not verified (as written 2026-11-07, earlier in the day):** the skills and agents are
not visible to the session that wrote them — Claude Code loads `.claude/skills/` and
`.claude/agents/` at startup. The agent test was run by pointing a general-purpose agent
at the files on disk, which exercises the same content but not the registry. Needs a
session restart to confirm auto-loading.

> **Correction — 2026-11-07 (later session):** registry loading is now **verified**, so
> the paragraph above no longer describes the current state. In a session started after
> the files existed, all five skills appear in the available-skills list (unprefixed, so
> the documented `/reporting`-style invocation is correct) and all five load through the
> Skill tool; all four agents appear in the available agent-types list with the
> frontmatter `description` and `tools` verbatim. `reporter` is additionally confirmed
> spawnable end to end — `01-registration-test.md` was written by that spawn.
> `experiment-designer`, `test-author` and `refactorer` are confirmed **registered and
> listed only**; they were deliberately not spawned to save tokens, so their behaviour
> remains untested. Nothing failed to register. Details and the rest of the session's
> findings: `01-registration-test.md`.

## Defect found in my own tooling
The first `calibrate.sh` passed `-X` to `sacct`. `MaxRSS` lives only on step rows
(`360856.batch`), which `-X` suppresses — so the memory column was *always* empty, and
the script then printed "empty means no step accounting". The accounting was fine; the
query was wrong. `references/slurm-resources.md` had repeated that wrong diagnosis as a
finding and advised wrapping work in `srun` to fix a non-problem.

Fixed: the script merges step rows per job id. It now reports peak RSS 8.3–23.6 GiB for
jobs that requested 96G — so those runs over-requested **memory ~4×** as well as
**walltime ~25×**. Both numbers are now in the reference as the worked example.

Caught by the verification agent, not by me. The lesson matches the one in `test-design`:
a tool that reports "no data" when the query is wrong looks exactly like a tool reporting
a true negative.

## Open items
- [x] **DONE 2026-11-07** — Restart the session (or reload) to confirm skills and agents
      register, then spot-check one real invocation of each. Confirmed: all 5 skills
      listed and loaded; all 4 agents listed; `reporter` spawned and run end to end.
      `experiment-designer`, `test-author`, `refactorer` registered but **not** spawned —
      behavioural spot-check of those three is still outstanding (see below).
      See `01-registration-test.md`.
- [ ] Spawn `experiment-designer`, `test-author` and `refactorer` at least once each. They
      are confirmed registered, not confirmed working.
- [x] **DONE 2026-11-07 — `calibrate.sh` defect A (substantive), fixed.** Worst-case
      walltime was taken from `Elapsed` over *all* job states, so censored
      `TIMEOUT`/`CANCELLED` rows inflated it — on `vina` it recommended `--time=192:00:00`
      from 98 jobs of which **zero** completed. Runtime and peak RSS are now taken over
      `COMPLETED` only; the header prints the completed/censored split; with nothing
      completed the script refuses to suggest and directs you to a pilot. The rule is also
      written into the `experiment-design` skill and `references/slurm-resources.md` so it
      applies to hand `sacct` queries. See the correction appended to
      `01-registration-test.md`.
- [x] **DONE 2026-11-07 — `calibrate.sh` defect B (minor), fixed.** The suggested block now
      leads with `#SBATCH --partition=research` plus a comment naming `research8` /
      `research_cpu`. Previously it emitted no partition, so a pasted block landed on the
      cluster default `all*`, which the policy forbids.
- [ ] Decide whether to enable the pre-commit hook. Until `.claude/settings.json` exists,
      `pre-commit-guard.sh` is **inert and enforces nothing**.
- [ ] `reinvent4/slurm/hit.slurm` is over-requested (`--time=4-00:00:00`, no `--mem`,
      `--max_workers 4`). Not changed — sizing should come from smoke job 374914, still
      PENDING behind ~299 queued jobs.
- [ ] Add measured VRAM rows to the footprint table in `references/slurm-resources.md`
      once any method's first real run lands.
