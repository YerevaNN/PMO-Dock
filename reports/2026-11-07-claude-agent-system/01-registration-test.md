# Registration test: do the skills and agents actually load?

**Date:** 2026-11-07. Verification only — no code was changed in this session.

## Why this session exists

The session that wrote `.claude/` (see `00-overview.md`) could not see its own output.
Claude Code reads `.claude/skills/` and `.claude/agents/` **at startup**, so a session
that creates those files is already past the point where they would have been loaded.
That session could therefore only validate frontmatter by eye and exercise skill *content*
by pointing a general-purpose agent at the files on disk. The registry itself — whether
Claude Code finds the directories, parses the frontmatter and offers the skills and agents
as callable — was explicitly recorded as **not verified**.

This session started after the files existed on disk. It is the first one that could test
the registry. That is the headline result below.

## Finding 1 — registration: all pass

### Skills

All five skills appear in this session's available-skills list, **unprefixed** — i.e. as
`reporting`, not `pmo-dock:reporting` — so the `/reporting`-style invocation documented in
`CLAUDE.md` and `.claude/README.md` is the correct one.

All five were then loaded through the Skill tool. Each returned `Launching skill: <name>`
and injected its body with the header
`Base directory for this skill: /home/gsimonyan/PMO-Dock/.claude/skills/<name>`:

| Skill | Listed | Loaded via Skill tool |
|---|---|---|
| `research-workflow` | yes | yes |
| `reporting` | yes | yes |
| `experiment-design` | yes | yes |
| `test-design` | yes | yes |
| `commit-refactor` | yes | yes |

### Agents

All four agents appear in this session's available agent-types list, with the `description`
and `tools` fields taken verbatim from their frontmatter:

| Agent | Listed | Tools as registered |
|---|---|---|
| `reporter` | yes | Read, Write, Edit, Bash, Glob, Grep, Skill |
| `experiment-designer` | yes | Read, Write, Edit, Bash, Glob, Grep, Skill |
| `test-author` | yes | Read, Write, Edit, Bash, Glob, Grep, Skill |
| `refactorer` | yes | Read, Edit, Bash, Glob, Grep, Skill |

**Two different claims, kept apart:**

- `reporter` is **spawned and run** end to end. This file is the evidence: it was written
  by a `reporter` subagent spawn, which loaded the `reporting` skill from the registry and
  followed it.
- `experiment-designer`, `test-author` and `refactorer` are **registered and listed only**.
  They were deliberately not spawned, to save tokens. Registered-and-listed means the
  frontmatter parsed and the harness will accept a spawn request; it does **not** mean the
  agent has been observed doing its job. Those three remain untested at the behavioural
  level.

### Verdict

The registry picked up everything. Nothing failed to register: no wrong directory names,
no malformed frontmatter, no harness limitation. The `00-overview.md` "Not verified"
paragraph is now superseded (a dated correction is appended there rather than deleting it).

## Finding 2 — cross-reference audit: clean

Every repo path cited anywhere under `.claude/` resolves:

- `benchmark/experiment_utils.py`
- `benchmark/actives_loader.py`
- `reinvent4/runner_common.py`
- `genmol/genmol_lead_runner.py`
- `reports/README.md`
- `.claude/skills/experiment-design/references/slurm-resources.md` — resolves correctly
  relative to the skill base directory
- `.claude/skills/experiment-design/scripts/calibrate.sh` — present, executable, mode 0775

No contradictions between skills. The partition policy is stated identically in
`CLAUDE.md`, `research-workflow`, `experiment-design` and `references/slurm-resources.md`.

**One dangling reference, by design:** `.claude/settings.json` is referenced by
`.claude/README.md` and by the header comment of `.claude/hooks/pre-commit-guard.sh`, and
does not exist. Both places say the hook is off by default, so this is intentional rather
than a defect. The practical consequence should still be stated plainly:
**`pre-commit-guard.sh` is currently inert and enforces nothing.** Anyone who assumes the
refactor pass is being forced on commit is wrong until `settings.json` is written.

## Finding 3 — cluster facts re-verified 2026-11-07

Every cluster fact in `.claude/skills/experiment-design/references/slurm-resources.md` was
re-checked against live `sinfo` / `scontrol` this session. **All correct; no corrections
needed.**

| Fact | Status |
|---|---|
| `research` = `gpu[01-08]`; `research8` and `research_cpu` = `gpu[01-09]` | confirmed |
| `MaxTime=15-00:00:00` on all three; `DefaultTime=04:00:00` | confirmed |
| `DefMemPerCPU=8192` | confirmed |
| `TRESBillingWeights=CPU=1,GRES/gpu=28,GRES/gpu:h100=28` | confirmed |
| `gpu01`: `CPUTot=224`, `RealMemory=2063857`, `TmpDisk=0`, `Gres=gpu:h100:8,cpuonly:96` | confirmed |
| `scontrol show partition premium` → `Partition premium not found` | confirmed, exactly as documented |

The off-limits partitions were also confirmed to **exist**, which is what makes the policy
meaningful rather than theoretical: `all*` (the cluster default), `defq`, `students`
(MaxTime 4:00:00), `rtx` (MaxTime 4:00:00). They are reachable and must be avoided by
choice, not by inability.

## Finding 4 — `calibrate.sh` runs, and has two defects

Script: `.claude/skills/experiment-design/scripts/calibrate.sh`

Commands actually run this session:

| Invocation | Exit | Jobs matched | Worst runtime | Peak RSS | Suggested |
|---|---|---|---|---|---|
| `calibrate.sh reinvent4 60` | 0 | 11 | 0:07:00 | 11.5 GiB | `--time=0:30:00`, `--mem=15G` |
| `calibrate.sh vina 60` | 0 | 98 | 120:00:29 | 12.7 GiB | `--time=192:00:00`, `--mem=17G` |
| `calibrate.sh` (no args) | 2 | — | — | — | usage on stderr (correct) |

The `reinvent4` suggestion is sound: those jobs COMPLETED, so 0:07:00 is a real
measurement, and the script's 30-minute floor applied correctly.

### Defect A (substantive) — the suggestion is computed from censored runtimes

`calibrate.sh` takes its worst-case walltime from `Elapsed` across **all** job states. In
the awk `END` block the comparison

```
if (used > maxt) maxt = used
```

(`calibrate.sh:69`) is applied with **no filter on `State`**.

For the `vina` pattern, almost every matched job is `CANCELLED` or `TIMEOUT` — jobs that
hit their cap. Their `Elapsed` is a **censored lower bound**: it says the job ran at least
that long before being killed, not how long the work takes. The 120:00:29 maximum comes
from jobs cancelled at a 5-day limit, and the script turns it into a recommended
`--time=192:00:00` — **eight days**.

Why this matters more than the arithmetic suggests: the `experiment-design` skill names
inflated walltime "the single biggest lever on queue time", because backfill can only
schedule a job into a gap it fits. The tool written specifically to stop over-requesting
is here recommending an eight-day request derived from jobs that never finished. It is
under the 15-day `MaxTime`, so SLURM would accept it silently — nothing would flag it.

The failure mode is the nastiest kind: **the defect is invisible exactly when the job
history is healthy and fires when it is not.** `reinvent4` looks fine only because those
jobs genuinely COMPLETED. A user whose history is full of timeouts — the user most in need
of calibration — gets the worst advice.

**Fix (not applied):** restrict `maxt` to `COMPLETED` jobs; or at minimum exclude
`TIMEOUT`/`CANCELLED` from the maximum and print a warning naming how many rows were
excluded. Location: the awk `END` block of
`.claude/skills/experiment-design/scripts/calibrate.sh` (around line 69).

### Defect B (minor) — the suggested `#SBATCH` block omits the partition

The generated block (`calibrate.sh:80-83`) emits `--time`, `--mem` and `--cpus-per-task`
only. It has no `#SBATCH --partition=` line — the one line that `CLAUDE.md` and the
`experiment-design` skill both treat as non-negotiable.

A user who pastes the block gets a script with **no partition**, which lands on the cluster
default `all*` — a partition the policy explicitly forbids, and which Finding 3 confirms
really exists and really is the default. The tool would thus quietly produce a policy
violation.

**Fix (not applied):** emit `#SBATCH --partition=research`, with a comment to switch to
`research_cpu` / `research8` as the job shape requires.

## Scope note

Neither defect was fixed here; this session was verification only. Both are recorded as
open items in `00-overview.md`.

---

## Correction appended 2026-11-07 — both defects fixed

Both findings above were independently re-verified and then fixed in
`.claude/skills/experiment-design/scripts/calibrate.sh`.

**Defect A confirmed and worse than stated.** Of the 98 `vina` jobs matched, **none
completed**: 88 `CANCELLED`, 9 `TIMEOUT`, 1 `FAILED`. Every input to the 192-hour
suggestion was censored.

Fix: the worst-case runtime and peak RSS are now taken over `COMPLETED` jobs only. The
header prints the completed/censored split and states that censored rows are excluded.
When nothing completed, the script refuses to suggest a block and says to run a pilot
that is allowed to finish.

**Defect B confirmed.** `sinfo` shows `all*` — the asterisk marks it as the cluster
default — so a pasted block with no `--partition` lands on a forbidden partition.

Fix: the suggested block now leads with
`#SBATCH --partition=research` and a comment naming `research8` / `research_cpu`.

### Verified after the fix

| History | Behaviour |
|---|---|
| `vina 60` — 98 jobs, 0 completed | refuses to suggest; directs to a pilot |
| `max3 90` — 15 completed | `--partition=research`, `--time=4:00:00`, `--mem=31G` |
| `reinvent4 60` — mixed | `--time=0:30:00`, `--mem=4G` |

The `reinvent4` numbers moved from 0:07:00 / 11.5 GiB to 0:01:14 / 2.4 GiB once censored
rows were excluded — the earlier figures came from the *failed* smoke runs. That is the
bug reproducing itself on this repo's own history, and the clearest evidence the fix
matters.

The rule is now written into the `experiment-design` skill and into
`references/slurm-resources.md` beside the `sacct` commands, so it applies to hand
queries too, not just to the script.

**Introduced and fixed while patching:** the first attempt put an apostrophe
("job's") inside the awk program, which is held in a single-quoted bash string —
terminating it and breaking the script. Caught by `bash -n` before any use.
