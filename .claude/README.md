# `.claude/` — the working system for this repo

Four specialists plus an orchestrator. The knowledge lives in **skills**; **agents** are
thin wrappers that load a skill and do the work in their own context window.

```
.claude/
  skills/
    research-workflow/     orchestrator: who does what, in what order
    reporting/             the reports/ lab notebook
    experiment-design/     SLURM sizing, partitions, GPU packing
      references/slurm-resources.md    hardware, partition table, formulas
      scripts/calibrate.sh             sizes a request from sacct history
    test-design/           invariants, schema validation, differential tests
    commit-refactor/       pre-commit cleanup with behaviour preservation
  agents/
    reporter.md  experiment-designer.md  test-author.md  refactorer.md
```

## Using it

Skills load automatically when their description matches the task, or explicitly:

```
/reporting            /experiment-design
/test-design          /commit-refactor
/research-workflow
```

Agents are spawned by the main session via the Agent tool. Start a multi-step task by
loading `research-workflow`; it routes.

The one tool here that runs standalone:

```bash
.claude/skills/experiment-design/scripts/calibrate.sh <job-name-pattern> [days]
```

It prints what comparable past jobs actually used versus what they requested, and a
suggested `#SBATCH` block. Run it before writing any new `.slurm` file.

## Optional: enforce the refactor pass on every commit

`.claude/hooks/pre-commit-guard.sh` intercepts `git commit` and asks for confirmation
unless the `commit-refactor` pass has run for the current staged tree. It is **off by
default** — a skill triggers when its description matches, which is usually enough; the
hook makes it mandatory instead.

Turn it on by creating `.claude/settings.json`:

```json
{
  "hooks": {
    "PreToolUse": [
      { "matcher": "Bash",
        "hooks": [
          { "type": "command",
            "command": "$CLAUDE_PROJECT_DIR/.claude/hooks/pre-commit-guard.sh" }
        ] }
    ]
  }
}
```

The marker is keyed to the staged tree, so re-staging re-arms the guard. Non-commit
commands pass through untouched.

## Design notes

- **Agents do not submit, commit or push.** They prepare the command and hand it back;
  the user decides. Nothing here takes an outward-facing action on its own.
- **Model policy: pin a floor, not a budget.** Skills have no model — a skill is
  instructions loaded into whoever invoked it, so it runs on that session's model. Only
  agents have `model:`. The test applied here is not "which job is hardest" but **"if
  this agent is wrong, how long until anyone notices?"**

  | Agent | Model | Why |
  |---|---|---|
  | `test-author` | `opus` | A test that passes while checking the wrong thing creates false confidence and stays invisible indefinitely. This repo shipped 38 green tests over an inert `--seed` flag. |
  | `refactorer` | `opus` | A change that alters numerics while being called a refactor silently invalidates every result produced before it. |
  | `reporter` | inherit | Errors show up as a thin or wrong report that a human reads. |
  | `experiment-designer` | inherit | Errors show up fast and loudly — the job queues forever, OOMs, or is rejected. |

  The two pins are a **floor**, not an optimization: with no `defaultSubagentModel`
  configured, agents inherit the session model, so switching the session to a cheaper
  model would otherwise silently degrade exactly the two agents whose mistakes are
  expensive and invisible. Use the alias (`opus`), never a dated id like
  `claude-opus-5-5`, so the pin tracks the current generation instead of freezing. A
  `model` argument on the Agent call still overrides the frontmatter, so nothing is
  locked in.

  No agent here is pinned *down*, because none of this work is mechanical — the
  mechanical parts were deliberately pushed into scripts (`calibrate.sh` does the `sacct`
  arithmetic, the hook does the git check) rather than into a cheaper model. If a
  genuinely mechanical agent is added later (a job watcher, a log summariser), `haiku`
  is the right call for it.

  This is a reasoning-from-consequences argument, not a measured one: there is no
  benchmark here showing Opus beats Sonnet on these specific tasks.
- **Skills over agents for small work.** An agent costs a full context window and
  returns only a summary. One test or one `#SBATCH` line is faster done inline with the
  skill loaded.
- **Cluster facts are dated.** `references/slurm-resources.md` was measured 2026-11-07;
  it names the commands to re-measure with.

## Portability to other projects

`test-design` and `commit-refactor` are close to generic — the examples are from this
repo but the procedures are not. `reporting` depends on the `reports/` layout, so copy
`reports/README.md` with it. `experiment-design` is specific to this cluster: the
partition policy and the hardware table in `references/` must be re-measured elsewhere;
`calibrate.sh` works on any Slurm installation with accounting enabled.
