# Two silent portability bugs, both in the shared mechanism

**Machine:** `yerevann-cluster`. **Date:** 2026-12-08.

`11-porting-the-experiments.md` predicted that "the first real port will find something".
It found two things, within a minute of each other. Neither is machine-specific code;
both are in the mechanism every machine shares, and both fail by **printing nothing**,
which is the expensive kind.

## 1. `scontrol show config` exits 1 here, and that killed every launcher

### Symptom

`bash reinvent4/slurm/preflight.sh` printed one line — its first section header — and
exited 1. No failure, no error, no explanation.

### Root cause

`reinvent4/slurm/_machine.sh:46` resolved the machine name with:

```bash
PMO_MACHINE="$(scontrol show config 2>/dev/null \
  | sed -n 's/^ClusterName[[:space:]]*=[[:space:]]*//p' | tr -d '[:space:]')"
```

On this cluster `scontrol show config` prints the entire configuration correctly, ends
with `Slurmctld(primary) at bcm11-headnode is DOWN`, and **exits 1**. A backup controller
is serving: `sbatch`, `squeue`, `sinfo` and `sacct` all work normally, and job 426158 was
submitted and ran during this investigation.

`_machine.sh` runs `set -euo pipefail`. With `pipefail` the assignment inherits that 1,
and `-e` then terminates the shell — before `_machine.sh` has printed anything at all.
Measured directly:

```
$ scontrol show config >/dev/null 2>/dev/null; echo $?
1
$ bash -c 'set -uo pipefail; PROJECT_ROOT=$PWD; source reinvent4/slurm/_machine.sh >/dev/null; echo SURVIVED'
(no output)
$ PMO_MACHINE=slurm bash -c '...same...'
SURVIVED rc=0
```

The variable's **value was always correct**; only the exit status was not.

### Why it never showed on `arubani`

`arubani`'s controller is up, so `scontrol show config` exits 0 there. The bug is
invisible on any cluster with a healthy primary controller, which is why a mechanism
verified end to end on one machine — `preflight.sh` passing with 0 failures, 14 scripts
dry-run with stub interpreters — still could not run a single job here.

### Blast radius

Every one of the 14 launchers sources `_machine.sh` as its first real act. Each would
have died in its first second, after printing nothing, having consumed a queue slot.

### Fix

`|| true` on the pipeline, with the reason recorded at the site
(`reinvent4/slurm/_machine.sh`).

## 2. `set -e` leaks out of `_machine.sh` into whatever sourced it

### Symptom

After fixing (1), `preflight.sh` reached section 8 and stopped there — again printing
nothing further, again exiting non-zero.

### Root cause

`preflight.sh:14` deliberately chooses `set -uo pipefail` and says so in a comment:

```bash
set -uo pipefail   # NOT -e: this script's job is to collect failures, not stop at one
```

Sourcing `_machine.sh` executes its `set -euo pipefail` **in the caller's shell**,
silently overriding that choice. The script then died at `preflight.sh:142`, which is the
same `scontrol show config` pipeline from bug (1) in a different place.

So the two bugs share a root and compound: the first made the mechanism unusable, and the
second ensured the diagnostic tool could not say so.

### Fix

`set +e +o pipefail` immediately after the source, restoring the contract the file
documents for itself, plus `|| true` on the `scontrol` pipeline at line 142. Both
commented in place.

### What was deliberately NOT done

`_machine.sh`'s `set -euo pipefail` was left alone. Fourteen launchers rely on it for
fail-fast behaviour, and changing shell-option semantics under all of them to fix one
caller is a far larger change than the one caller needs. The leak is now documented at
`preflight.sh`'s source site; a future caller that wants different options must do the
same thing. That is a wart, and it is written down as one.

## Why no test caught either

Both suites pass `_machine.sh` over entirely: they test runner logic, config schemas,
splits and budget accounting — Python, not the shell preamble. The only check of the
preamble was the `arubani` dry run described in `11-`, which ran the scripts **on the
machine the preamble was written for**. A shell-level check that sources `_machine.sh` in
a subshell and asserts the shell survives would have caught bug (1) on any machine with a
down controller, and is the obvious regression test to add.

Not written yet — recorded here as an open item rather than claimed.
