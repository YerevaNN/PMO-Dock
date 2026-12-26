#!/bin/bash
# Refuse to run a lead sweep over anything that is not a lead VALIDATION task.
#
#   TARGETS="parp1 fa7 5ht1b" START_MOLS="0 1"
#   source "$PROJECT_ROOT/reinvent4/slurm/_lead_split_guard.sh"
#
# Requires PROJECT_ROOT, REINVENT_PY, TARGETS and START_MOLS to be set; exits 2 if any
# (target, start molecule) pair the caller is about to run is held out.
#
# WHY A SOURCED FILE rather than a copy per launcher. The lead split is BY PAIR, not by
# target: seed molecules 0 and 1 of parp1/fa7/5ht1b are validation, while seed molecule 2
# of those SAME targets is held out, as is every molecule of braf and jak2. A guard that
# checked only the target would wave through parp1 mol 2 and quietly invalidate the
# leaderboard row -- a failure with no symptom until someone reads the directory names.
# There must be exactly one copy of this logic. Added 2026-12-08 when the Reinvent-RNN
# lead pilot became the second launcher needing it.
: "${PROJECT_ROOT:?_lead_split_guard.sh: PROJECT_ROOT must be set}"
: "${REINVENT_PY:?_lead_split_guard.sh: REINVENT_PY must be set (source _machine.sh first)}"
: "${TARGETS:?_lead_split_guard.sh: TARGETS must be set}"
: "${START_MOLS:?_lead_split_guard.sh: START_MOLS must be set}"

"$REINVENT_PY" - $TARGETS -- $START_MOLS <<'PYCHECK' || exit 2
import sys
from benchmark.splits import LEAD_VALIDATION_TASKS, is_test_task

argv = sys.argv[1:]
split = argv.index("--")
targets, mols = argv[:split], [int(x) for x in argv[split + 1:]]

bad = []
for t in targets:
    for m in mols:
        if is_test_task("lead", target=t, seed_mol=m):
            bad.append(f"{t} mol {m} is HELD-OUT TEST")
        elif (t, m) not in LEAD_VALIDATION_TASKS:
            bad.append(f"{t} mol {m} is not a lead validation task")
if bad:
    sys.exit("REFUSING -- tuning on a held-out task invalidates the leaderboard row:\n  "
             + "\n  ".join(bad))
print(f"split check: {len(targets) * len(mols)} (target, start mol) pairs, all lead "
      f"validation tasks -- OK")
PYCHECK
