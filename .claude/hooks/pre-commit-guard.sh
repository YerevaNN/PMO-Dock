#!/bin/bash
# PreToolUse(Bash) hook: intercept `git commit` and require the commit-refactor pass first.
#
# DISABLED BY DEFAULT. To enable, add to .claude/settings.json:
#
#   {
#     "hooks": {
#       "PreToolUse": [
#         {
#           "matcher": "Bash",
#           "hooks": [
#             { "type": "command",
#               "command": "$CLAUDE_PROJECT_DIR/.claude/hooks/pre-commit-guard.sh" }
#           ]
#         }
#       ]
#     }
#   }
#
# Behaviour: on a `git commit`, if no marker exists for the current staged tree, it asks
# for confirmation and tells Claude to run the commit-refactor skill. Once the refactor
# pass has run, `touch`ing the marker (printed in the message) lets the commit through.
# The marker is keyed to the staged tree, so changing the staging area re-arms the guard.
set -uo pipefail

input=$(cat)
cmd=$(printf '%s' "$input" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("tool_input",{}).get("command",""))' 2>/dev/null || echo "")

# Only care about git commit; let everything else through untouched.
case "$cmd" in
  *"git commit"*) ;;
  *) exit 0 ;;
esac

cd "${CLAUDE_PROJECT_DIR:-$PWD}" || exit 0
tree=$(git write-tree 2>/dev/null) || exit 0
marker=".git/.refactor-ok-$tree"

if [[ -f "$marker" ]]; then
  exit 0
fi

cat <<JSON
{
  "hookSpecificOutput": {
    "hookEventName": "PreToolUse",
    "permissionDecision": "ask",
    "permissionDecisionReason": "commit-refactor has not run for this staged tree. Load the commit-refactor skill (or the refactorer agent), run the cleanup and the before/after tests, then 'touch $marker' and commit. Approve here only to skip the pass deliberately."
  }
}
JSON
exit 0
