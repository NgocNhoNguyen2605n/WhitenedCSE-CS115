#!/usr/bin/env bash
# Run one task file with a helper agent (Codex or Antigravity) in its own git worktree on branch task/<id>.
# Claude Code (the lead) calls this, usually in the background, then reviews tasks/<id>.REPORT.md and the branch diff.
#
# Usage: scripts/agents/delegate.sh codex|agy tasks/<id>.md [effort]
#        DELEGATE_RESUME=1 scripts/agents/delegate.sh codex|agy tasks/<id>.md [effort]
#          -> continue the SAME agent session on the same worktree (the agent remembers its own work), after the reviewer
#             wrote tasks/<id>.REVIEW.md (what is wrong, how to reproduce). Use for fix rounds, not for new tasks.
#   codex: model gpt-6.2-sol, effort low|medium|high|xhigh|max (default medium; use low for labeling/data gen)
#   agy:   model gemini-4-neon-<effort>, effort low|medium|high|xhigh (default medium; use high for complex/retry bugs)
# Env: DELEGATE_REPO (git repo the task belongs to; default this RETECO repo; the task path is relative to it),
#      DELEGATE_CODEX_NET (default 1: Codex sandbox has network, e.g. to download release assets; 0 = off),
#      AGY_SETTINGS (allow-list file for agy, default scripts/agents/agy_settings.json; e.g. agy_settings_kaggle.json),
#      RETECO_AGENT_WT (runs dir, default <repo parent>/agent_worktrees), CODEX_BIN, CODEX_MODEL, AGY_MODEL_BASE
#
# Live monitoring (read by the Research Hub "Agents" page), in the runs dir:
#   <id>.status.json   {id, agent, model, effort, task, title, repo, worktree, branch, pid, state, started_at, ended_at,
#                       exit_code, commits, report, events, log}; state: running -> done | failed
#   <id>.events.jsonl  the agent's own JSON event stream, appended live (codex exec --json / agy stream-json)
#   <id>.log           runner messages and stderr
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd -P)
AGENT=${1:?codex|agy}; TASK=${2:?tasks/<id>.md}; EFFORT=${3:-medium}
REPO=$(git -C "${DELEGATE_REPO:-$HERE/../..}" rev-parse --show-toplevel)
ID=$(basename "$TASK" .md)
[ -f "$REPO/$TASK" ] || { echo "DELEGATE | no task file $REPO/$TASK"; exit 1; }
PARENT=$(dirname "$REPO"); [ "$(basename "$PARENT")" = agent_worktrees ] || PARENT="$PARENT/agent_worktrees"   # stacked task on a task worktree
WT_ROOT=${RETECO_AGENT_WT:-$PARENT}
mkdir -p "$WT_ROOT"; WT_ROOT=$(cd "$WT_ROOT" && pwd -P)   # Codex needs a normalized path
WT="$WT_ROOT/$ID"
LOG="$WT_ROOT/$ID.log"; EVENTS="$WT_ROOT/$ID.events.jsonl"; STATUS="$WT_ROOT/$ID.status.json"
GITDIR=$(cd "$(git -C "$REPO" rev-parse --git-common-dir)" && pwd -P)   # commits from a worktree write here
# housekeeping: drop run logs older than 30 days whose worktree was already removed (worktrees are removed after review)
find "$WT_ROOT" -maxdepth 1 -name '*.status.json' -mtime +30 2>/dev/null | while read -r f; do
  old="${f%.status.json}"; [ -d "$old" ] || rm -f "$old".status.json "$old".events.jsonl "$old".log "$old".last.txt
done
case "$AGENT" in
  codex) MODEL=${CODEX_MODEL:-gpt-6.2-sol} ;;
  agy|antigravity) AGENT=agy; MODEL="${AGY_MODEL_BASE:-gemini-4-neon}-$EFFORT" ;;
  *) echo "DELEGATE | unknown agent $AGENT"; exit 1 ;;
esac

# write/update the status file atomically: status key=value ...
status() {
  python3 - "$STATUS" "$@" <<'PY'
import json, os, sys, time
path, kv = sys.argv[1], sys.argv[2:]
try:
    d = json.load(open(path))
except Exception:
    d = {}
for item in kv:
    k, v = item.split("=", 1)
    d[k] = int(v) if v.lstrip("-").isdigit() and k in ("pid", "exit_code", "commits") else v
d["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
tmp = path + ".tmp"
json.dump(d, open(tmp, "w"), indent=1, ensure_ascii=False)
os.replace(tmp, path)
PY
}

if [ ! -d "$WT" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git -C "$REPO" worktree add -q -b "task/$ID" "$WT" HEAD
  # RETECO data is large (LFS): link the main checkout's copy instead of a second download
  # (tracked data files are marked skip-worktree so the helper can never commit the swap)
  for d in data/track1_tempo data/track2_recor; do
    [ -d "$REPO/$d" ] || continue
    git -C "$WT" ls-files -z "$d" | xargs -0 git -C "$WT" update-index --skip-worktree
    rm -rf "$WT/$d"; ln -s "$REPO/$d" "$WT/$d"
  done
fi
# the task file may be newer than HEAD (written but not committed yet)
mkdir -p "$WT/tasks"; cp "$REPO/$TASK" "$WT/tasks/$ID.md"
[ -f "$REPO/tasks/README.md" ] && cp "$REPO/tasks/README.md" "$WT/tasks/README.md"
[ -f "$REPO/tasks/$ID.REVIEW.md" ] && cp "$REPO/tasks/$ID.REVIEW.md" "$WT/tasks/$ID.REVIEW.md"
SESSION=""
if [ -n "${DELEGATE_RESUME:-}" ]; then
  # the previous run's session id: Codex thread.started.thread_id / Antigravity conversation_id
  SESSION=$(python3 - "$EVENTS" <<'PY'
import json, sys
sid = ""
try:
    for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        sid = d.get("thread_id") or (d.get("step_update") or d.get("result") or {}).get("conversation_id") or sid
except OSError:
    pass
print(sid)
PY
)
  [ -n "$SESSION" ] || { echo "DELEGATE | resume: no previous session id in $EVENTS"; exit 1; }
  [ -f "$WT/tasks/$ID.REVIEW.md" ] || { echo "DELEGATE | resume: write tasks/$ID.REVIEW.md first"; exit 1; }
  cp "$EVENTS" "$EVENTS.prev-$(date +%H%M%S)"
fi
RULES="tasks/README.md"; [ -f "$WT/$RULES" ] || RULES="AGENTS.md"
TITLE=$(grep -m1 '^# ' "$REPO/$TASK" | sed 's/^# //' || true)

# The Research Hub log page shows an agent's own messages as readable lines; raw commands are hard to follow.
NARRATE="Narration: before each group of commands or edits, write ONE short sentence in Vietnamese saying what you are doing and
why (e.g. 'Kiểm tra log phiên v644 vì đã QUEUED 2 phút'); after a failed command, one sentence on what the error means.
The user reads these lines live in the Hub; do not repeat the command itself."
PROMPT="You are a helper agent. First read $RULES (rules) and then tasks/$ID.md (your task).
Do exactly that task in this working directory (git worktree on branch task/$ID), run its Done check, write
tasks/$ID.REPORT.md (status, files changed, Done check output, doubts). Do not run git commit/push (the runner commits
your files). $NARRATE
Reply at the end with one line: STATUS <done|partial|blocked> and the report path."
[ -n "$SESSION" ] && PROMPT="The reviewer checked your work on tasks/$ID.md and wrote tasks/$ID.REVIEW.md. Read it, fix exactly
those points (same rules, same allowed files), rerun the Done check, and update tasks/$ID.REPORT.md with a short
'Fix round' section. Do not run git commit/push. $NARRATE
End with one line: STATUS <done|partial|blocked>."

: > "$EVENTS"
status id="$ID" agent="$AGENT" model="$MODEL" effort="$EFFORT" task="$TASK" title="$TITLE" repo="$REPO" worktree="$WT" \
  branch="task/$ID" pid="$$" state=running started_at="$(date +%Y-%m-%dT%H:%M:%S%z)" ended_at= exit_code= commits=0 \
  report= events="$EVENTS" log="$LOG" resumed="${SESSION:+yes}"
echo "DELEGATE | $ID | $AGENT $MODEL effort $EFFORT | worktree $WT | ${SESSION:+resume $SESSION | }start $(date +%H:%M:%S)" | tee -a "$LOG"
cd "$WT"
RC=0
case "$AGENT" in
  codex)
    CX=${CODEX_BIN:-/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex}
    NET=(); [ "${DELEGATE_CODEX_NET:-1}" = 1 ] && NET=(-c 'sandbox_workspace_write.network_access=true')   # user-approved 26/11/2026: Codex may download release assets; set DELEGATE_CODEX_NET=0 to disable
    if [ -n "$SESSION" ]; then
      "$CX" exec resume --json -m "$MODEL" -c model_reasoning_effort="\"$EFFORT\"" -c sandbox_mode='"workspace-write"' "${NET[@]}" \
        -c "sandbox_workspace_write.writable_roots=[\"$GITDIR\"]" -o "$WT_ROOT/$ID.last.txt" "$SESSION" "$PROMPT" \
        </dev/null >>"$EVENTS" 2>>"$LOG" || RC=$?
    else
      "$CX" exec --json -m "$MODEL" -c model_reasoning_effort="\"$EFFORT\"" -s workspace-write "${NET[@]}" -C "$WT" --add-dir "$GITDIR" \
        -o "$WT_ROOT/$ID.last.txt" "$PROMPT" </dev/null >>"$EVENTS" 2>>"$LOG" || RC=$?
    fi ;;
  agy)
    agy -p "$PROMPT" --project "CLI Project" ${SESSION:+--conversation "$SESSION"} --model "$MODEL" --mode accept-edits --sandbox --add-dir "$GITDIR" --output-format stream-json \
      --settings "${AGY_SETTINGS:-$HERE/agy_settings.json}" --print-timeout 0s </dev/null >>"$EVENTS" 2>>"$LOG" || RC=$? ;;
esac
echo "DELEGATE | $ID | end $(date +%H:%M:%S) | exit $RC" | tee -a "$LOG"
# the runner commits (Codex's sandbox cannot write .git); the reviewer reads this commit's diff
git -C "$WT" add -A
git -C "$WT" diff --cached --quiet || git -C "$WT" commit -q -m "task $ID ($AGENT $MODEL, effort $EFFORT)"
N=$(git -C "$WT" log --oneline HEAD --not "$(git -C "$REPO" rev-parse HEAD)" | wc -l | tr -d ' ')
REPORT=""; [ -f "$WT/tasks/$ID.REPORT.md" ] && REPORT="$WT/tasks/$ID.REPORT.md"
[ "$RC" = 0 ] && STATE=done || STATE=failed
status state="$STATE" ended_at="$(date +%Y-%m-%dT%H:%M:%S%z)" exit_code="$RC" commits="$N" report="$REPORT"
echo "DELEGATE | commits: $N | report: ${REPORT:-MISSING} | state $STATE" | tee -a "$LOG"
