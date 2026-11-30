# Tasks for helper agents (Codex, Antigravity)

Claude Code is the project lead. It decides what to delegate, writes one task file per job (`tasks/<YYYY-MM-DD>_<name>.md`,
from `tasks/TEMPLATE.md`), runs the helper with `scripts/agents/delegate.sh`, then reviews the result. Helpers do only the task.

## Rules for the helper agent

1. Read the whole task file first. Do **only** what it asks, touching **only** the files it lists under "Files you may change".
   If something else must change, stop and say so in the report instead of changing it.
2. You run in a separate git worktree on branch `task/<id>`. Do not commit: the runner commits your files when you finish. Never push,
   never switch branches, never rewrite history, never touch `main`.
3. No model workloads on this Mac (no GPU; no training, encoding or reranking runs). Light CPU work only (tests, small scripts,
   data checks on a few files). Long or GPU work is written as code, not run.
4. Never change evaluation code or numbers: `experiments/A_mo_phong_so/`, `docs/`,
   `experiments/results.csv`, `experiments/runs/`, unless the task explicitly lists them.
5. Never print, read or copy tokens or secrets (`~/.kaggle`, `GITHUB_TOKEN`, `.env`). Codex may download release assets (network on, user-approved 26/11/2026) but no uploads, no releases created, no
   Kaggle/Colab launches.
6. Do not create files under `data/` in the repo; test fixtures go under `tests/fixtures/` or a temp dir.
7. Run the task's **Done check** commands yourself and paste their real output in the report. If a check fails and you cannot
   fix it within the task's scope, report the failure; do not weaken the check.
8. Write the report to `tasks/<id>.REPORT.md`:
   - Status: done / partial / blocked
   - What changed (files, one line each)
   - Done check: commands and their output (trimmed)
   - Doubts, assumptions, anything the reviewer must look at
   Keep it short; the reviewer reads the diff too.
9. Fix rounds: if `tasks/<id>.REVIEW.md` exists, the reviewer found problems; fix exactly those points and add a short "Fix round" section to the report.
10. Narrate for the human reader: the user follows your run live in the Research Hub log. Before each group of commands or
    edits write one short Vietnamese sentence (what you do and why); after a failed command, one sentence on what the error
    means. Do not paste the command again. Antigravity: keep each narration to a single line, as plain text between tool calls.
11. Code style: follow the surrounding code; English comments and identifiers; no new dependencies unless the task allows.
12. **Test thoroughly - code you write may run for hours on Kaggle GPU quota** (a duplicate bug once wasted ~7h). Before reporting
    done: run the new path end-to-end on CPU with a tiny sample (a few queries/docs), not just `py_compile`; check invariants
    (no duplicate query/doc/shard IDs, expected row/query counts, shards cover everything with no overlap and merge in order,
    output/asset names never overwrite each other, env/JOB variables not silently overridden); add cheap `assert`s that fail at
    the start of a GPU session rather than hours later. List every check you ran, with output, in the report.
