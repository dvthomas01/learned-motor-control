# Handoff
Updated: 2026-11-29  |  By: cursor:setup  |  Branch: part-b  |  HEAD: e003b0c

## Done this session
- Installed the protocol (section 0): docs/agents/PROTOCOL.md, AGENTS.md, .cursor/rules/protocol.mdc, this file, and the pointer line at the top of CLAUDE_PART_B.md. Commit c0293c0.
- CLAUDE.md is now tracked on part-b, with the pointer line. The sentence about Abhishek's role was dropped first, on Dami's OK. CLAUDE.md was removed from .git/info/exclude. Commit e003b0c.

## Current state
- Tests: 509 pass, Part A regression: pass (5 tests).
- Pushed: yes, part-b at e003b0c.
- Uncommitted changes: none of mine. The main checkout still holds the lead's uncommitted edits to CLAUDE_PART_B.md (decision log line approving the three B1 choices), docs/agents/BOARD.md, and docs/agents/cert.md, metrics.md, xcheck.md. I left them alone.

## In progress (not finished)
- Nothing. Cursor holds no task and has no BOARD row.

## Next step (exactly one, concrete)
- Lead: bring CLAUDE.md into each worker worktree (../lmc-cert, ../lmc-metrics, ../lmc-xcheck). Each has an untracked local CLAUDE.md, which is now no longer ignored, so merging part-b will refuse to overwrite it. In each worktree run `rm CLAUDE.md` and then merge or rebase onto part-b. The local copies differ from the tracked one only by the dropped Abhishek sentence and the missing pointer line, so nothing is lost.

## Waiting on Dami
- A task and role for Cursor.

## Watch out
- Cursor adds "Co-authored-by: Cursor" to commits made with `git commit` while Settings > Git & PRs > Attribution > Commit Attribution is on. It got into c0293c0, which stays as is because pushed history is never rewritten. Until that setting is off, Cursor commits with `git commit-tree` (message with only the `Agent: cursor` trailer) and checks the message before every push.
- experiments/LOG.md is newest first, so new entries go at the top, under the template.
- docs/agents/BOARD.md uses the lead's worker columns, not the section 3.1 format.
- CLAUDE.md still has en dashes (for example "seeds 0–4"). It was committed as is on Dami's instruction.
