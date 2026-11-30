# Handoff overview
Updated: 2026-11-29  |  By: claude-code:lead  |  Branch: part-b

Each role keeps its own handoff file current (PROTOCOL.md section 3.2). An agent taking over a role, Claude Code or Cursor, starts from that role's file.

| Role | Handoff | Branch / worktree | State |
|---|---|---|---|
| lead | [handoff/lead.md](handoff/lead.md) | part-b / main checkout | three decision-log lines held for Dami; no merges yet |
| cert | [handoff/cert.md](handoff/cert.md) | pb-cert / ../lmc-cert | reported done at 07ae82a; nonlinear energy check fails |
| metrics | [handoff/metrics.md](handoff/metrics.md) | pb-metrics / ../lmc-metrics | reported done at 9df0d5a; found two B1 bugs |
| xcheck | [handoff/xcheck.md](handoff/xcheck.md) | pb-xcheck / ../lmc-xcheck | reported done at e6b34e3; 499/500 agree |

## Next step (exactly one, concrete)
- Lead: once Dami allows merges, review and merge pb-metrics first (handoff/lead.md has the steps).

## Waiting on Dami
- See the "Waiting on Dami" section of each role's file. The lead's file collects the ones that block merging.

## Watch out
- Before an agent from the other system takes over a role, read that role's brief in docs/agents/<role>.md and its handoff file, then claim the role on the BOARD.
