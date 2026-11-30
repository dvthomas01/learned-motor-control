# Handoff
Updated: 2026-11-29  |  By: claude-code:lead  |  Branch: part-b  |  HEAD: see `git log -1 part-b`

## Done this session
- README fix, 742ba67. B1 bumpless-transfer change, e84b4a2. B3 work in progress (not an approval), 80543ab. Interface freeze, ac11664. Worker briefs and BOARD, 0254f05 and 9fd8ddc.
- Worktrees ../lmc-cert, ../lmc-metrics, ../lmc-xcheck on pb-cert, pb-metrics, pb-xcheck. cmux workspaces lead, runs, cert, metrics, xcheck.
- Long-run command now reports the exit code on success and failure; cert brief has the results rule and the stage 2 additions declared before any stage 2 run.
- Per-role handoff files in docs/agents/handoff/; PROTOCOL.md section 3.2 updated to match.

## Current state
- Tests: 509 pass on part-b, Part A regression: pass (5 tests).
- Pushed: yes, part-b.
- Uncommitted changes: CLAUDE_PART_B.md decision log, three lines held until Dami confirms the B1 approval line (the B1 line, plus the two Cursor-approved decisions on c0293c0 and tracking CLAUDE.md).

## In progress (not finished)
- No worker branch is merged. All three reported done:
  - metrics 9df0d5a: 5.4 metrics and the B1/B2 audit, 545 pass, 5 strict xfails for the bugs it found.
  - xcheck e6b34e3: 500 cases agree 499/500 (99.8%), 15 tests pass, certificate comparison skipped because certificate_ok was a stub on its base.
  - cert 07ae82a: B3 stages 1 and 2. Its nonlinear energy check fails (see Waiting on Dami).

## Next step (exactly one, concrete)
- When Dami allows merges: read `git diff part-b...pb-metrics` against docs/agents/metrics.md and its file list, then merge with --no-ff, run the full suite and the Part A regression test, push, and log the merge.

## Waiting on Dami
- Confirm the B1 decision-log line (feedforward sign, short-T_s_max event time, randomization distributions) so the three held lines can be committed.
- Whether merges may start. Merge order is metrics, xcheck, cert, and xcheck's one disagreement holds cert until resolved.
- Two B1 code bugs found independently by metrics and xcheck: the K_p/K_d bumpless transfer (schedule.transfer_scale, changed in e84b4a2) matches the old filter only when the measurement increment is zero, a 13 to 26% rate jump mid-move; and the payload switch breaks rigid coupling (latent, every config is compliant). Changing schedule.py or sim.py needs a decision.
- xcheck case 339 (seed 20261129): at 10 substeps the main sim under-resolves backlash, e_ss 2.7e-3 against a 1.9e-3 limit; agrees from 40 substeps. Also a first-order current-lag error at 10 substeps (pre-existing Part A behavior).
- cert: the nonlinear energy check fails, 741/1000 schedules, from friction and backlash, and 702 even with gains held; 5/1000 diverge on the linear randomized plant; projection 1.1 to 1.3 ms through the interface, missing the 1 ms target. B3 is a STOP milestone.

## Watch out
- `cmux send` and `cmux read-screen` need a ref: runs is workspace:1000000004. `cmux agent message` and `cmux notify` accept names.
- .gitignore is not tracked (it is in .git/info/exclude). Each worktree has a local copy so results and logs stay out of commits.
- Workers run tests with `PYTHONPATH=src` and the main repo's .venv-arm, so imports resolve to their own branch.
- Commits carry only an `Agent: <name>` trailer (decision of 2026-11-29). No Co-authored-by line.
