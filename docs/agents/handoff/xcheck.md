# Handoff
Updated: 2026-11-29  |  By: claude-code:lead, from xcheck's final report (xcheck overwrites this at its next commit)  |  Branch: pb-xcheck  |  HEAD: e6b34e3

## Done this session
- Independent Part B simulator in tests/part_b/independent_sim_b.py and the comparison in tests/part_b/test_independent_b.py. Harness 54cf048; review fixes and the 500-case result e6b34e3.

## Current state
- Tests: 15 xcheck tests pass (as reported). Part A regression: pass (as reported).
- Pushed: no. Worker branches are never pushed unless the lead says so.
- Uncommitted changes: unknown to the lead; check git status.

## In progress (not finished)
- The certificate comparison is skipped: certificate_ok was still a stub on xcheck's base. It can run once cert's certificate_ok is on part-b.

## Next step (exactly one, concrete)
- Wait for the lead. After cert merges, rebase when told and run the certificate comparison on at least 500 schedules.

## Waiting on Dami
- 500 cases agree 499/500 (99.8%), above the 99% target. The disagreement is case 339 (seed 20261129): the main sim at 10 substeps under-resolves backlash, e_ss 2.7e-3 against a 1.9e-3 limit; it agrees from 40 substeps.
- schedule.transfer_scale matches the old filter only when the measurement increment is zero (strict xfail).
- The main sim's current lag at 10 substeps is first order: early-move y error 0.6% of A, converging as substeps rise (pre-existing Part A behavior).

## Watch out
- The full 500-case run is behind XCHECK_FULL=1; the default test runs a 60-case subset.
