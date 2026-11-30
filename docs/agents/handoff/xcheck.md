# Handoff
Updated: 2026-11-29 23:10  |  By: claude-code:xcheck  |  Branch: pb-xcheck  |  HEAD: the commit that adds this file (parent 170eb9b, base part-b b8fd633)

## Done this session
- Rebased pb-xcheck onto part-b b8fd633 (the lead's B1 fix).
- Section 4.1 bumpless rule written from the brief text into tests/part_b/independent_sim_b.py (`bumpless`, rate form: D = -K_d v with v the old filter's rate, D' = -K_d' v, or 0 when K_d = 0, and the integrator takes (K_p - K_p') e + (D - D')).
- The transfer_scale strict xfail is now a plain test: main's bumpless_switch, then the new-gain PID step, equals the old gains' command and my command, integrator and derivative output with a moving measurement.
- New test for a switch from K_d = 0.
- Lead decision (c): the 500-case comparison runs by default with the 99% assert unchanged. The 60-case subset is a smoke test with only its median-error assert. XCHECK_FULL is gone.

## Current state
- Tests: full suite 558 pass, 1 skip (certificate placeholder). xcheck file 12 pass, 1 skip, about 30 s. Part A regression: pass.
- 500 cases, seed 20261129: agreement 497/500 = 99.4%. Pass rate 42.4% independent, 41.8% main. Median relative error 9.3e-5 of A, p99 0.24, max 2.2 (failing or unstable cases), median per-case max 0.0039, p95 per-case max 0.21.
- 60-case subset: 58/60. Cases 52 (split 784) and 59 (split 922) are backlash at 10 substeps; main matches me at 40 and 160 substeps.
- Pushed: no. Worker branches are pushed only when the lead says so.
- Uncommitted changes: none.
- CodeRabbit review on this change was not run: free CLI rate limit (41 minutes) at 23:05.

## In progress (not finished)
- The certificate comparison is still a skip: certificate_ok is the interfaces stub on part-b.

## Next step (exactly one, concrete)
- Wait for the lead. After cert merges, rebase when told and compare certificate decisions on 500 schedules. If the lead's substep study changes Part B's substep default, rerun the 500 cases once.

## Waiting on Dami
- Findings in the 500 cases, reported to the lead:
  - Case 339 (split 658, impact during the move, randomized, backlash 1.6 arcmin): main fails settle and e_ss at 10 substeps, matches me from 40. Backlash under-resolved at 10 substeps.
  - Case 382 (split 749, torque step during the move, nominal plant): main fails settle at 10 and 40 substeps, matches me from 160. Same cause.
  - Case 123 (split 240, impact while holding, randomized, kpkd_ramp): main fails the hold peak at every substep count (0.0515 vs limit 0.05; mine 0.0499). Main applies the impact on the 1 ms grid: sampled 15.4 ms, applied 16 ms. My sim with the pulse snapped that way gives 0.0515. The lead is reporting it to Dami as a possible main-code issue. My sim is not changed to match.
- The main sim's current lag at 10 substeps is first order: early-move y error about 0.6% of A, shrinking with substeps (pre-existing Part A behavior).

## Watch out
- The lead owns the substep question. Don't run the comparison at other substep counts to make cases agree.
- Agreement on 60 cases is not a gate: one disagreement is already below 99%.
