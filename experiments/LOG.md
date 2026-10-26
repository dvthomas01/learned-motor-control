# Experiment log

One entry per training or evaluation run, including failed runs. Newest first.

Template:

```
## YYYY-MM-DD  short title
- Commit:
- Config:
- Seeds:
- Question:
- Result:
- Next step:
```

## 2026-10-26  Reward-definition change: r_fail below the variant floor
- Commit: de9d6d8
- Config: configs/rewards.yaml (new), configs/specs.yaml (overshoot floor)
- Seeds: test property check uses np.random.default_rng(0), 20,000 settled episodes plus an all-capped worst case
- Question: Does a diverged or unsettled run always score below every settled run? With the project notes's original fixed r_fail = -2, no: the graded reward reaches -8 (4 terms x v_cap 2), so an unsettled run could outscore a settled run with large violations.
- Change (approved by Dami): r_fail = (reward floor of the active variant) - 1, computed in code from w_i and v_cap. Graded: -8 - 1 = -9. Pass/fail: 0 - 1 = -1. The cliff is intentional. the project notes section 6.2 updated.
- Result: test_every_non_failed_episode_scores_strictly_above_r_fail passes for both variants; the minimum settled reward equals the floor exactly. A real diverged metrics result (inf values) gets r_fail under both variants, with NumPy floating-point errors set to raise.
- Also decided: B3 hand-shaped reward is spec-normalized (the project notes 6.3). B3 weights are PLACEHOLDERs (all 1.0, diverged penalty -10) until its M5 tuning budget on the validation split. The envelope reward keeps fixed defaults (w_i = 1, v_cap = 2) and gets no tuning.
- Next step: Gymnasium env.

## 2026-10-26  Plant input validation (validation-only change)
- Commit: 92f25aa (parent 01043ce)
- Config: configs/plant.yaml (unchanged)
- Seeds: deterministic runs; noise check with np.random.default_rng(1)
- Question: Does adding input checks to `plant.derivatives`, `plant.rk4_step`, and `simulate_step` (J_L, J_m, k_s, N finite and strictly positive) change any physics output? Approved by Dami.
- Result: No. Full suite before (52 passed) and after (79 passed, 27 new rejection tests). SHA-256 fingerprints of the outputs were identical before and after:
  - scipy linear match, compliant: y hash c25c576c6a84c8bf, max error per case 3.01e-10, 1.72e-09, 6.33e-10, 3.79e-08 rad
  - scipy linear match, rigid: y hash b8339db0e1ab9dcb, max error per case 3.3e-15, 1.3e-15, 2.1e-15, 2.0e-15 rad
  - lossless energy (J_L min/nominal/max): hash 1de222165d2aba86, relative drift 3.07e-05, 4.22e-07, 5.38e-08
  - passive energy with losses: hash 3a98bd4695fb71f5, max per-step relative increase 7.5e-30
  - nonlinear batch: y hash 81bd595ea1ea7b94, i_cmd hash 54e01bfe0c41f90f; seeded noise run y hash 1f768a4cbf8340a7
- Next step: M1 metrics.
- Standing rule: if omega_eps changes (real actuator data), rerun the passivity test before anything else.
