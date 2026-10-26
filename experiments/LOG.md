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
