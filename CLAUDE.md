> Every agent (Claude Code or Cursor) must also follow docs/agents/PROTOCOL.md.
# CLAUDE.md: Spec-Conditioned Gain Generator (Thesis Part A)

This file is the working brief for any Claude session or coding agent on this repo. Read it fully before writing code. If anything here conflicts with a request from Dami, ask before acting.

## 1. Who and what

- **Owner:** Dami Thomas, MIT EECS MEng, Mechatronics Research Laboratory (MRL), advisor Prof. Kamal Youcef-Toumi.
- **Thesis:** learned motor control that keeps its performance specifications when the load changes. Learning adjusts a classical PID structure, and a physically grounded check limits what learning may do.
- **This repo is Part A only** (Aim 1 of the research plan): a learned module that, given a requested step response specification and an estimate of the load, outputs the 3 PID gains for a single simulated actuator.
- **Target output:** a simulation-only conference paper, submission spring 2027. Results must be reproducible and comparable across baselines.

## 2. The research question for Part A

Can a learned gain generator, trained with a reward that *is* the engineering specification, meet rise time, settling time, and overshoot targets on loads held out of training more often than hand-shaped RL rewards and classical tuning?

**Hypothesis 1.** Across held-out loads, the spec-envelope-trained generator meets all 3 specifications in a larger share of cases than:
1. the same generator trained with a hand-shaped RL reward,
2. Ziegler and Nichols tuning,
3. a fixed gain table indexed by load,
4. model-based pole placement (B6).

Prior work this improves on: Lagos Suarez et al., arXiv:2605.19166 (2026), which reaches settling time targets for a quadrotor by heuristically adjusting reward weights and termination limits per specification. Our claim is that the reward should be the requirement itself, so new specs need no retuning.

## 3. Scope

**In scope (Part A)**
- One actuator: motor, driver modeled as a torque or current source with saturation, gearbox with friction and compliance, variable load inertia.
- Position step responses under a discrete-time PID loop.
- Fixed gains per episode. The generator picks gains once, before the step.
- Training, baselines, evaluation, figures for the paper.

**Out of scope (later parts, do not build now)**
- Gains that change during motion (state-dependent gains).
- The energy-based stability layer that limits how fast gains change (Aim 2).
- System identification from real hardware data (Aim 2).
- Multi-joint arm, UR5, any hardware (Aim 3).

**Design hook for later:** keep the controller interface so gains *could* be updated every control step later. Do not hard-code "gains fixed for all time" deep inside the simulator.

## 4. System model

All quantities in SI units. Angles are output-side (after the gearbox) unless named `_motor`.

### 4.1 Plant (two-mass model)
- Motor side: rotor inertia `J_m`, torque constant `K_t`, viscous friction `b_m`.
- Gearbox: ratio `N` (motor turns per output turn), efficiency `eta`, Coulomb friction `tau_c` with a smooth approximation (`tanh(omega / omega_eps)`) to keep integration stable, optional backlash (off by default).
- Compliance: torsional spring `k_s` and damper `c_s` between gearbox output and load.
- Load side: load inertia `J_L` (the main thing that varies), viscous friction `b_L`.
- Held load torque, optional and off unless `features.load_torque` is set: a constant `tau_ext` in N·m on the output side, applied from t = 0 together with the step, on the load-side torque sum. Its magnitude is a fraction of the rated output torque `K_t * I_rated * N * eta`, at most `fraction_max` (default 0.3). Without a held load, integral action is unnecessary and the problem reduces to PD tuning. The linear stability radii ignore `tau_ext`. A constant torque does not enter the linear plant.
- Actuation: commanded current `i_cmd`, saturated at `i_max`, so motor torque is `K_t * clip(i_cmd)`. Assume the current loop is much faster than the position loop. A voltage-driven model with `R`, `L`, `K_e` is a stretch option behind a flag.

### 4.2 Parameters (PLACEHOLDERS, replace with real actuator data when available)
The industry partner's actuator data is not available yet. Use these as order-of-magnitude placeholders, keep them all in one config file, and never scatter magic numbers in code.

| Parameter | Placeholder | Notes |
|---|---|---|
| `J_m` | 1e-5 kg·m² | rotor inertia |
| `K_t` | 0.05 N·m/A | |
| `i_max` | 10 A | current limit |
| `N` | 50 | gear ratio |
| `eta` | 0.85 | gearbox efficiency |
| `tau_c` | 0.05 N·m (motor side) | Coulomb friction |
| `k_s` | 2000 N·m/rad (output side) | compliance |
| `J_L` range | 0.005 to 0.5 kg·m² (output side) | log-uniform sampling |
| `b_m` | 1e-5 N·m·s/rad (motor side) | small next to `tau_c`, as in typical small servo motors |
| `b_L` | 1e-2 N·m·s/rad (output side) | light bearing drag, about 0.05 N·m at 5 rad/s |
| `c_s` | 0.5 N·m·s/rad (output side) | compliance-mode damping ratio about 0.04 to 0.09 across the `J_L` range, lightly damped on purpose |
| `omega_eps` | 1.0 rad/s (motor side) | tanh friction smoothing; the config loader requires `dt * (tau_c / omega_eps) / J_m < 1` for RK4 stability |

`b_m`, `b_L`, `c_s`, and `omega_eps` come from rough hand calculations against the other placeholders, not from any datasheet.

Damping by ratio is optional. If `compliance.zeta_s` is set, `c_s` is chosen so the compliance-mode damping ratio at the nominal load equals `zeta_s`:

```
J_eff = J_m_reflected * J_L_nominal / (J_m_reflected + J_L_nominal)
c_s = 2 * zeta_s * sqrt(k_s * J_eff)
```

`J_eff` is the reduced inertia the compliance mode already uses. If the key is absent, `c_s` stays the number in the yaml.

Flag every placeholder in the config with `# PLACEHOLDER`. Ask Dami before changing the ranges.

### 4.3 Simulation
- Controller rate: 1 kHz (configurable). Plant integration: RK4 at 10 kHz substeps.
- Horizon: long enough to judge settling for the slowest allowed spec (default 2 s, configurable).
- Vectorize across a batch of environments with NumPy (or Numba if profiling shows the need). Thousands of step responses per second on a laptop CPU is the target.
- Add optional encoder quantization and measurement noise behind flags, off by default for the first results.

### 4.4 Controller
- Discrete PID on output position error.
- Derivative on measurement (not on error), with a first-order filter (filter coefficient `N_d`, default 20).
- Anti-windup by clamping the integrator when the current saturates.
- Gains are `(K_p, K_i, K_d)`. The learned module outputs them in normalized log space, and the code maps them to physical ranges set in config.
- The load-torque estimate informs gain selection only. The controller has no feedforward term.

## 5. Specifications and metrics

A **spec** is `(T_r_max, T_s_max, OS_max)` plus a step amplitude `A`. Optional steady-state error limit `e_ss_max`, default 1 percent of `A`.

Measured from the simulated step response (implement once in `metrics.py`, unit-test heavily):
- Rise time `t_r`: 10 to 90 percent of `A`.
- Settling time `t_s`: last time the response leaves the ±2 percent band around `A`. If it never settles inside the horizon, `t_s = horizon` and the episode is marked **unsettled**.
- Overshoot `OS`: `(max(y) - A) / A`, floored at 0.
- Steady-state error `e_ss`: mean absolute error over the final 10 percent of the horizon.
- Divergence: any non-finite state or output beyond `10 * A` ends the episode as **diverged**.
- **Linear stability (required to pass, decided 2026-10-27, refined the same day):** two spectral radii of the discrete-time closed-loop linear system at the control rate. The plant has tanh friction, saturation, and backlash removed, and keeps compliance, viscous damping, and `eta`. Discretization is exact zero-order hold over one control period, combined with the discrete PID (derivative filter and integrator). (a) The PD loop, integrator state removed, has `R_PD <= 1 - radius_margin` (`stability.radius_margin` in `configs/plant.yaml`, default `1e-9`, numerical only). (b) The full loop, integrator included, has `R_full < 1` strictly, with `stability.full_radius_tol` (`1e-12`) only for eigensolver noise. A disconnected integrator pole at 1 when `K_i` is exactly 0 is not a failure of (b). A small positive `K_i` puts the integrator pole just below 1 and must not pass or fail depending on `K_p`. An episode passes only if every spec violation is zero **and** both (a) and (b) hold. Unstable gains are a hard failure, the same as diverged or unsettled.

**Spec sampling for training:** sample `T_r_max`, `T_s_max`, `OS_max`, `A` from configured ranges, and reject combinations that are physically impossible (for example `T_s_max < T_r_max`). Record the ranges in config.

Optional step-amplitude cap, `specs.yaml` key `amplitude.task_cap`. When it is set to a positive number, `A_hi = min(derived, task_cap)` and `A_lo` is unchanged. The value to enable is pi rad, so `A_max = min(derived, pi)`. Absent or null leaves the derived `A_hi`. Do not set the default specs file to pi; that would change the Sumitomo-derived ranges.

## 6. Learning setup

### 6.1 Formulation
Each episode is **one decision**: observe context, output gains, simulate one step response, receive one reward. This is a contextual bandit. Use PPO from Stable-Baselines3 with single-step episodes as the default. Keep the training loop simple enough to swap the learner later.

**Context (observation)**, normalized:
- spec: `T_r_max, T_s_max, OS_max, A`
- load estimate: `J_L_hat = J_L * (1 + noise)`, noise default 0 for first results, then a sensitivity sweep (5 to 20 percent)
- external-torque estimate, only when load torque is on: `tau_ext_hat` (N·m, output side), mapped linearly onto [-1, 1] by `tau_max = fraction_max * rated output torque`. The torque is signed. Noise matches the load estimate: `tau_hat = tau_ext * max(1 + torque_noise_std * z, 1e-3)`, and `torque_noise_std` defaults to 0. Each episode draws a fraction uniform in `[0, fraction_max]`, a random sign, and sets `tau_ext` to that times rated output torque at t = 0. When load torque is off, the observation stays shape `(5,)` and this element is absent.
- optional (stretch, flag): motor parameters for a family of motors, for the "motor-conditioned" version

**Action:** 3 numbers in [-1, 1] mapped to log-scaled `(K_p, K_i, K_d)` ranges.

### 6.2 The spec-envelope reward (the main contribution)
Let measured `m = (t_r, t_s, OS, e_ss)` and targets `T`. Define normalized violations:
- `v_r = max(0, (t_r - T_r_max) / T_r_max)`
- `v_s = max(0, (t_s - T_s_max) / T_s_max)`
- `v_os = max(0, (OS - OS_max) / max(OS_max, 0.01))`
- `v_ss = max(0, (e_ss - e_ss_max) / e_ss_max)`

Two versions, both implemented, selected by config:
1. **Pass or fail:** `r = 1` if all `v = 0`, else `0`.
2. **Graded (fallback if pass or fail is too sparse to learn from):** `r = 1[pass] - sum_i w_i * min(v_i, v_cap)`, default `w_i = 1`, `v_cap = 2`.

Both give diverged, unsettled, or frictionless-linear-unstable episodes `r_fail = (reward floor of the active variant) - 1`, computed in code from `w_i` and `v_cap`, never set as a constant. The graded floor for a failing episode is `0 - sum_i w_i * v_cap = -8` with the defaults, so `r_fail = -9`. The pass or fail floor is 0, so `r_fail = -1`. Every settled, stable, non-diverged episode therefore scores strictly above `r_fail`. The cliff is intentional: a response that never settles, or a loop that is unstable without friction, is the one result you cannot ship. The reward checks the `diverged`, `unsettled`, and `stable` flags first and returns `r_fail` before computing any violation. There is no graded stability term. (Stability added 2026-10-27, citing study commit d454e8c. Earlier 2026-10-26: `r_fail` changed from a fixed `-2`.)

Do not add other shaping terms to these rewards. Keeping the reward equal to the requirement is the whole point. The envelope reward uses fixed defaults (`w_i = 1`, `v_cap = 2`) with no tuning.

### 6.3 Hand-shaped reward (comparison, same policy and action space)
A dense, hand-weighted reward in the style of prior RL work, for example a weighted sum of integrated absolute error, an overshoot penalty, and a time-to-band term, with weights picked by hand on the nominal load. Only the reward differs from 6.2, so the comparison isolates the effect of the reward. Document the chosen weights and how they were picked.

Decided 2026-10-26: B3 is **spec-normalized**, since the policy sees the spec and prior work (Lagos Suarez et al.) adjusts its reward per spec:
`r = -(w_iae * IAE / (|A| T_r_max) + w_os * OS / max(OS_max, 0.01) + w_ts * t_s / T_s_max)`, with a fixed penalty for diverged **or frictionless-linear-unstable** runs. It must stay a proxy, not drift into the envelope reward: it keeps a dense IAE term that is not a spec, it has no hinge at the target (it keeps rewarding improvement past the spec), and its weights are hand-picked on the nominal load. B3 gets a small fixed tuning budget (a handful of weight settings) on the validation split only. Log every setting tried and how the final one was picked. A spec-ignoring version is not part of Hypothesis 1 (possible appendix ablation).

## 7. Baselines

| ID | Method | How it gets gains |
|---|---|---|
| B1 | Ziegler and Nichols | Closed-loop ultimate gain method on the **nominal** load, found in simulation by raising `K_p` until sustained oscillation. Same gains for every test case. Report `R`; a case only counts as a pass if the ZN gains are also linearly stable. |
| B2 | Fixed gain table | When load torque is off, split the training load range into bins (10 log-spaced; selected from `n_bins_candidates` `[5, 7, 10]` as the smallest count where every bin passes at its training-region loads). When load torque is on, the schedule is two-dimensional (Dami 2026-11-01): 10 log-spaced inertia bins, and uniform torque bins on the fraction range `[-fraction_max, fraction_max]`. Torque-bin count, declared before the search: try 3, then 5, then 7. Use the smallest count where every cell passes all of its oracle-feasible tuning points. If none qualify, use 7 and report the failing cells. Each cell is tuned worst-case over its inertia tuning loads (lower edge, geometric center, and upper edge; if the inertia bin overlaps a held-out interval, drop the center and use both interval endpoints) crossed with that cell's three torque points (lower edge, center, upper edge). At test time, look up the cell from `J_L_hat` and `tau_ext_hat`, the same information the learned generator gets. Reference spec: A = 0.57 rad and OS_max = 0.13. T_r_max steps up from 0.09 s by ×1.05, with T_s_max = max(0.4, 2·T_r_max), plus one margin step. A tuning point counts only if the oracle can meet that spec there. Points that never do are excluded and logged, with their count and location. A cell whose points are all excluded gets the oracle's best-margin gains, worst case over those points. The 1D search, which forced one gain set per inertia bin to hold fractions `{-fraction_max, 0, +fraction_max}`, is kept in `experiments/results/sumitomo_final/b2_1d_search_trace.txt`. It does not produce a table: enough integral action to hold a torque in the direction of the step overshoots at heavy loads. |
| B3 | Hand-shaped RL | Section 6.3. |
| B4 | Per-case oracle | CMA-ES (or similar black-box optimizer) on the **true** load and spec for each test case. An upper bound, not a fair competitor. `oracle_feasible` means some gains in range meet the specs **and** are frictionless-linear-stable. Passing candidates keep the margin objective `1 + min(min_i margin_i, m_cap)`. Unstable candidates (oracle/B2 search only) score `r_fail - min(R - 1, 1)` so CMA-ES can climb toward the unit circle; B2 uses the worst load's score. Optional `tau_ext` (N·m, output side) is aligned with the loads. None means zero torque and does not change the default-tagging random-number order. Linear stability ignores it. RL rewards stay a flat `r_fail` for unstable gains. |
| B5 | Amortized oracle | A network trained by supervised regression to predict B4's gains from the context. Oracle labels for B5 come from training-distribution samples only (same training-region rule as B2). This tests whether RL is needed at all. Report honestly either way. |
| B6 | Pole placement | Classical, spec-aware, no training (Dami 2026-11-03, before any test evaluation). Rigid-body model: `J_tot = J_L_hat + J_m N^2`, output torque per amp `kT = K_t N eta`. Viscous terms are ignored. From the spec, `zeta = -ln(OS_max) / sqrt(pi^2 + ln(OS_max)^2)` and `omega = m * max(1.8 / T_r_max, 4 / (zeta T_s_max))`. Closed-loop poles `(s^2 + 2 zeta omega s + omega^2)(s + alpha omega)` give `K_d = J_tot (2 zeta + alpha) omega / kT`, `K_p = J_tot (1 + 2 zeta alpha) omega^2 / kT`, `K_i = J_tot alpha omega^3 / kT`. Clip to the gain ranges and report how often clipping happens. It does not use `tau_ext_hat`: a constant load does not move the linear poles. Tuning budget, declared before any score: `alpha` in {2, 4, 8} times margin `m` in {1.0, 1.2, 1.5}. Score all 9 on oracle-feasible validation success, log every score, and keep the best. A tie keeps the earliest setting, alpha then margin. A second round was declared before it was scored, because that winner sat on the margin boundary: alpha fixed at 4, margin in {1.5, 2.0, 3.0}, and zeta computed from `c * OS_max` with `c` in {1.0, 0.5, 0.25}. Keep the better of the two rounds. On the primary plant the second round won (alpha 4, margin 2, c 0.25). |

## 8. Evaluation protocol

- **Splits, fixed and seeded, saved to disk** (`configs/eval.yaml`, `experiments/splits/`):
  - train / validation / in-distribution test: training load range with held-out interior intervals removed, and the held-out spec box excluded
  - **held-out interior loads:** `[0.0135, 0.0186]` (inside 10-bin table bin 2) and `[0.0849, 0.117]` (inside bin 6). Re-centered from `[0.016, 0.025]` and `[0.10, 0.158]` after `n_bins` became 10
  - **extrapolation loads:** log-uniform on `[0.002, 0.005)` and `(0.5, 1.0]`
  - held-out specs: the box `T_r_max ∈ [0.05, 0.08]` s and `OS_max ∈ [0.05, 0.10]` (AND). The B2 reference spec sits outside it
  - sizes and seeds: validation 1000 (seed 101), in-distribution test 1000 (102), held-out interior 1000 (103), extrapolation 500 below (104) and 500 above (105), held-out specs 1000 (106)
  - `oracle_feasible` is tagged in sidecar files under `experiments/results/oracle_tags/`; the saved split npz files are not modified
  - **Tagging protocol** (`scripts/tag_oracle_protocol.py`): the default oracle budget on every case. Every case that budget calls infeasible is searched again with population 32, 100 generations, and 5 restarts, plus extra restarts warm-started from B1, B2, the rigid-body rule, and B6. Warm starts never come from learned outputs. The default-budget pass does not use warm starts.
  - When load torque is on, each split stores one `tau_ext` (N·m, output side) per case. When it is off, the npz keys are unchanged. Do not regenerate the committed splits to add the column.
- **Never tune anything on the held-out or extrapolation sets.** Every baseline's tuning and search loads come from the training region only. For a B2 bin that overlaps a held-out interval, replace the geometric center with the two interval endpoints. B5's oracle labels later use training-distribution samples only. Use a separate validation split for early stopping and hyperparameters. The B2 50-load grid and near-reference check also use training loads only.
- **Primary metric:** success rate, the fraction of test cases where all specs are met and the gains are frictionless-linear-stable.
- **B2 envelope (declared 2026-11-03):** in every validation report, and later in every test report, also give each method's success on the cases whose spec is at least as loose as the B2 reference: `T_r_max >= 0.370` s, `T_s_max >= 0.40` s, `OS_max >= 0.13`. Report the subset size. The same subset is used for every method. Model selection does not use this number.
- **Secondary metrics:** per-spec violation distributions, divergence and unsettled rates, current saturation time, and control effort.
- **Seeds:** at least 5 training seeds per learned method (Dami's prior work used 8). Report the mean and a 95 percent bootstrap confidence interval.
- **Figures the paper will need:** success rate vs load (with the held-out regions shaded), the per-spec violation breakdown, example step responses at easy, medium, and hard loads, sensitivity to load estimate noise, and learning curves for pass or fail vs graded reward.

### M6 test evaluation (declared 2026-11-04, before any test score)

The freeze is git tag `benchmark-v2-freeze`. M6 runs once. No checkpoint, setting, threshold, or metric changes after a test result is seen. If a bug shows up, stop, report it, and do not rerun until the fix is approved. Every M6 script refuses a dirty worktree.

**Primary methods.** B1, the 2D B2 schedule, and final B6 (alpha 4, margin 2, c = 0.25). B3, B5 on the 20,000-label checkpoints, pass/fail, and graded, each with seeds 0–4, using the validation-best checkpoint already saved. The oracle's saved gains are a reference row, not a competitor.

**Splits.** In-distribution test, held-out interior loads, extrapolation low, extrapolation high, held-out specs. No other split.

**Metrics, each split and method.** Success on all cases and on oracle-feasible cases. The primary metric is the oracle-feasible success. Envelope-subset success, with the subset size. Learned methods report every seed, the median, and the seed range. A 95 percent bootstrap interval resamples cases 1,000 times with seed 401 and, for a learned method, takes the median across seeds inside each resample. Also report the divergence rate, the unsettled rate, and, among runs that did not diverge, the fraction that miss rise, settling, overshoot, steady-state error, or linear stability. Count the cases any method passes while the tag says infeasible.

**Paired comparisons,** oracle-feasible cases, each split. Use the median-performing seed of each learned method, the middle seed after sorting by feasible success and then by seed index. Compare graded with B3, graded with B2, and graded with B5. Report the difference in success with a paired bootstrap 95 percent interval (same 1,000 resamples and seed 401) and the counts of cases where only one of the two passes.

**Integral diagnostic** on every test split, for graded and B3. K_i distribution, and the share of passes kept when K_i is forced to the gain floor, by load band and by load-torque size.

**Load-estimate noise,** in-distribution test only, evaluation only, no retraining. Multiplicative noise on `J_L_hat` and `tau_ext_hat` at 0, 5, 10, and 20 percent, seed 301. The ratio is `max(1 + std * z, 1e-3)`, the same rule as training, and std 0 does not draw. One draw is shared by every method that uses the estimates: graded, pass/fail, B3, B5, B2, and B6. The plant still runs at the true load and the true torque.

**Example responses,** chosen before looking at any method's test score, from the in-distribution test. Aiding means `tau_ext` has the same sign as the step. Within aiding cases and within opposing cases, easy, medium, and hard are the cases closest to the 90th, 50th, and 10th percentile of `T_r_max`. A tie keeps the lowest index. All methods go on the same axes, with the spec's overshoot limit and settling band shaded.

**Figures.** Success against load inertia, with the held-out intervals and the extrapolation regions shaded. The per-spec violation breakdown. The six example responses. Success against estimate noise. Validation learning curves for graded, pass/fail, and B3 on one plot.

**Replication,** after the primary M6 report, and only when the machine is free. Train replication M4, both envelope variants, seeds 0–4, the same protocol as the primary run. Score B6 at alpha 4, margin 2, c = 0.25, with no new search. Then run M6 for B1, B2, B6, pass/fail, and graded, plus the oracle reference row. No B3, no B5, and no noise sweep.

## 9. Repo layout

```
.
├── CLAUDE.md
├── README.md                 # how to install, run, reproduce figures
├── pyproject.toml
├── configs/
│   ├── plant.yaml            # all physical parameters (PLACEHOLDERs flagged)
│   ├── specs.yaml            # spec sampling ranges
│   ├── train_ppo.yaml
│   └── eval.yaml
├── src/gaingen/
│   ├── plant.py              # two-mass actuator dynamics, vectorized
│   ├── controller.py         # discrete PID with filter and anti-windup
│   ├── sim.py                # batch step-response simulation
│   ├── metrics.py            # t_r, t_s, OS, e_ss, diverged, unsettled
│   ├── specs.py              # spec sampling and feasibility checks
│   ├── rewards.py            # pass/fail, graded, hand-shaped
│   ├── env.py                # Gymnasium contextual bandit env
│   ├── baselines/            # zn.py, gain_table.py, oracle.py, amortized.py
│   ├── splits.py             # seeded eval splits; training sampling excludes held-out regions
│   ├── train.py
│   └── evaluate.py
├── tests/                    # pytest, physics and metric checks first
├── experiments/
│   └── LOG.md                # one entry per run, see section 11
└── figures/
```

## 10. Build order (milestones)

Do these in order. Do not start training before M2 passes its tests.

- **M0 Plant and sim.** Implement `plant.py`, `controller.py`, `sim.py`. Tests:
  - With friction, compliance, and saturation off, the closed-loop step response matches `scipy.signal` for the equivalent linear system within tolerance.
  - Energy check: with no input and no damping, total energy stays constant within integration error.
  - Batch and single-env results are identical.
- **M1 Metrics.** Implement `metrics.py` with tests on analytic second-order responses with known rise time, settling time, and overshoot.
- **M2 Specs, rewards, env.** Implement and test the feasibility checks, all reward variants, and the Gymnasium env (`check_env` must pass).
- **M3 Baselines B1, B2, B4.** These also sanity-check that the specs are reachable at all.
- **M4 Learned generator.** Train both envelope variants (pass/fail and graded). Each gets seeds 0 to 4, the same seeds for both, so the comparison is paired. Same PPO hyperparameters, episode budget, and validation protocol for both. Headline rule, fixed 2026-10-27 before the first run and applied unchanged to later budgets: the variant with the higher median best-validation success across its 5 seeds becomes “our method” for Hypothesis 1, and the other is reported as an ablation. Report success on all validation cases and on oracle-feasible validation cases; model selection uses the oracle-feasible number. Save the best-validation checkpoint and the final checkpoint for every seed. Do not evaluate on any test split until M6.
  - First budget (`configs/train_m4.yaml`): `n_envs=64`, `n_steps=8`, rollout 512, 250,000 episodes/seed, eval every 10,000. Both variants were still climbing at 250k, so that result is provisional.
  - Raised budget (`configs/train_m4_3m.yaml`): 3,000,000 episodes/seed, eval every 50,000. Stop a seed after 600,000 episodes with no new validation high, never before 1,000,000.
  - Exploration rule, fixed 2026-10-27 before any 3M run: if the 250k diagnostics show more than half of actions clipped at a bound during the first 50,000 episodes, set `log_std_init = -1` for every PPO-trained method (both envelope variants and B3 later). Otherwise keep the SB3 default. No other hyperparameter changes.
- **M5 Comparisons B3 and B5.**
- **M6 Evaluation and figures.** Full protocol from section 8. Load learned checkpoints from `experiments/results/m4_3m/MANIFEST.csv` and verify SHA-256 before evaluating (`gaingen.checkpoints.verify_and_path`).
- **Stretch:** load estimate noise sweep, voltage-driven motor model, motor-family conditioning.

## 11. How to work in this repo

**Splitting work between agents.** These modules have clear interfaces and can be built in parallel once M0 is done:
- Agent A: `metrics.py` and its tests
- Agent B: `specs.py`, `rewards.py`, `env.py`
- Agent C: baselines B1, B2, B4
- Agent D: training and evaluation scripts

Each agent owns its files and writes tests for them. Changes to `plant.py`, `metrics.py`, or the reward definitions need Dami's approval, because they change every result.

**Experiment log.** Every training or evaluation run gets an entry in `experiments/LOG.md` with the date, git commit, config file, seeds, the question it answers, the result, and the next step. Failed runs are logged too.

**Conventions**
- Python 3.11, NumPy, SciPy, Gymnasium, Stable-Baselines3, PyTorch, pytest. Add dependencies only when needed and record them in `pyproject.toml`.
- Every config and every random draw is seeded. Test splits are generated once and saved.
- Type hints and short docstrings that state units.
- No result goes in a figure unless the script that made it is committed.
- Log training to TensorBoard. Write final numbers to CSV in `experiments/results/`.

**Ask Dami before:**
- changing plant parameter ranges or spec ranges
- changing reward definitions or adding shaping terms
- touching the test splits
- any decision that would change what Hypothesis 1 compares

## 12. Open questions (to confirm with Dami, Kamal, or Abhishek)

1. Real actuator parameters from the industry partner, including `b_m`, `b_L`, `c_s`, and `omega_eps`. Until they arrive, use the placeholders in 4.2.
2. Final load inertia and spec ranges.
3. Control rate and horizon used on the real hardware later.
4. Target conference and its exact deadline in spring 2027.
5. Is motor-family conditioning part of the paper, or a stretch goal?
6. Stiction. Coulomb friction is smoothed with tanh, so the model has no true stiction and small steady errors can creep to zero. This goes in the paper's limitations list. The tanh plant stays the default: changing it would invalidate the oracle results, the feasibility tags, and the B2 search; true stick-slip is discontinuous and would break the integration-stiffness reasoning and the energy and passivity tests; and friction realism belongs to Aim 2. After M6, Dami decides whether to add a stiction plant behind a flag as an evaluation-only robustness check, run on finished policies and baselines and never trained on.
7. Feedforward. The load-torque estimate informs gain selection only. The controller has no feedforward term. A real servo with a torque estimate would often add feedforward. That's out of scope for Part A, because the paper studies PID gain selection, and it's listed as future work.

## Future work

The benchmark is frozen (2026-11-04, HEAD `cb56bc3`, dirty worktree). Plant, spec, baseline, tagging, and split definitions change only to fix a bug. New ideas go here and are not implemented in the frozen comparison.

- Pole placement on the discrete PID, including the derivative filter. With `N_d = 20` the real design pole moves. The reported B6 is the second-round setting (alpha 4, margin 2, c 0.25), not a filter-aware redesign.
- A rise-time coefficient chosen so the PID's 10–90% rise, zero included, matches the spec. The reported compensation is the declared factor `c` on `OS_max`.
- Feedforward from the load-torque estimate. See open question 7.
- Stiction as an evaluation-only check after M6. See open question 6.

## 13. First task for a new session

1. Read this file.
2. Propose the M0 plan as a short checklist and wait for Dami's go-ahead.
3. Build M0 with its tests, run them, and report the results before moving on.

@CLAUDE.thesis-workflow.md
