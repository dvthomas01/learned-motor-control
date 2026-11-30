> Every agent (Claude Code or Cursor) must also follow docs/agents/PROTOCOL.md.
# CLAUDE_PART_B.md: Certified gain adaptation (Thesis Part B, Aim 2)

This is the working brief for every coding agent on Part B. Read it fully before writing code. Save it in the repo root as `CLAUDE_PART_B.md` on the `part-b` branch, and keep the decision log at the end up to date. If anything here conflicts with a request from Dami, ask before acting.

Part A's brief (`CLAUDE.md`) still applies for everything Part B reuses: the plant, the PID controller, the metrics, the stability check, the reward conventions, the evaluation protocol, and the working rules. Part B adds to it. It never weakens it.

---

## 1. Where we are

**Part A is finished and frozen** at tag `part-a-results`. It showed that a small network choosing PID gains **once, before the move**, trained with a reward equal to the spec envelope, beats a corrected and tuned hand-shaped reward by 4 to 8 points on unseen loads and specs, and beats every classical method by much more.

**Part A's weaknesses, which Part B exists to address:**
1. The gains are fixed for the whole move, so nothing can react to what happens during it. Heavy loads beyond the training range stay hard (about 71% success, with large seed-to-seed spread).
2. The world in Part A never changes mid-move. Real joints pick up payloads, get bumped, and hit things.
3. The load-torque estimate only picks gains. There is no feedforward.
4. Stability is only guaranteed for **fixed** gains. If gains change during the move, Part A's check says nothing. A loop can be stable at every individual gain setting and still blow up when you switch between them.

**Part B in one sentence:** let a learned policy adjust the PID gains during the motion, react to disturbances it never trained on, and pass every gain change through a stability layer, based on the mechanism's physical energy, so the adaptation can never destabilize the loop.

---

## 2. Research question and hypotheses

**Research question.** Can a policy that updates PID gains during the motion, filtered by an energy-based stability layer, keep the step-response specifications under mid-motion disturbances and dynamics it never trained on more often than the best fixed-gain generator, while never leaving the certified set?

**Hypothesis 2a (performance).** On held-out disturbance splits, the certified adaptive policy passes more oracle-feasible cases than the best fixed-gain generator trained on the same distribution (baseline B-fixed, section 7).

**Hypothesis 2b (safety).** The certified adaptive policy has zero certificate violations on every split, including stress splits. The same policy without the layer (B-unc) violates the certificate and shows instability events (divergence, limit cycles, energy growth) on some cases, most often under held-out disturbances and the stress plant.

**Hypothesis 2c (cost of safety).** The certified policy keeps most of the success-rate improvement that the unconstrained policy achieves over B-fixed.

The paper's contribution: **learned gain adaptation that stays checkable by an engineer.** The policy decides what to change, and physics bounds how fast it may change.

---

## 3. Scope

**In scope**
- The same single actuator as Part A's primary config (`configs/plant_sumitomo_final.yaml`), plus Part A's replication config for a smaller replication study.
- Position step responses with disturbances during the move or while holding.
- Gains that change during the motion, at a fixed decision rate.
- An energy-based (or approved alternative) certificate and a projection layer.
- Domain randomization over plant parameters, and held-out dynamics shifts at test time.
- Load-torque feedforward from the initial estimate, shared by every method (section 4.4).
- Training, baselines, evaluation, figures for a simulation paper.

**Out of scope (do not build)**
- Hardware, the UR5, multiple joints (that's Part C, Aim 3).
- System identification from real data. Keep a clean hook: all plant parameters come from config, so partner data becomes a config change.
- Trajectory planning or reference shaping. The reference stays a step.
- Changing anything in Part A's frozen results.

---

## 4. System model changes

All quantities in SI units. Angles are output-side unless named `_motor`. Every new parameter lives in config and is marked `# PLACEHOLDER` until confirmed.

### 4.1 Gains that change during the motion
- The controller accepts a gain schedule: gains per control step, shape `(batch, steps, 3)`, or gains updated every `decision_period` control steps and held in between.
- **Default decision period: 20 control steps (20 ms, 50 Hz).** PID still runs at 1 kHz, and the physics still runs at 10 substeps per control step.
- **Bumpless updates are required.** The integrator already accumulates `K_i * dt * e`, so a K_i change shouldn't jump the output. Confirm it. The derivative filter's time constant depends on `K_d / K_p`. Check whether changing either one makes the derivative output jump, and fix it if so. Both need tests.
- **Bumpless means (Dami, 2026-11-29):** the commanded current is continuous across a gain change for any controller and plant state, including a moving measurement. The switching rule, applied on the switch sample k before the PID step with the new gains (`gaingen.adaptive.schedule.bumpless_switch`), with e = r - y_k, dy = y_k - y_{k-1}, the old gains (K_p, K_d) and new gains (K_p', K_d'), and the filter time constants Tf = K_d / (K_p N_d) and Tf' = K_d' / (K_p' N_d):
  1. The old gains' derivative output on this sample: D = (Tf D_state - K_d dy) / (Tf + dt).
  2. The new derivative output keeps the filtered rate: D' = (K_d' / K_d) D, or D' = 0 when K_d = 0.
  3. The derivative state is re-encoded so the new filter produces D': D_state' = (D' (Tf' + dt) + K_d' dy) / Tf', or 0 when K_d' = 0.
  4. The integrator absorbs the rest of the jump: I' = I + (K_p - K_p') e + (D - D').
  Then K_p' e + I' + D' = K_p e + I + D, so the command on the switch sample is exactly what the old gains would have produced. A K_i change alone needs no adjustment, because K_i only enters the integrator update after the command. The rule is the identity when K_p and K_d don't change. The integrator adjustment in step 4 is part of the closed-loop dynamics the certificate (section 6) must analyze.
- The fixed-gain path must stay **bit-identical** to Part A. Test it.

### 4.2 Disturbance events
Sampled per episode, each behind a config flag, off by default:

| Event | Definition | Training range (PLACEHOLDER) |
|---|---|---|
| Load-torque step | A constant torque switches on at time `t_d`, added to any existing load torque | magnitude fraction in [-0.3, 0.3] of rated output torque |
| Payload change | Load inertia steps at `t_d` by a factor, conserving angular momentum: `J_L omega_L` with compliance on (motor state unchanged), `(J_L + J_m N^2) omega_L` with compliance off (and `omega_m = N omega_L` kept) | factor in [0.5, 2.0] |
| Impact | Torque pulse on the load | duration 5 to 20 ms, magnitude up to 1.0 x rated output torque |

**Timing:** `t_d` is sampled either **during the move** (uniform in [0.05 s, `T_s_max`]) or **while holding** (uniform in [`T_s_max`, horizon minus 0.6 s]), with equal probability.

**The policy is never told that a disturbance happened.** It has no estimate update and no flag. It must infer the disturbance from the measured motion. That is the general and harder case.

Each episode has at most one disturbance event in training, plus "no event" with probability 0.2.

### 4.3 Plant randomization (dynamics it never trained on)
Training randomizes these per episode, around the primary config's nominal values (all PLACEHOLDER):

| Parameter | Training range |
|---|---|
| Coulomb friction `tau_c` | x [0.5, 2.0] |
| Gearbox damping ratio `zeta_s` | [0.02, 0.05] |
| Gearbox stiffness `k_s` | x [0.7, 1.3] |
| Backlash | [0, 2] arcmin |
| Current-loop bandwidth | x [0.5, 2.0] |

Held-out dynamics (test only) go **outside** these ranges (section 8). The policy observes none of these parameters.

### 4.4 Feedforward (fixes Part A limitation 3)
Every method in Part B, baselines included, uses the same load-torque feedforward from the **initial** load-torque estimate:

`i_ff = tau_ext_hat / (K_t * N * eta)`

It is added to the PID output before the current clip. It doesn't know about mid-move disturbances, so integral action and adaptation still matter. A test must show that with an exact estimate and no disturbance, the steady holding current comes from feedforward and the integrator settles near zero.

**Ablation:** feedforward off (section 10).

### 4.5 Unchanged from Part A
Plant equations, current limit and lag, voltage limit, backlash model, friction smoothing, metrics code, the frictionless linear stability check, splits machinery, tagging machinery, the dirty-tree guard.

---

## 5. Specs, pass definition, and metrics

### 5.1 Pass definition (default; changes need Dami's approval)
An episode **passes** only if all of these hold:
1. **No event, or an event during the move:** the original Part A spec envelope (rise time, settling time, overshoot, steady-state error) is met on the whole response.
2. **Event while holding:** the original specs are met before the event. After it:
   - peak deviation from the target stays at or below `d_max = 0.05 * A`
   - the response returns inside the ±2% band within `T_rec_max = T_s_max` of the event, and stays there
   - final steady-state error is within the Part A limit
3. **No divergence**, and the response is not unsettled.
4. **Every gain set actually used passes Part A's frozen frictionless stability check.** This is the per-segment analog of Part A's rule.

**The certificate is not part of the pass definition.** It is reported as a separate safety metric (section 5.3). Otherwise the safety comparison between certified and unconstrained policies would be decided by definition instead of by behavior.

### 5.2 Performance metrics
- **Primary:** success rate on oracle-feasible cases, per split.
- Success on all cases.
- Envelope-violation breakdown: rise, settle, overshoot, steady-state, recovery time, peak deviation, stability, diverged, unsettled.
- Recovery time and peak deviation distributions for holding events.
- Divergence and unsettled rates.

### 5.3 Safety metrics
- **Certificate violation rate:** the fraction of episodes, and of decision steps, where the applied gain change breaks the certificate. Computed for every method, including those without the layer.
- **Instability events:** divergence; limit cycles (oscillation in the last 0.5 s with amplitude above the 2% band); energy growth (the certificate's energy function increasing by more than tolerance over any window with no external input).
- **Intervention rate** (certified methods only): the fraction of decision steps where the projection changed the proposed gains, and the mean size of the change in log-gain units. A rate near 100% means the policy learned the wrong thing.
- All of the above on the **stress splits** (section 8).

### 5.4 Cost and practicality metrics
- Inference time per decision (policy plus projection), batch 1, CPU.
- Simulator calls per method, including tuning and oracle labels.
- Gain trajectories (plotted for example cases).

---

## 6. The certificate and projection layer

This is the main scientific decision in Part B. **It must be derived, tested, and approved before any RL training.**

### 6.1 Requirements
The certificate must:
1. Be stated as a condition on the current gains and the proposed next gains (and the measured state, if needed), checkable once per decision step.
2. Reduce to Part A's frozen stability check when gains are constant.
3. Come with a written derivation in `docs/part_b_certificate.md`, with every assumption stated.
4. Be verified numerically on the full nonlinear plant (section 6.4).
5. Be fast: projection for a batch of 64 in under 1 ms on CPU.

### 6.2 The known complications
The derivation must address each of these explicitly:
- **Non-collocated feedback.** Part A measures position at the output, across the compliant gearbox. Energy-based passivity arguments, such as Kronander and Billard (2016, IEEE Transactions on Robotics, "Stability considerations for variable impedance control"), apply cleanly to collocated control. Across a compliance they may not hold directly.
- **The integral term.** Integrator state needs handling in any energy argument.
- **Discrete-time updates** at the decision rate, and the 1 kHz discrete PID.
- **Current saturation and friction.** Friction dissipates energy, which helps. Check whether saturation can only reduce injected energy.
- **Feedforward.** Constant feedforward shifts the equilibrium. The energy function must be written about the correct equilibrium.

### 6.3 Candidate approaches (evaluate all three, recommend one, wait for approval)
1. **Motor-side feedback (collocated).** The energy argument applies more directly. This changes the controller structure, so B-fixed and P0 would also have to use it. That is acceptable, but it needs approval.
2. **Rigid-body energy certificate with a verified margin.** Treat the gearbox as rigid within the control bandwidth, since the Sumitomo gearbox's resonance sits well above it, and verify numerically that the margin holds across the randomization ranges and the held-out dynamics.
3. **Frozen-time plus slow-variation bound (Desoer-type).** Every frozen gain set must be stable with a margin (Part A's spectral radius code), and the change per decision step must be small enough relative to that margin. More general, possibly more conservative, and it isn't energy-based.

**K_i proposal.** Either include the integrator in the energy function with explicit conditions, or hold K_i fixed after the first decision and let only K_p and K_d vary. State which, and why.

### 6.4 Projection operator and numerical checks (as tests)
- **Projection:** given current gains and a proposed update, return the closest gains in log-gain space that satisfy the certificate. Vectorized. Unit tests:
  - the output always satisfies the certificate
  - it is idempotent (projecting twice equals projecting once)
  - a proposal that already satisfies it passes through unchanged
  - it is the minimal change, within tolerance, compared against a brute-force search on small cases
- **Certified schedules are safe:** over at least 1,000 random gain schedules that satisfy the certificate, on the full nonlinear plant with randomized parameters, the energy function never increases beyond integration tolerance during regulation with no external input.
- **Counterexample search:** use CMA-ES to look for a gain schedule where every individual gain set passes Part A's frozen check, yet the time-varying loop gains energy or diverges. Report the best one found, or report none found within a stated budget. If found, it's the paper's motivating figure.
- **Constant gains:** the certificate accepts exactly the gains Part A's check accepts when nothing changes.

---

## 7. Methods compared

| ID | Method | Purpose |
|---|---|---|
| P0 | Part A graded generator, frozen checkpoint, run in the Part B environment with the shared feedforward | What Part A gives you as-is |
| B-fixed | Fixed-gain generator with Part A's architecture and protocol, **retrained on Part B's training distribution** (disturbances, randomization, feedforward) | The main baseline. A fair fixed-gain competitor seeing the same training data |
| B-heur | Classical error-scheduled PID: gains interpolate between a "far from target" set and a "near target" set based on \|e\|/A. The two sets come from B-fixed's output per case, plus 2 scheduling parameters tuned with a declared budget. Run both with and without the projection layer | A classical adaptive baseline |
| B-unc | The same adaptive policy as ours, trained and evaluated **without** the projection layer | Ablation: what safety costs and what it buys |
| **Ours** | Certified adaptive policy: residual on B-fixed, with projection | The method |
| Oracles | (a) CMA-ES fixed gains per case. (b) CMA-ES over a low-dimensional gain schedule per case, unconstrained. (c) Same as (b), with projection | References and feasibility tagging |

**Residual design (ours and B-unc).** At t = 0, gains come from B-fixed. After that, the policy outputs increments in log-gain space. **A zero action must reproduce B-fixed exactly.** That's a required test. This makes the value of adaptation directly measurable, and it mirrors Part A's principle that learning adjusts a structure engineers trust.

---

## 8. Splits

Generate once with fixed seeds, save to disk, add leakage tests. Part A's hold-out rules carry over: held-out load intervals, the held-out spec box, and extrapolation loads.

| Split | n | What it tests |
|---|---|---|
| validation | 1000 | Model selection and tuning only |
| test_id | 1000 | Training distribution |
| test_heldout_loads | 1000 | Part A's held-out load intervals, with disturbances |
| test_heldout_specs | 1000 | Part A's held-out spec box, with disturbances |
| test_dist_magnitude | 1000 | Disturbance magnitudes beyond training (torque steps 0.3 to 0.5 rated, payload factor 2 to 3, impacts 1.0 to 1.5 rated) |
| test_dist_type | 1000 | Disturbance types never trained on: a sinusoidal torque disturbance (1 to 10 Hz), and two events in one episode |
| test_dynamics | 1000 | Plant parameters outside the randomization ranges (friction x 2 to 3, damping ratio 0.01 to 0.02, stiffness x 0.5 to 0.7, backlash 2 to 4 arcmin) |
| stress | 500 | Safety test: friction off, damping ratio 0.01, no disturbance plus large impacts |
| test_extrap | 500 + 500 | Part A's extrapolation loads, with disturbances |

All magnitudes are PLACEHOLDERS until approved at milestone B5.

**Feasibility tagging:** a case is oracle-feasible if any oracle, (a), (b), or (c), passes it. Use Part A's tagging protocol: default budget, then a large budget with warm starts on infeasible cases, then a convergence check on a sample. Report success on feasible cases as the primary number and on all cases alongside it.

---

## 9. Learning setup (defaults; final values approved at B5)

**Formulation.** A sequential problem now, not a bandit. Each 2 s episode has 100 decisions at 50 Hz.

**Observation**, all normalized to roughly [-1, 1]:
- spec: `T_r_max, T_s_max, OS_max, A` (as in Part A)
- `J_L_hat` and the initial `tau_ext_hat` (as in Part A, with the same noise mechanism)
- current gains in normalized log space (3)
- error `e/A`, error rate, and integrator state, each scaled
- applied current divided by `i_max`
- time since the step divided by `T_s_max`
- the previous action (3)
- **history:** the last 4 decision-step observations, stacked

No disturbance information, plant parameters, or future reference may appear in the observation. Add a test that checks this.

**Action:** 3 numbers in [-1, 1], scaled to log-gain increments of at most `delta_max` per decision (default 0.25 in natural-log units, about 1.28x per step). Then the projection is applied (ours only). **Projection is part of the environment:** the policy proposes, the environment projects, and the plant sees the projected gains.

**Reward:** Part A's graded envelope reward extended to section 5.1's pass definition, with violation terms for recovery time and peak deviation using the same normalization and cap. It's given **once, at the end of the episode**. Every other step gets 0. `r_fail` = (reward floor) - 1, computed in code, with a test that every non-failing episode scores strictly above it. **No intervention penalty and no other shaping.** Keeping the reward equal to the requirement is still the whole point.

**Network:** MLP [128, 128] for actor and critic, tanh activations. Larger than Part A's [64, 64] because the observation is larger. Capacity is checked by ablation.

**Algorithm:** PPO (Stable-Baselines3), `log_std_init = -1`, `gamma = 1.0`, `gae_lambda = 0.95`, clip 0.2, learning rate 3e-4, 64 parallel environments. Rollout length and training budget get set at B6 from measured throughput, and declared before any full run.

**Seeds:** 5 per learned method. Matched seeds across ours and B-unc.

**Model selection:** oracle-feasible validation success, evaluated at fixed intervals. Same early-stopping style as Part A, with patience set in proportion to the budget.

---

## 10. Ablations (declared now; no others without approval)

On validation, then test, with 3 seeds each unless noted:
1. **No residual:** the policy outputs absolute gains at every decision.
2. **No history:** single-step observation instead of 4 stacked.
3. **Recurrent policy:** GRU (sb3-contrib RecurrentPPO) instead of stacking.
4. **Decision rate:** 100 Hz instead of 50 Hz.
5. **Feedforward off** for every method.
6. **Capacity:** [256, 256].
7. **K_p and K_d only** vs all three gains adapting (if the certificate allows both).

---

## 11. Milestones

Work in order. Send a short interim report after each milestone. **Stop and wait for approval** at every milestone marked STOP.

### B0. Protect Part A and set up
- Confirm `part-a-results` is pushed. Report its hash.
- Create branch `part-b`. New code goes in `src/gaingen/adaptive/`, configs in `configs/part_b/`, tests in `tests/part_b/`. Change Part A files only to add shared hooks.
- Add `tests/part_b/test_part_a_regression.py`: Part A's step-response fingerprints, split and tag hashes, and a fixed sample of 200 M6 per-case outcomes must reproduce exactly. It must pass on every Part B commit.
- Save this brief as `CLAUDE_PART_B.md`, with the decision log (section 14).

### B1. Simulator extensions
Implement sections 4.1 to 4.4. Required tests:
- constant schedule gives bit-identical results to the fixed-gain path
- bumpless gain changes (K_p, K_i, K_d each)
- no events gives identical results to Part A
- torque step: with K_i = 0 and no feedforward, steady-state error matches the analytic value
- payload change conserves angular momentum at the switch
- impact: momentum change equals the integral of the pulse
- feedforward: with an exact estimate, the integrator settles near zero while holding
- randomization draws stay in range, are seeded, and are reproducible
- batched and single-environment results identical
- energy and passivity tests from Part A still pass with every new feature off

### B2. Metrics and pass definition
Implement section 5.1 and the metrics in 5.2 to 5.4. Required tests:
- recovery time and peak deviation on analytic disturbed responses with known answers
- limit-cycle detector: fires on a synthetic sustained oscillation, silent on a decaying one
- the energy-growth detector on synthetic signals
- the per-segment frozen stability check
- divergence and unsettled flags checked before any arithmetic

### B3. Certificate design study (STOP)
Section 6 in full: the derivation doc, evaluation of all three approaches with a recommendation, the K_i proposal, the projection operator, and the numerical checks including the counterexample search.

Report and wait. Nothing downstream is built on the certificate until it's approved.

### B4. Feasibility pilot (no RL) and gate (STOP)
Use 200 cases from the training distribution, each with one disturbance event (mixed types and timings), fixed seed. For each case:
- (a) oracle fixed gains
- (b) oracle schedule, unconstrained
- (c) oracle schedule, with projection

Choose and justify the schedule parameterization, for example gains as a function of |e| and |ė| with a few parameters, or piecewise-constant gains over a few phases.

Report:
- pass rates for (a), (b), and (c)
- cases only adaptive passes
- the intervention rate in (c)
- certificate violations in (b)
- breakdowns by disturbance type and timing

**Gate (fixed now):** continue only if all three hold:
1. (b) passes at least 5 points more cases than (a).
2. (c) keeps at least two-thirds of that improvement.
3. (c) has zero certificate violations.

If it fails, stop and report. Don't change the disturbance set, the parameterization, or the thresholds to make it pass.

### B5. Finalize the brief (STOP)
Update this file with: the approved certificate, the final observation and action design, disturbance and randomization ranges, split definitions and sizes, the measured throughput, the proposed training budget, and tuning budgets for B-heur. Mark every remaining PLACEHOLDER. Wait for approval.

### B6. Environment, splits, tagging
- Gymnasium environment and batched VecEnv, with the projection inside the environment.
- Required tests:
  - `check_env` passes
  - the VecEnv matches the single environment
  - zero action reproduces B-fixed (once B-fixed exists, a placeholder until then)
  - the observation leakage test (section 9)
  - `r_fail` sits below every non-failing reward
  - the projection is applied before the plant
- Generate and save the splits (section 8), with leakage tests.
- Tag feasibility with the full protocol, including the convergence check. If more than 2% of a sample flips under the larger budget, retag.
- Measure throughput and propose the training budget.

### B7. Baselines
- **P0:** evaluate the frozen Part A checkpoint on validation.
- **B-fixed:** train with Part A's protocol (5 seeds) on the Part B training distribution. Report validation results and the integral diagnostic.
- **B-heur:** tune with the declared budget on validation only. Report both with and without projection.

### B8. Main training
1. **Pilot:** ours and B-unc, 1 seed each, 20% of the budget. Report learning curves, intervention rate over training, action distributions, and gain trajectories on 10 fixed validation cases.
   - **Stop and report if** validation success stays flat, the intervention rate is above 50% at the end, or B-unc diverges on more than 10% of validation episodes.
2. **Full runs:** ours and B-unc, 5 matched seeds, full budget. Report validation results.

### B9. Ablations
Section 10, exactly as declared.

### B10. Freeze and verify (STOP)
- **Independent cross-check:** extend `tests/test_independent_sim.py` (Part A) to time-varying gains, disturbances, and feedforward, in code sharing nothing with the main simulator. Require at least 99% pass/fail agreement on 500 cases, and exact certificate decisions on 500 schedules.
- **Reproduce** every validation number from a clean checkout of the freeze commit, matching exactly.
- **Freeze** the benchmark and tag it `part-b-freeze`.
- Write the M6-style test protocol into section 12 and commit it **before** any test-split scoring.

### B11. Test evaluation (once)
Run the protocol once. If a bug turns up, stop, report, and don't rerun without approval.

### B12. Paper outputs
Generate tables (CSV and LaTeX) and figures from committed scripts into `paper_b/`, plus `RESULTS_B.md`, a one-page summary with every number traced to its source file.

### B13. Replication (when the machine would otherwise be idle)
Run B-fixed, ours, and B-unc on Part A's replication config, 3 seeds, test once. Never ahead of the main queue.

---

## 12. Test protocol (fill in at B10, before scoring)

Defaults:
- **Every method:** P0, B-fixed, B-heur (with and without projection), B-unc, ours, all ablations, and the oracles as reference rows.
- **Every split** in section 8.
- **Metrics:** sections 5.2 to 5.4, per split and method. Learned methods report per-seed values, the median, and the seed range.
- **Statistics:**
  - hierarchical bootstrap (seeds, then cases), 1,000 resamples, 95% CIs
  - matched seed pairs for ours vs B-fixed, ours vs B-unc, and ours vs B-heur
  - McNemar tests on median-seed pairs, Holm-corrected across the family
- **Figures:**
  - success by split with CIs
  - success vs disturbance magnitude, with the training range shaded
  - certificate violations and instability events, by method and split
  - the counterexample schedule: every gain set stable, the switching unstable
  - example responses (torque step, payload change, impact), all methods on one plot with the spec envelope and recovery band shaded, plus gain trajectories underneath
  - intervention rate vs time within an episode
  - learning curves for ours and B-unc

---

## 13. Targets (what good looks like; not pass/fail criteria)

| Target | Value |
|---|---|
| Ours vs B-fixed, held-out disturbance splits | at least +5 points on oracle-feasible success, CI clear of zero |
| Ours vs B-fixed, no-disturbance cases | no worse than -2 points |
| Certificate violations for ours | 0 on every split (hard requirement, by construction, verified) |
| B-unc | at least some violations and instability events on stress and held-out splits |
| Improvement kept by ours vs B-unc | at least two-thirds |
| Intervention rate for ours | under 20% of decision steps on validation |
| Inference time per decision | under 100 µs on CPU, batch 1 |
| Independent cross-check | at least 99% agreement |

If a target is missed, report it honestly. Don't change the method or protocol after seeing test results.

---

## 14. Working rules (carried over from Part A, plus additions)

- **Declare first:** tuning budgets, gates, stopping rules, ablations, and the headline rule before any run they govern.
- **Every result records its commit hash.** Scripts refuse to run on a dirty tree unless passed `--allow-dirty`, and anything run that way doesn't count.
- **Baselines get the same information** as our method: the same observation and the same feedforward.
- **Every reward's failure penalty** sits below all non-failing rewards, for every method, enforced by tests.
- **Never tune anything** on test, held-out, stress, or extrapolation splits.
- **Every new piece of physics** gets an analytic test and a place in the independent cross-check.
- **Long runs** go inside `tmux` or `nohup` and log to files. Rerun a killed seed from scratch.
- **Log every run** in `experiments/LOG.md`, failed runs included.
- **Use sub-agents for implementation only, split by file ownership.** One owner per file. The main agent merges and runs the full suite plus the Part A regression test after every merge. Long runs use worker processes, not sub-agents.

**Ask Dami before:**
- changing the pass definition, the reward, or the certificate after approval
- changing plant, disturbance, randomization, or spec ranges
- changing the controller structure (for example, switching feedback location)
- touching any saved split
- any decision that changes what Hypotheses 2a to 2c compare

---

## 15. Open questions for Dami

1. Certificate approach and K_i handling (decided at B3).
2. Whether to switch to motor-side feedback, which depends on B3, and which encoder the partner's actuator closes its loop on.
3. Final disturbance and randomization ranges, especially the gripper-style payload factor.
4. Whether the policy should ever be told when a payload is grasped. The default is no. A "told" variant could become a later ablation.
5. Partner actuator data, which would replace the representative values.
6. Target venue and deadline for the Part B paper.

---

## 16. Decision log

Append one line per decision: date, decision, who approved, commit.

- 2026-11-23: Brief created. Defaults as written above, pending approvals at B3 and B5.
- 2026-11-23: Record only. The 2026-11-06 pilot ran under the earlier draft brief, where a certificate violation failed the pass. Its gate failed. The result stays in `experiments/LOG.md` and `experiments/results/part_b/pilot.yaml`. B4 under this brief is a new pilot, run after B3 is approved. Recorded by the agent, no approval implied.
- 2026-11-23 (B1, agent, pending Dami's review): feedforward sign. The plant adds `tau_ext` to the load-side torque sum, so holding it takes `i_ff = -tau_ext_hat / (K_t N eta)`. Section 4.4 writes the formula without the minus sign. The code uses the sign that holds the load.
- 2026-11-23 (B1, agent, pending Dami's review): `T_s_max` can be as low as 0.04 s, below the 0.05 s start of the during-move window. For those specs the during-move event time is `T_s_max`.
- 2026-11-23 (B1, agent, pending Dami's review): randomization distributions, which section 4.3 leaves open. `tau_c` and current-bandwidth factors are log-uniform; `zeta_s`, the `k_s` factor, and backlash are uniform. `c_s` is rebuilt from the drawn `zeta_s` and `k_s` at `J_L` nominal. Gain ranges stay the base plant's ranges.
- 2026-11-29 (B3, Dami approved committing as work in progress only): the dwell-time Lyapunov certificate draft (`src/gaingen/adaptive/certificate.py`, `tests/part_b/test_certificate.py`, the `certificate` block in `configs/part_b/adaptive.yaml`) is committed to `part-b` with the 2026-11-06 rate-bound rule moved to `rate_bound.py`, `test_rate_bound.py`, and `docs/part_b_rate_bound_draft.md`. B3 remains unapproved until the STOP report. Commit: "B3 work in progress, pending approval (not an approval)".
- 2026-11-29: The three B1 choices recorded on 2026-11-23 as pending review stand as written: feedforward `i_ff = -tau_ext_hat / (K_t N eta)`, the sign that holds the load in this repo's convention (section 4.4 writes it without the minus sign); the during-move event time is `T_s_max` when `T_s_max < 0.05 s`; and the randomization distributions (`tau_c` and current-bandwidth factors log-uniform; `zeta_s`, the `k_s` factor, and backlash uniform; `c_s` rebuilt from the drawn `zeta_s` and `k_s` at `J_L` nominal; gain ranges stay the base plant's ranges). Approved by Dami (Claude Code). Commit 416d571.
- 2026-11-29: Leave c0293c0 unrewritten; future commits use only the Agent trailer. Approved by Dami (Cursor). Commit c0293c0.
- 2026-11-29: Track CLAUDE.md on part-b, without the Abhishek sentence. Approved by Dami (Cursor). Commit e003b0c.
- 2026-11-29: Bumpless means the commanded current is continuous across a gain change for any controller and plant state, including a moving measurement: the derivative output is rescaled for the new K_d, the derivative state is re-encoded for the new filter time constant, and the integrator absorbs the remaining P and D jump (section 4.1). A payload switch on a rigid plant conserves angular momentum and keeps the rigid coupling. Approved by Dami (Claude Code). Commit b8fd633.
