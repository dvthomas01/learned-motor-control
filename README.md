# gaingen: spec-conditioned PID gain generator (thesis Part A)

A learned module that takes a requested step-response spec and a load estimate
and outputs PID gains for one simulated actuator. The research brief and the
build order are in [the project notes](the project notes).

Status: milestones M0 (plant, controller, batch simulation), M1 (step-response
metrics), and M2 (specs, rewards, Gymnasium environment) are done and tested.
Baselines and training come next.

## Install

Python 3.11 is required. With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --only-binary llvmlite --only-binary numba -e ".[dev]"
```

The `--only-binary` flags stop uv from trying to build llvmlite from source,
which fails on macOS without LLVM installed. `requirements.lock` records the
exact versions the M0 tests passed with.

## Run

```bash
.venv/bin/pytest                      # full test suite
.venv/bin/python -m gaingen.config    # derived quantities from configs/plant.yaml
.venv/bin/python -m gaingen.specs     # spec sampling ranges derived from configs/specs.yaml + plant
.venv/bin/python scripts/check_metrics.py 30   # metrics at min/nominal/max load, writes figures/m1_metrics_check.png
```

The second command prints the compliance-mode frequency and damping ratio at
the minimum, nominal, and maximum training load, the RK4 stiffness margin for
the friction model, and the gain ranges derived from the plant.

The first call to the simulator in a fresh checkout takes a few seconds while
Numba compiles. Compiled code is cached in `__pycache__`, so later runs skip
that step.

## Model summary

- Two-mass actuator: rotor and load joined through a gearbox (ratio `N`) and a
  torsional spring and damper. State is `[theta_m, omega_m, theta_L, omega_L]`.
- Commanded current is clipped at `i_max`. Gearbox efficiency `eta` scales the
  motor's driving torque only, so with zero input the mechanism is passive and
  energy is lost only through `tau_c`, `b_m`, `b_L`, and `c_s`.
- Coulomb friction uses `tau_c * tanh(omega_m / omega_eps)`. The config loader
  rejects parameter sets where `dt_sub * (tau_c / omega_eps) / J_m >= 1`,
  because RK4 goes unstable well before that ratio reaches its limit of about 2.8.
- Discrete PID at 1 kHz on the output angle: derivative on measurement through
  a first-order filter (`Tf = K_d / (K_p N_d)`), with the integrator held while
  the current is saturated in the direction of the error. Gains are passed on
  every control step.
- The plant is integrated with RK4 at 10 kHz, holding the current constant
  over each control period.
- Gain ranges come from a rigid-body rule over the training load range (see
  the comments in `configs/plant.yaml`), so they update when the plant
  parameters change.

## Metrics

`gaingen.metrics.compute_metrics` scores every method, learned or baseline.
Everything is computed on `y / A`, so the step direction does not matter.
Rise time (first 10% to first 90% crossing) and settling time (last exit from
the ±2% band) are linearly interpolated between samples. At 150 rad/s bandwidth
the rise time is only about 12 ms, and rounding to 1 ms samples would cost up
to about 6%. A response that never reaches 10% or 90% gets `t_r = horizon` and
a `never_rose` flag. One that ends outside the band gets `t_s = horizon` and
is marked `unsettled`. Diverged runs (non-finite, or beyond 10 |A|) get
infinity for `t_r`, `t_s`, overshoot, and `e_ss`. Rewards must check the
`diverged` and `unsettled` flags before using any value.

`sat_frac`, `effort`, and `i_peak` are for logging and evaluation only and
never enter a reward. They use only the current samples actually applied to
the plant (the last sample is computed at the horizon and never applied), and
for diverged runs only the periods before divergence.

## Rewards

The spec-envelope reward is the requirement itself: pass/fail (1 if every spec is
met, else 0) or graded (pass bonus minus capped, weighted normalized violations).
Diverged or unsettled runs get `r_fail`, one below the lowest reward a settled run
can get (-1 for pass/fail, -9 for graded with the defaults), so a response that
never settles always ranks last. The hand-shaped baseline B3 is spec-normalized
but keeps a dense IAE term and no hinge at the target. See the project notes 6.2 and 6.3.

All physical parameters are placeholders until the industry partner's actuator
data arrives. Each one is marked `# PLACEHOLDER` in `configs/plant.yaml`.

## Known limitations

- Gearbox efficiency is a single constant that does not depend on direction.
  Real gearboxes are less efficient when back-driven, and some will not
  back-drive at all. The model ignores this.
- Coulomb friction is smoothed with tanh, so the model has no true stiction and
  small steady errors can creep to zero. Near zero speed the friction acts like
  a large viscous term (`tau_c / omega_eps` on the motor side). This one goes
  in the paper's limitations list. A stiction plant may come later as an
  evaluation-only robustness check (never trained on); Dami decides after M6.
- Backlash and the voltage-driven motor model (`R`, `L`, `K_e`) are not
  implemented yet.

## Layout

```
configs/plant.yaml     plant, sensor, sim, controller, and gain-range settings
src/gaingen/config.py  config loading, validation, derived gain ranges
src/gaingen/plant.py   two-mass dynamics and RK4 (Numba kernels)
src/gaingen/controller.py  discrete PID and the normalized-gain mapping
src/gaingen/sim.py     batch step-response simulation
src/gaingen/metrics.py step-response metrics (t_r, t_s, OS, e_ss, flags, current)
src/gaingen/specs.py   spec ranges (derived from the plant), feasibility, seeded sampling
configs/specs.yaml     spec-range rules and chosen bounds (PLACEHOLDERs flagged)
src/gaingen/rewards.py spec-envelope reward (pass/fail, graded) and hand-shaped B3
configs/rewards.yaml   reward variant, weights, cap; B3 weights (PLACEHOLDERs until M5)
src/gaingen/env.py     one-step Gymnasium env: observe spec + load estimate, act = gains
scripts/               sanity-check scripts
tests/                 pytest suite
experiments/LOG.md     one entry per training or evaluation run
```
