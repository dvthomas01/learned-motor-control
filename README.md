# gaingen: spec-conditioned PID gain generator (thesis Part A)

A learned module that takes a requested step-response spec and a load estimate
and outputs PID gains for one simulated actuator. The research brief and the
build order are in [the project notes](the project notes).

Status: milestone M0 (plant, controller, batch simulation) is done and tested.
Metrics, specs, rewards, the environment, baselines, and training come next.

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

All physical parameters are placeholders until the industry partner's actuator
data arrives. Each one is marked `# PLACEHOLDER` in `configs/plant.yaml`.

## Known limitations

- Gearbox efficiency is a single constant that does not depend on direction.
  Real gearboxes are less efficient when back-driven, and some will not
  back-drive at all. The model ignores this.
- The tanh friction model has no true stiction. Near zero speed it behaves like
  a large viscous term (`tau_c / omega_eps` on the motor side), so the load
  creeps toward the setpoint instead of sticking.
- Backlash and the voltage-driven motor model (`R`, `L`, `K_e`) are not
  implemented yet.

## Layout

```
configs/plant.yaml     plant, sensor, sim, controller, and gain-range settings
src/gaingen/config.py  config loading, validation, derived gain ranges
src/gaingen/plant.py   two-mass dynamics and RK4 (Numba kernels)
src/gaingen/controller.py  discrete PID and the normalized-gain mapping
src/gaingen/sim.py     batch step-response simulation
tests/                 pytest suite
experiments/LOG.md     one entry per training or evaluation run
```
