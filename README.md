# gaingen

Simulation code for part of my MEng thesis. A model picks PID gains for one actuator. It gets a requested step response and a load estimate, chooses the three gains, and a simulator runs that one step.

The gains stay fixed for the step. This repo is one actuator in simulation. Hardware, and gains that change during the move, come later.

I want to know whether training on the spec itself still meets that spec on loads the model did not train on. The comparisons are a hand-shaped reward, Ziegler-Nichols, and a gain table indexed by load.

## Install

Python 3.11.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --only-binary llvmlite --only-binary numba -e ".[dev]"
```

On macOS the `--only-binary` flags keep uv from building llvmlite from source. Training needs the extra dependencies and a separate arm64 environment, because x86_64 Python 3.11 has no torch build that works with NumPy 2:

```bash
uv venv --python cpython-3.11-macos-aarch64-none .venv-arm
uv pip install --python .venv-arm/bin/python --only-binary llvmlite --only-binary numba -e ".[dev,train]"
```

`requirements.lock` lists the versions the tests were run with.

## Run

```bash
.venv/bin/pytest
.venv/bin/python -m gaingen.config
.venv/bin/python -m gaingen.specs
```

`pytest` checks the simulator and the training setup. The other two commands print the gain ranges and spec ranges that come out of the yaml. The first simulation compiles with Numba and takes a few seconds. Later runs use the cache.

Training:

```bash
.venv-arm/bin/python scripts/train_m4.py --config configs/train_m4.yaml
```

That starts a full training run. Each run gets an entry in `experiments/LOG.md`.

## Configs

`configs/plant.yaml` is the actuator. `configs/specs.yaml` is the range of step specs. Training settings are `configs/train_ppo.yaml` and the `train_m4*.yaml` files. `configs/eval.yaml` is the data splits. `configs/baselines.yaml` is the classical tuners.

The plant numbers are placeholders until the real actuator data arrives. Those lines are marked `# PLACEHOLDER` in the yaml.

## Layout

```
configs/        plant, specs, training, evaluation
src/gaingen/    simulator, controller, learning code
scripts/        train, baselines, checks
tests/          pytest
experiments/    run log, splits, results
figures/        plots the scripts write
```
