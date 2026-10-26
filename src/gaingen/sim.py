"""Batch position step-response simulation.

Each environment starts at rest at zero and is commanded to a step of size
amplitude (rad) at t = 0. Per control period: measure, compute the PID output,
then integrate the plant with RK4 substeps holding the current constant (ZOH).

The loop is a single Numba kernel, parallel over environments, built from the
same scalar kernels as ``gaingen.plant`` and ``gaingen.controller``.
Measurement noise is drawn up front from the caller's rng, so results do not
depend on thread scheduling.

Diverging environments are not stopped: their states become inf/nan without
affecting other rows, and metrics later flag them as diverged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from gaingen.config import Config
from gaingen.controller import pid_scalar
from gaingen.plant import applied_current, pack, rk4_scalar


@dataclass(frozen=True)
class StepResponse:
    """Sampled at the control rate, n = n_steps + 1 samples from 0 to horizon."""

    t: np.ndarray          # (n,) s
    y: np.ndarray          # (batch, n) rad, true output angle
    y_meas: np.ndarray     # (batch, n) rad, what the controller saw
    i_cmd: np.ndarray      # (batch, n) A, controller output before clipping
    i_applied: np.ndarray  # (batch, n) A, current delivered by the driver
    x_final: np.ndarray    # (batch, 4) plant state at the horizon


def simulate_step(
    gains: np.ndarray,
    J_L: np.ndarray,
    amplitude: float | np.ndarray,
    cfg: Config,
    rng: np.random.Generator | None = None,
) -> StepResponse:
    """Simulate a batch of step responses.

    gains: (batch, 3) physical (K_p, K_i, K_d), K_p > 0.
    J_L: (batch,) load inertia, kg·m².
    amplitude: step size in rad, scalar or (batch,).
    rng: required when measurement noise is on.
    """
    gains, J_L, r = _validate(gains, J_L, amplitude, cfg, rng)
    sim, sensor, p = cfg.sim, cfg.sensor, cfg.plant
    n = sim.n_steps + 1

    if sensor.noise:
        noise = rng.normal(0.0, sensor.noise_std, size=(len(J_L), n))
    else:
        noise = np.zeros((1, 1))  # unused placeholder, keeps the kernel signature fixed
    quant_res = sensor.resolution if sensor.quantization else 0.0
    i_limit = p.i_max if p.saturation else np.inf

    y, y_meas, i_cmd, x_final = _simulate_kernel(
        gains, J_L, r, noise, sensor.noise, quant_res, pack(p),
        sim.dt_control, sim.dt_sub, sim.substeps, cfg.controller.N_d, i_limit, n,
    )
    return StepResponse(
        t=np.arange(n) * sim.dt_control,
        y=y,
        y_meas=y_meas,
        i_cmd=i_cmd,
        i_applied=applied_current(i_cmd, p),
        x_final=x_final,
    )


@njit(cache=True, parallel=True)
def _simulate_kernel(gains, J_L, r, noise, use_noise, quant_res, p, dt, dt_sub, substeps, N_d, i_limit, n):
    batch = J_L.shape[0]
    y = np.empty((batch, n))
    y_meas = np.empty((batch, n))
    i_cmd = np.empty((batch, n))
    x_final = np.empty((batch, 4))

    for b in prange(batch):
        x0 = x1 = x2 = x3 = 0.0
        integral = 0.0
        deriv = 0.0
        y_prev = 0.0
        for k in range(n):
            meas = x2
            if quant_res > 0.0:
                meas = np.round(meas / quant_res) * quant_res
            if use_noise:
                meas += noise[b, k]
            if k == 0:
                y_prev = meas  # no derivative kick from the first reading
            u, integral, deriv = pid_scalar(
                integral, deriv, y_prev, r[b], meas, gains[b, 0], gains[b, 1], gains[b, 2], dt, N_d, i_limit
            )
            y_prev = meas
            y[b, k] = x2
            y_meas[b, k] = meas
            i_cmd[b, k] = u
            if k < n - 1:
                for _ in range(substeps):
                    x0, x1, x2, x3 = rk4_scalar(x0, x1, x2, x3, u, J_L[b], p, dt_sub)
        x_final[b, 0] = x0
        x_final[b, 1] = x1
        x_final[b, 2] = x2
        x_final[b, 3] = x3
    return y, y_meas, i_cmd, x_final


def _validate(
    gains: np.ndarray,
    J_L: np.ndarray,
    amplitude: float | np.ndarray,
    cfg: Config,
    rng: np.random.Generator | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gains = np.ascontiguousarray(gains, dtype=np.float64)
    J_L = np.ascontiguousarray(J_L, dtype=np.float64)
    if gains.ndim != 2 or gains.shape[1] != 3:
        raise ValueError(f"gains must have shape (batch, 3), got {gains.shape}")
    if not np.all(np.isfinite(gains)) or np.any(gains[:, 0] <= 0) or np.any(gains < 0):
        raise ValueError("gains must be finite, non-negative, with K_p > 0")
    if J_L.shape != (len(gains),):
        raise ValueError(f"J_L must have shape ({len(gains)},), got {J_L.shape}")
    if not np.all(np.isfinite(J_L)) or np.any(J_L <= 0):
        raise ValueError("J_L must be finite and positive")
    r = np.broadcast_to(np.asarray(amplitude, dtype=np.float64), J_L.shape).copy()
    if not np.all(np.isfinite(r)) or np.any(r == 0):
        raise ValueError("amplitude must be finite and nonzero")
    if cfg.sensor.noise and rng is None:
        raise ValueError("measurement noise is on: pass a seeded rng")
    return gains, J_L, r
