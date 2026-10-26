"""Discrete PID on output position, batched.

Gains (K_p [A/rad], K_i [A/(rad·s)], K_d [A·s/rad]) are passed on every call,
shape (batch, 3), so a later version can change them every control step.

Per control step k, with e[k] = r[k] - y[k]:
    D[k]   = (Tf D[k-1] - K_d (y[k] - y[k-1])) / (Tf + dt),  Tf = K_d / (K_p N_d)
    u[k]   = K_p e[k] + I[k] + D[k]
    I[k+1] = I[k] + K_i dt e[k], unless |u[k]| > i_max and e[k] pushes u further out
The derivative acts on the measurement (no setpoint kick) through a backward-Euler
first-order filter. K_p must be positive.

``pid_scalar`` is the Numba kernel shared with the fused loop in ``gaingen.sim``.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit

from gaingen.config import GainRanges


class PIDState(NamedTuple):
    integral: np.ndarray  # A
    deriv: np.ndarray     # A, filtered derivative term
    y_prev: np.ndarray    # rad, previous measurement


@njit(cache=True)
def pid_scalar(integral, deriv, y_prev, r, y, kp, ki, kd, dt, N_d, i_max):
    """One control step for one environment. Returns (u, new_integral, new_deriv)."""
    e = r - y
    tf = kd / (kp * N_d)
    deriv = (tf * deriv - kd * (y - y_prev)) / (tf + dt)
    u = kp * e + integral + deriv
    winding_up = abs(u) > i_max and np.sign(e) == np.sign(u)
    if not winding_up:
        integral = integral + ki * dt * e
    return u, integral, deriv


def validate_gains(gains: np.ndarray) -> np.ndarray:
    """Check gains have shape (batch, 3), are finite and non-negative, with K_p > 0.

    K_p > 0 is required because the derivative filter time constant divides by it.
    Returns a contiguous float64 copy.
    """
    gains = np.ascontiguousarray(gains, dtype=np.float64)
    if gains.ndim != 2 or gains.shape[1] != 3:
        raise ValueError(f"gains must have shape (batch, 3), got {gains.shape}")
    if not np.all(np.isfinite(gains)) or np.any(gains[:, 0] <= 0) or np.any(gains < 0):
        raise ValueError("gains must be finite, non-negative, with K_p > 0")
    return gains


def pid_init(y0: np.ndarray) -> PIDState:
    """Zero integrator and derivative, previous measurement set to y0 (rad)."""
    zeros = np.zeros_like(y0, dtype=float)
    return PIDState(integral=zeros, deriv=zeros.copy(), y_prev=np.asarray(y0, dtype=float).copy())


def pid_step(
    state: PIDState,
    r: np.ndarray,
    y: np.ndarray,
    gains: np.ndarray,
    dt: float,
    N_d: float,
    i_max: float,
) -> tuple[np.ndarray, PIDState]:
    """One control step. Returns the commanded current (A, before clipping) and the new state.

    i_max (A) is used only for anti-windup; pass np.inf when saturation is off.
    """
    u, integral, deriv = _pid_batch(
        state.integral, state.deriv, state.y_prev,
        np.asarray(r, dtype=float), np.asarray(y, dtype=float), validate_gains(gains),
        float(dt), float(N_d), float(i_max),
    )
    return u, PIDState(integral=integral, deriv=deriv, y_prev=np.asarray(y, dtype=float).copy())


@njit(cache=True)
def _pid_batch(integral, deriv, y_prev, r, y, gains, dt, N_d, i_max):
    n = integral.shape[0]
    u, new_integral, new_deriv = np.empty(n), np.empty(n), np.empty(n)
    for b in range(n):
        u[b], new_integral[b], new_deriv[b] = pid_scalar(
            integral[b], deriv[b], y_prev[b], r[b], y[b], gains[b, 0], gains[b, 1], gains[b, 2], dt, N_d, i_max
        )
    return u, new_integral, new_deriv


def gains_from_normalized(action: np.ndarray, ranges: GainRanges) -> np.ndarray:
    """Map actions in [-1, 1] (clipped) to physical gains, log-uniform over each range."""
    a = np.clip(action, -1.0, 1.0)
    log_lo, log_hi = np.log(ranges.low), np.log(ranges.high)
    return np.exp(log_lo + 0.5 * (a + 1.0) * (log_hi - log_lo))


def normalized_from_gains(gains: np.ndarray, ranges: GainRanges) -> np.ndarray:
    """Inverse of gains_from_normalized for gains inside the range."""
    log_lo, log_hi = np.log(ranges.low), np.log(ranges.high)
    return 2.0 * (np.log(gains) - log_lo) / (log_hi - log_lo) - 1.0
