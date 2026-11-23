"""Decision-rate gain schedules and bumpless derivative-state transfer.

Gains are held for ``decision_period`` control steps. The integrator state is
already in amperes, so a K_i change does not move the current command on that
step. K_p and K_d also set the derivative-filter time constant. The stored
derivative term is re-encoded in amperes at the new gains so the filtered
rate (rad per control step) does not jump.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(cache=True)
def bumpless_deriv(deriv: float, kd_prev: float, kp: float, kd: float, N_d: float, dt: float) -> float:
    """Ampere derivative state that keeps the filtered rate continuous.

    The filtered rate v (rad per control step) is ``-deriv / kd_prev``. With a
    position increment of zero, the backward-Euler update multiplies the state
    by ``Tf / (Tf + dt)``. The returned state is the input that makes that
    update equal ``-kd * v``, so the rate survives a K_p or K_d change.
    """
    if kd_prev <= 0.0 or kd <= 0.0 or kp <= 0.0:
        return deriv
    v = -deriv / kd_prev
    tf = kd / (kp * N_d)
    if tf <= 0.0:
        return -kd * v
    return -kd * v * (tf + dt) / tf


@njit(cache=True)
def pid_ff_scalar(integral, deriv, y_prev, r, y, kp, ki, kd, dt, N_d, i_max, i_ff):
    """``pid_scalar`` with a feedforward current i_ff (A) added before the clip.

    The anti-windup test uses the total command, so the integrator stops when
    PID plus feedforward saturates. Callers use ``pid_scalar`` when i_ff is 0.
    Returns (u_total, new_integral, new_deriv).
    """
    e = r - y
    tf = kd / (kp * N_d)
    deriv = (tf * deriv - kd * (y - y_prev)) / (tf + dt)
    u = kp * e + integral + deriv + i_ff
    winding_up = abs(u) > i_max and np.sign(e) == np.sign(u)
    if not winding_up:
        integral = integral + ki * dt * e
    return u, integral, deriv


def expand_decisions(decisions: np.ndarray, n_samples: int, decision_period: int) -> np.ndarray:
    """Hold each decision for ``decision_period`` control samples.

    decisions: (batch, n_decisions, 3) physical gains. The last decision is
    repeated if the horizon is longer than the schedule. Returns (batch, n_samples, 3).
    """
    decisions = np.asarray(decisions, dtype=np.float64)
    if decisions.ndim != 3 or decisions.shape[2] != 3:
        raise ValueError(f"decisions must have shape (batch, n_decisions, 3), got {decisions.shape}")
    if decision_period < 1:
        raise ValueError(f"decision_period must be a positive integer, got {decision_period}")
    if n_samples < 1:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    n_dec = decisions.shape[1]
    which = np.minimum(np.arange(n_samples) // decision_period, n_dec - 1)
    return np.ascontiguousarray(decisions[:, which, :])


def decision_count(n_samples: int, decision_period: int) -> int:
    """How many gain decisions cover ``n_samples`` control samples."""
    if n_samples < 1 or decision_period < 1:
        raise ValueError("n_samples and decision_period must be positive")
    return int(math.ceil(n_samples / decision_period))
