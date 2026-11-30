"""Decision-rate gain schedules and bumpless derivative-state transfer.

Gains are held for ``decision_period`` control steps. The integrator state is
already in amperes, so a K_i change does not move the current command on that
step. K_p and K_d also set the derivative-filter time constant. The stored
derivative term is re-encoded in amperes at the new gains so that, on the
switch sample, the filtered rate equals what the old filter would have
produced. The map is linear in the state and is the identity when the gains
do not change.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(cache=True)
def transfer_scale(kp_prev: float, kd_prev: float, kp: float, kd: float, N_d: float, dt: float) -> float:
    """Factor on the ampere derivative state at a K_p or K_d change (dimensionless).

    The filter update scales the stored state by a = Tf / (Tf + dt), with
    Tf = K_d / (K_p N_d). The factor (K_d' / K_d) (a / a') makes the new
    update's state term equal K_d' / K_d times the old one. It is 1 at no change.
    """
    if kd_prev <= 0.0 or kd <= 0.0 or kp <= 0.0 or kp_prev <= 0.0:
        return 1.0
    if kp == kp_prev and kd == kd_prev:
        return 1.0
    tf_prev = kd_prev / (kp_prev * N_d)
    tf = kd / (kp * N_d)
    return (kd / kd_prev) * (tf_prev / (tf_prev + dt)) * ((tf + dt) / tf)


@njit(cache=True)
def bumpless_deriv(deriv: float, kp_prev: float, kd_prev: float, kp: float, kd: float, N_d: float, dt: float) -> float:
    """Ampere derivative state at the new gains; see ``transfer_scale``."""
    if kp == kp_prev and kd == kd_prev:
        return deriv
    return deriv * transfer_scale(kp_prev, kd_prev, kp, kd, N_d, dt)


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
