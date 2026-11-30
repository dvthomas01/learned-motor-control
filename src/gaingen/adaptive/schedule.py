"""Decision-rate gain schedules and the bumpless switching rule.

Gains are held for ``decision_period`` control steps. The integrator state is
already in amperes, so a K_i change does not move the current command on that
step. At a K_p or K_d change, ``bumpless_switch`` sets the controller state so
the command on the switch sample equals what the old gains would have produced,
for any state, including a moving measurement (CLAUDE_PART_B.md section 4.1).
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(cache=True)
def transfer_scale(kp_prev: float, kd_prev: float, kp: float, kd: float, N_d: float, dt: float) -> float:
    """Superseded derivative-only transfer factor (dimensionless). The simulator no longer uses it.

    This was the rule before 2026-11-29: scale the derivative state by
    (K_d' / K_d) (a / a') with a = Tf / (Tf + dt), and nothing else. It matched
    the old filter only when the measurement did not move on the switch sample.
    The simulator now uses ``bumpless_switch``. Kept only because the B3 draft
    model in ``gaingen.adaptive.certificate`` still imports it; that model has
    to move to ``bumpless_switch``.
    """
    if kd_prev <= 0.0 or kd <= 0.0 or kp <= 0.0 or kp_prev <= 0.0:
        return 1.0
    if kp == kp_prev and kd == kd_prev:
        return 1.0
    tf_prev = kd_prev / (kp_prev * N_d)
    tf = kd / (kp * N_d)
    return (kd / kd_prev) * (tf_prev / (tf_prev + dt)) * ((tf + dt) / tf)


@njit(cache=True)
def bumpless_switch(integral, deriv, y_prev, r, y, kp_prev, kd_prev, kp, kd, N_d, dt):
    """Controller state at a K_p or K_d change, so the command does not jump.

    Called on the switch sample, before the PID step with the new gains.
    integral and deriv are the ampere states, y_prev and y the previous and
    current measurements (rad), r the reference (rad). With e = r - y and
    dy = y - y_prev, the old gains would output D = (Tf deriv - K_d dy) / (Tf + dt)
    with Tf = K_d / (K_p N_d). The derivative state is re-encoded so the new
    filter outputs D' = (K_d' / K_d) D on this sample, the same filtered rate
    (zero when K_d is 0). The integrator then takes the rest of the jump,
    (K_p - K_p') e + (D - D'), so the command K_p' e + I' + D' equals the old
    K_p e + I + D exactly. Returns (integral', deriv'). Identity with no change.
    """
    if kp == kp_prev and kd == kd_prev:
        return integral, deriv
    e = r - y
    dy = y - y_prev
    tf_prev = kd_prev / (kp_prev * N_d)
    d_old = (tf_prev * deriv - kd_prev * dy) / (tf_prev + dt)
    d_new = d_old * (kd / kd_prev) if kd_prev > 0.0 else 0.0
    tf = kd / (kp * N_d)
    deriv_new = (d_new * (tf + dt) + kd * dy) / tf if tf > 0.0 else 0.0
    integral_new = integral + (kp_prev - kp) * e + (d_old - d_new)
    return integral_new, deriv_new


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
