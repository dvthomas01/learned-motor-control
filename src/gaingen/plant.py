"""Two-mass actuator dynamics, vectorized over a batch of environments.

State x has shape (batch, 4): [theta_m, omega_m, theta_L, omega_L], with
theta_m, omega_m on the motor side (rad, rad/s) and theta_L, omega_L on the
output side. Input is the commanded current i_cmd (A), shape (batch,).

Energy bookkeeping: gearbox efficiency eta scales only the motor's driving
torque. The spring reaction flowing back through the gearbox is not scaled,
so with zero input the mechanism is passive and losses come only from tau_c,
b_m, b_L, and c_s.

With compliance off the coupling is rigid (theta_m = N theta_L) and the state
must start consistent; the derivative keeps it consistent.

An external load torque (N·m, output side) is an argument of the scalar
kernels, not a field of PlantParams. It adds to the load-side torque sum
with the same sign as the shaft torque. Zero leaves finite states unchanged.

The per-environment math lives in Numba scalar kernels (``deriv_scalar``,
``rk4_scalar``) shared by the batch functions here and the fused loop in
``gaingen.sim``, so there is one copy of the physics.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import NamedTuple

import numpy as np
from numba import njit, prange

from gaingen.config import PlantParams


class PlantTuple(NamedTuple):
    """PlantParams in a form Numba kernels accept. Same fields, same units."""

    J_m: float
    K_t: float
    b_m: float
    i_max: float
    N: float
    eta: float
    tau_c: float
    omega_eps: float
    k_s: float
    c_s: float
    b_L: float
    friction: bool
    compliance: bool
    saturation: bool
    current_lag: bool
    voltage_limit: bool
    backlash: bool
    current_bw: float
    V_bus: float
    K_e: float
    lost_motion: float


def pack(plant: PlantParams) -> PlantTuple:
    return PlantTuple(**asdict(plant))


@njit(cache=True)
def clip_current(i_cmd: float, p: PlantTuple) -> float:
    """Current the driver actually delivers, A."""
    if p.saturation:
        return min(max(i_cmd, -p.i_max), p.i_max)
    return i_cmd


@njit(cache=True)
def delivered_current(i_cmd: float, omega_m: float, p: PlantTuple) -> float:
    """Driver current after saturation and the optional voltage ceiling, A.

    Voltage limit (when on): cut motoring current if |K_e omega_m| >= V_bus in
    that direction. Braking current is kept. Off: identical to clip_current.
    """
    i = clip_current(i_cmd, p)
    if p.voltage_limit:
        back = p.K_e * omega_m
        if i > 0.0 and back >= p.V_bus:
            return 0.0
        if i < 0.0 and back <= -p.V_bus:
            return 0.0
    return i


@njit(cache=True)
def shaft_torque(theta_m, omega_m, theta_L, omega_L, p):
    """Output-side coupling torque (N·m): spring plus damper, optional backlash gap."""
    phi = theta_m / p.N - theta_L
    dphi = omega_m / p.N - omega_L
    if p.backlash:
        b = 0.5 * p.lost_motion
        if phi > b:
            phi_s = phi - b
        elif phi < -b:
            phi_s = phi + b
        else:
            return 0.0
        return p.k_s * phi_s + p.c_s * dphi
    return p.k_s * phi + p.c_s * dphi


@njit(cache=True)
def deriv_scalar(theta_m, omega_m, theta_L, omega_L, i_cmd, J_L, p, tau_ext=0.0):
    """State derivative for one environment, returned as a 4-tuple.

    tau_ext is an external torque on the load, N·m, output side. It is held
    constant by the caller and is not stored on the plant.
    """
    tau_motor = p.eta * p.K_t * delivered_current(i_cmd, omega_m, p) - p.b_m * omega_m
    if p.friction:
        tau_motor -= p.tau_c * np.tanh(omega_m / p.omega_eps)

    if p.compliance:
        if p.backlash:
            tau_s = shaft_torque(theta_m, omega_m, theta_L, omega_L, p)
        else:
            tau_s = p.k_s * (theta_m / p.N - theta_L) + p.c_s * (omega_m / p.N - omega_L)
        alpha_m = (tau_motor - tau_s / p.N) / p.J_m
        alpha_L = (tau_s + tau_ext - p.b_L * omega_L) / J_L
    else:
        J_tot = J_L + p.J_m * p.N * p.N
        alpha_L = (p.N * tau_motor + tau_ext - p.b_L * omega_L) / J_tot
        alpha_m = p.N * alpha_L
    return omega_m, alpha_m, omega_L, alpha_L


@njit(cache=True)
def rk4_scalar(x0, x1, x2, x3, i_cmd, J_L, p, dt, tau_ext=0.0):
    """One classical RK4 step of length dt (s). i_cmd (A) and tau_ext (N·m, output side) stay constant."""
    a0, a1, a2, a3 = deriv_scalar(x0, x1, x2, x3, i_cmd, J_L, p, tau_ext)
    h = 0.5 * dt
    b0, b1, b2, b3 = deriv_scalar(x0 + h * a0, x1 + h * a1, x2 + h * a2, x3 + h * a3, i_cmd, J_L, p, tau_ext)
    c0, c1, c2, c3 = deriv_scalar(x0 + h * b0, x1 + h * b1, x2 + h * b2, x3 + h * b3, i_cmd, J_L, p, tau_ext)
    d0, d1, d2, d3 = deriv_scalar(x0 + dt * c0, x1 + dt * c1, x2 + dt * c2, x3 + dt * c3, i_cmd, J_L, p, tau_ext)
    s = dt / 6.0
    return (
        x0 + s * (a0 + 2.0 * b0 + 2.0 * c0 + d0),
        x1 + s * (a1 + 2.0 * b1 + 2.0 * c1 + d1),
        x2 + s * (a2 + 2.0 * b2 + 2.0 * c2 + d2),
        x3 + s * (a3 + 2.0 * b3 + 2.0 * c3 + d3),
    )


@njit(cache=True, parallel=True)
def _derivatives_batch(x, i_cmd, J_L, p):
    out = np.empty_like(x)
    for b in prange(x.shape[0]):
        out[b, 0], out[b, 1], out[b, 2], out[b, 3] = deriv_scalar(
            x[b, 0], x[b, 1], x[b, 2], x[b, 3], i_cmd[b], J_L[b], p, 0.0
        )
    return out


@njit(cache=True, parallel=True)
def _rk4_batch(x, i_cmd, J_L, p, dt):
    out = np.empty_like(x)
    for b in prange(x.shape[0]):
        out[b, 0], out[b, 1], out[b, 2], out[b, 3] = rk4_scalar(
            x[b, 0], x[b, 1], x[b, 2], x[b, 3], i_cmd[b], J_L[b], p, dt, 0.0
        )
    return out


def applied_current(i_cmd: np.ndarray, plant: PlantParams) -> np.ndarray:
    """Current the driver actually delivers, A (clipped at ±i_max if saturation is on)."""
    if not plant.saturation:
        return i_cmd
    return np.clip(i_cmd, -plant.i_max, plant.i_max)


def validate_plant_inputs(J_L: np.ndarray, plant: PlantParams, batch: int) -> np.ndarray:
    """Check every quantity the dynamics divide by is finite and strictly positive.

    J_L (kg·m²) must have shape (batch,). J_m, k_s, and N come from the plant;
    load_config already checks them, but dataclasses.replace can bypass it.
    Returns J_L as a contiguous float64 copy.
    """
    for name in ("J_m", "k_s", "N"):
        value = getattr(plant, name)
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"plant.{name} must be finite and positive, got {value}")
    J_L = _f64(J_L)
    if J_L.shape != (batch,):
        raise ValueError(f"J_L must have shape ({batch},), got {J_L.shape}")
    if not np.all(np.isfinite(J_L)) or np.any(J_L <= 0):
        raise ValueError("J_L must be finite and positive")
    return J_L


def derivatives(x: np.ndarray, i_cmd: np.ndarray, J_L: np.ndarray, plant: PlantParams) -> np.ndarray:
    """Time derivative of the state, shape (batch, 4)."""
    x = _f64(x)
    J_L = validate_plant_inputs(J_L, plant, len(x))
    return _derivatives_batch(x, _f64(i_cmd), J_L, pack(plant))


def rk4_step(x: np.ndarray, i_cmd: np.ndarray, J_L: np.ndarray, plant: PlantParams, dt: float) -> np.ndarray:
    """One classical RK4 step of length dt (s) with i_cmd held constant. Returns a new array."""
    x = _f64(x)
    J_L = validate_plant_inputs(J_L, plant, len(x))
    return _rk4_batch(x, _f64(i_cmd), J_L, pack(plant), float(dt))


def energy(x: np.ndarray, J_L: np.ndarray, plant: PlantParams) -> np.ndarray:
    """Total mechanical energy (kinetic plus spring), J, shape (batch,)."""
    theta_m, omega_m, theta_L, omega_L = x.T
    if not plant.compliance:
        return 0.5 * (J_L + plant.J_m_reflected) * omega_L**2
    deflection = theta_m / plant.N - theta_L
    if plant.backlash:
        gap = np.abs(deflection) - 0.5 * plant.lost_motion
        spring = 0.5 * plant.k_s * np.maximum(gap, 0.0) ** 2
    else:
        spring = 0.5 * plant.k_s * deflection**2
    return 0.5 * plant.J_m * omega_m**2 + 0.5 * J_L * omega_L**2 + spring


def _f64(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)
