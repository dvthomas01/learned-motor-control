"""Step responses with a gain schedule and time-varying load torque and inertia.

The fixed-gain simulator is not used here and is not modified. A constant
schedule with constant inertia and torque is checked against it in tests.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from gaingen.config import Config
from gaingen.controller import pid_scalar, validate_gains
from gaingen.plant import applied_current, clip_current, pack, rk4_scalar
from gaingen.sim import StepResponse, _validate

from gaingen.adaptive.schedule import bumpless_switch, pid_ff_scalar


def simulate_schedule(
    gain_schedule: np.ndarray,
    J_L: np.ndarray,
    amplitude: float | np.ndarray,
    cfg: Config,
    rng: np.random.Generator | None = None,
    tau_profile: np.ndarray | None = None,
    J_profile: np.ndarray | None = None,
    initial_state: np.ndarray | None = None,
    J_consistent: np.ndarray | None = None,
    states_out: np.ndarray | None = None,
    controller_state: np.ndarray | None = None,
    fresh: bool = True,
    integrate_last: bool = False,
    i_ff: np.ndarray | None = None,
    previous_gains: np.ndarray | None = None,
) -> tuple[StepResponse, np.ndarray]:
    """Simulate with per-sample gains.

    previous_gains: (batch, 3) gains in use before the first sample of a
    continued chunk. When they differ from the first row, the bumpless
    transfer runs on that sample. Omitted means no transfer at sample 0.

    i_ff: (batch,) feedforward current, A, added to the PID output before the
    current clip and held for the episode. Omitted means zero, which runs
    Part A's PID step unchanged.

    gain_schedule: (batch, n, 3) physical (K_p, K_i, K_d), one row per control
    sample, including the terminal sample. n is sim.n_steps + 1.
    J_L: (batch,) kg·m², used when J_profile is omitted.
    tau_profile: (batch, n) N·m on the output side. Omitted means a constant
    zero torque. J_profile: (batch, n) kg·m². A change conserves angular
    momentum: J * omega_L with compliance on, (J + J_m N^2) * omega_L with
    compliance off, where omega_m is reset to N * omega_L.
    """
    schedule = np.ascontiguousarray(gain_schedule, dtype=np.float64)
    if schedule.ndim != 3 or schedule.shape[2] != 3:
        raise ValueError(f"gain_schedule must have shape (batch, n, 3), got {schedule.shape}")
    batch, n, _ = schedule.shape
    flat = validate_gains(schedule.reshape(batch * n, 3)).reshape(batch, n, 3)
    base_gains = flat[:, 0, :]
    _, J_base, r = _validate(base_gains, J_L, amplitude, cfg, rng)
    expected = cfg.sim.n_steps if integrate_last else cfg.sim.n_steps + 1
    if n != expected:
        raise ValueError(f"gain_schedule length {n} does not match the horizon length {expected}")
    if tau_profile is None:
        torque = np.zeros((batch, n), dtype=np.float64)
    else:
        torque = _profile(tau_profile, batch, n, "tau_profile")
    if J_profile is None:
        inertia = np.repeat(J_base[:, None], n, axis=1)
    else:
        inertia = _profile(J_profile, batch, n, "J_profile")
        if np.any(inertia <= 0.0):
            raise ValueError("J_profile must be positive")
    if initial_state is None:
        state0 = np.zeros((batch, 4), dtype=np.float64)
    else:
        state0 = np.asarray(initial_state, dtype=np.float64)
        if state0.shape != (batch, 4):
            raise ValueError(f"initial_state must have shape ({batch}, 4), got {state0.shape}")
    if J_consistent is None:
        J_before = np.ascontiguousarray(inertia[:, 0])
    else:
        J_before = np.asarray(J_consistent, dtype=np.float64).reshape(-1)
        if J_before.shape != (batch,) or np.any(J_before <= 0.0):
            raise ValueError("J_consistent must be positive and align with the batch")
        J_before = np.ascontiguousarray(J_before)
    sensor, p = cfg.sensor, cfg.plant
    if sensor.noise:
        noise = rng.normal(0.0, sensor.noise_std, size=(batch, n))
    else:
        noise = np.zeros((1, 1))
    quant_res = sensor.resolution if sensor.quantization else 0.0
    i_limit = p.i_max if p.saturation else np.inf
    if controller_state is None:
        ctrl0 = np.zeros((batch, 4), dtype=np.float64)
    else:
        ctrl0 = np.asarray(controller_state, dtype=np.float64)
        if ctrl0.shape != (batch, 4):
            raise ValueError(f"controller_state must have shape ({batch}, 4), got {ctrl0.shape}")
        ctrl0 = np.ascontiguousarray(ctrl0)
    ctrl_final = np.zeros((batch, 4), dtype=np.float64)
    if i_ff is None:
        feedforward = np.zeros(batch, dtype=np.float64)
    else:
        feedforward = np.ascontiguousarray(np.asarray(i_ff, dtype=np.float64).reshape(-1))
        if feedforward.shape != (batch,) or not np.all(np.isfinite(feedforward)):
            raise ValueError(f"i_ff must be finite with shape ({batch},)")
    if previous_gains is None:
        prev = np.ascontiguousarray(flat[:, 0, :])
    else:
        prev = np.ascontiguousarray(validate_gains(np.asarray(previous_gains, dtype=np.float64).reshape(-1, 3)))
        if prev.shape != (batch, 3):
            raise ValueError(f"previous_gains must have shape ({batch}, 3), got {prev.shape}")
    record = states_out is not None
    if states_out is None:
        states_out = np.zeros((1, 1, 1), dtype=np.float64)
    elif states_out.shape != (batch, n, 4):
        raise ValueError(f"states_out must have shape ({batch}, {n}, 4), got {states_out.shape}")
    y, y_meas, i_cmd, x_final = _simulate_varying_loop(
        flat, inertia, torque, r, noise, sensor.noise, quant_res, pack(p),
        cfg.sim.dt_control, cfg.sim.dt_sub, cfg.sim.substeps, cfg.controller.N_d,
        i_limit, n, cfg.controller.feedback == "motor", state0, J_before,
        states_out, record, ctrl0, ctrl_final, fresh, integrate_last, feedforward, prev,
    )
    return StepResponse(
        t=np.arange(n) * cfg.sim.dt_control,
        y=y,
        y_meas=y_meas,
        i_cmd=i_cmd,
        i_applied=applied_current(i_cmd, p),
        x_final=x_final,
    ), ctrl_final


def constant_schedule(gains: np.ndarray, n: int) -> np.ndarray:
    """Repeat fixed gains, shape (batch, 3), across n control samples."""
    gains = validate_gains(gains)
    return np.repeat(gains[:, None, :], n, axis=1)


def _profile(values: np.ndarray, batch: int, n: int, name: str) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64)
    if out.shape != (batch, n):
        raise ValueError(f"{name} must have shape ({batch}, {n}), got {out.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be finite")
    return np.ascontiguousarray(out)


@njit(cache=True, parallel=True)
def _simulate_varying_loop(schedule, J_profile, tau_profile, r, noise, use_noise, quant_res, p, dt, dt_sub, substeps, N_d, i_limit, n, motor_feedback, state0, J_before, states_out, record, ctrl0, ctrl_final, fresh, integrate_last, feedforward, prev):
    batch = schedule.shape[0]
    y = np.empty((batch, n))
    y_meas = np.empty((batch, n))
    i_cmd = np.empty((batch, n))
    x_final = np.empty((batch, 4))
    decay = math.exp(-p.current_bw * dt_sub)

    for b in prange(batch):
        x0 = state0[b, 0]
        x1 = state0[b, 1]
        x2 = state0[b, 2]
        x3 = state0[b, 3]
        integral = ctrl0[b, 0]
        deriv = ctrl0[b, 1]
        y_prev = ctrl0[b, 2]
        i_app = ctrl0[b, 3]
        kp_prev = prev[b, 0]
        kd_prev = prev[b, 2]
        J_prev = J_before[b]
        for k in range(n):
            J = J_profile[b, k]
            if J != J_prev:
                if p.compliance:
                    # J * omega_L is the load angular momentum, N·m·s.
                    x3 = x3 * (J_prev / J)
                else:
                    # Rigid coupling: (J + J_m N^2) omega_L is conserved and omega_m stays N omega_L.
                    J_ref = p.J_m * p.N * p.N
                    x3 = x3 * ((J_prev + J_ref) / (J + J_ref))
                    x1 = p.N * x3
                J_prev = J
            kp = schedule[b, k, 0]
            ki = schedule[b, k, 1]
            kd = schedule[b, k, 2]
            meas = x0 / p.N if motor_feedback else x2
            if quant_res > 0.0:
                meas = np.round(meas / quant_res) * quant_res
            if use_noise:
                meas += noise[b, k]
            if fresh and k == 0:
                y_prev = meas
            if kp != kp_prev or kd != kd_prev:
                integral, deriv = bumpless_switch(
                    integral, deriv, y_prev, r[b], meas, kp_prev, kd_prev, kp, kd, N_d, dt
                )
                kp_prev = kp
                kd_prev = kd
            if feedforward[b] == 0.0:
                u, integral, deriv = pid_scalar(
                    integral, deriv, y_prev, r[b], meas, kp, ki, kd, dt, N_d, i_limit
                )
            else:
                u, integral, deriv = pid_ff_scalar(
                    integral, deriv, y_prev, r[b], meas, kp, ki, kd, dt, N_d, i_limit, feedforward[b]
                )
            y_prev = meas
            y[b, k] = x2
            y_meas[b, k] = meas
            i_cmd[b, k] = u
            if record:
                states_out[b, k, 0] = x0
                states_out[b, k, 1] = x1
                states_out[b, k, 2] = x2
                states_out[b, k, 3] = x3
            if k < n - 1 or integrate_last:
                tau = tau_profile[b, k]
                if p.current_lag:
                    i_des = clip_current(u, p)
                    for _ in range(substeps):
                        i_app = i_des + (i_app - i_des) * decay
                        x0, x1, x2, x3 = rk4_scalar(x0, x1, x2, x3, i_app, J, p, dt_sub, tau)
                else:
                    for _ in range(substeps):
                        x0, x1, x2, x3 = rk4_scalar(x0, x1, x2, x3, u, J, p, dt_sub, tau)
        x_final[b, 0] = x0
        x_final[b, 1] = x1
        x_final[b, 2] = x2
        x_final[b, 3] = x3
        ctrl_final[b, 0] = integral
        ctrl_final[b, 1] = deriv
        ctrl_final[b, 2] = y_prev
        ctrl_final[b, 3] = i_app
    return y, y_meas, i_cmd, x_final
