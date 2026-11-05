"""Independent plant, PID, metrics, and spectral radius.

The functions below do not call gaingen.plant, gaingen.sim, gaingen.metrics,
or gaingen.stability. The test imports those only to compare against them.
Integration is RK4 at 40 substeps per control period, with the current lag as
a state of that ODE. The radius uses a hand-built linear model and exact
zero-order hold.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[1]
N_CASES = 200
SUBSTEPS = 40
SEED = 20261104

RISE_LOW = 0.1
RISE_HIGH = 0.9
SETTLING_BAND = 0.02
STEADY_FRACTION = 0.1
DIVERGENCE_FACTOR = 10.0


class _Plant:
    """Numbers copied off the loaded config. No plant.py types."""

    def __init__(self, plant, controller, sim, stability):
        self.J_m = float(plant.J_m)
        self.K_t = float(plant.K_t)
        self.b_m = float(plant.b_m)
        self.i_max = float(plant.i_max)
        self.N = float(plant.N)
        self.eta = float(plant.eta)
        self.tau_c = float(plant.tau_c)
        self.omega_eps = float(plant.omega_eps)
        self.k_s = float(plant.k_s)
        self.c_s = float(plant.c_s)
        self.b_L = float(plant.b_L)
        self.friction = bool(plant.friction)
        self.compliance = bool(plant.compliance)
        self.saturation = bool(plant.saturation)
        self.current_lag = bool(plant.current_lag)
        self.voltage_limit = bool(plant.voltage_limit)
        self.backlash = bool(plant.backlash)
        self.current_bw = float(plant.current_bw)
        self.V_bus = float(plant.V_bus)
        self.K_e = float(plant.K_e)
        self.lost_motion = float(plant.lost_motion)
        self.N_d = float(controller.N_d)
        self.motor_feedback = controller.feedback == "motor"
        self.dt = 1.0 / float(sim.control_rate_hz)
        self.horizon = float(sim.horizon_s)
        self.radius_margin = float(stability.radius_margin)
        self.full_radius_tol = float(stability.full_radius_tol)


def _clip(i_cmd, plant: _Plant):
    if not plant.saturation:
        return i_cmd
    return np.clip(i_cmd, -plant.i_max, plant.i_max)


def _delivered(i_cmd, omega_m, plant: _Plant):
    i = _clip(i_cmd, plant)
    if not plant.voltage_limit:
        return i
    back = plant.K_e * omega_m
    i = np.where((i > 0.0) & (back >= plant.V_bus), 0.0, i)
    return np.where((i < 0.0) & (back <= -plant.V_bus), 0.0, i)


def _shaft(theta_m, omega_m, theta_L, omega_L, plant: _Plant):
    phi = theta_m / plant.N - theta_L
    dphi = omega_m / plant.N - omega_L
    if not plant.backlash:
        return plant.k_s * phi + plant.c_s * dphi
    gap = 0.5 * plant.lost_motion
    engaged = np.abs(phi) > gap
    phi_s = np.where(phi > gap, phi - gap, np.where(phi < -gap, phi + gap, 0.0))
    return np.where(engaged, plant.k_s * phi_s + plant.c_s * dphi, 0.0)


def _deriv(state, i_cmd, J_L, tau, plant: _Plant):
    """state is (5, batch): motor angle, motor speed, load angle, load speed, lag current."""
    theta_m, omega_m, theta_L, omega_L, i_lag = state
    i_des = _clip(i_cmd, plant)
    if plant.current_lag:
        di = plant.current_bw * (i_des - i_lag)
        i_used = i_lag
    else:
        di = np.zeros_like(i_lag)
        i_used = i_des
    tau_motor = plant.eta * plant.K_t * _delivered(i_used, omega_m, plant) - plant.b_m * omega_m
    if plant.friction:
        tau_motor = tau_motor - plant.tau_c * np.tanh(omega_m / plant.omega_eps)
    if not plant.compliance:
        raise ValueError("the independent check is written for the compliant primary plant")
    tau_s = _shaft(theta_m, omega_m, theta_L, omega_L, plant)
    alpha_m = (tau_motor - tau_s / plant.N) / plant.J_m
    alpha_L = (tau_s + tau - plant.b_L * omega_L) / J_L
    return np.stack([omega_m, alpha_m, omega_L, alpha_L, di])


def _rk4(state, i_cmd, J_L, tau, plant: _Plant, dt: float):
    a = _deriv(state, i_cmd, J_L, tau, plant)
    b = _deriv(state + 0.5 * dt * a, i_cmd, J_L, tau, plant)
    c = _deriv(state + 0.5 * dt * b, i_cmd, J_L, tau, plant)
    d = _deriv(state + dt * c, i_cmd, J_L, tau, plant)
    return state + (dt / 6.0) * (a + 2.0 * b + 2.0 * c + d)


def independent_response(gains, J_L, amplitude, tau, plant: _Plant):
    """Output angle, shape (batch, n_steps + 1), sampled at the control rate."""
    n_steps = int(round(plant.horizon / plant.dt))
    n = n_steps + 1
    batch = len(J_L)
    y = np.empty((batch, n))
    state = np.zeros((5, batch))
    integral = np.zeros(batch)
    deriv = np.zeros(batch)
    y_prev = np.zeros(batch)
    dt_sub = plant.dt / SUBSTEPS
    i_max = plant.i_max if plant.saturation else np.inf
    for k in range(n):
        meas = state[0] / plant.N if plant.motor_feedback else state[2]
        if k == 0:
            y_prev = meas.copy()
        error = amplitude - meas
        tf = gains[:, 2] / (gains[:, 0] * plant.N_d)
        deriv = (tf * deriv - gains[:, 2] * (meas - y_prev)) / (tf + plant.dt)
        command = gains[:, 0] * error + integral + deriv
        winding = (np.abs(command) > i_max) & (np.sign(error) == np.sign(command))
        integral = np.where(winding, integral, integral + gains[:, 1] * plant.dt * error)
        y_prev = meas
        y[:, k] = state[2]
        if k < n - 1:
            for _ in range(SUBSTEPS):
                state = _rk4(state, command, J_L, tau, plant, dt_sub)
    t = np.arange(n) * plant.dt
    return t, y


def _first_crossing(t, z, level):
    above = z >= level
    reached = above.any(axis=1)
    k = np.argmax(above, axis=1)
    rows = np.arange(len(z))
    k0 = np.maximum(k - 1, 0)
    z0, z1 = z[rows, k0], z[rows, k]
    frac = np.where(k > 0, (level - z0) / (z1 - z0), 0.0)
    return t[k0] + frac * (t[k] - t[k0]), reached


def _settling_time(t, z):
    n = z.shape[1]
    outside = np.abs(z - 1.0) > SETTLING_BAND
    unsettled = outside[:, -1].copy()
    ever_outside = outside.any(axis=1)
    j = n - 1 - np.argmax(outside[:, ::-1], axis=1)
    j1 = np.minimum(j + 1, n - 1)
    rows = np.arange(len(z))
    zj, zj1 = z[rows, j], z[rows, j1]
    edge = np.where(zj > 1.0, 1.0 + SETTLING_BAND, 1.0 - SETTLING_BAND)
    frac = np.where(j1 > j, (zj - edge) / (zj - zj1), 0.0)
    t_exit = t[j] + frac * (t[j1] - t[j])
    t_s = np.where(unsettled, t[-1], np.where(ever_outside, t_exit, t[0]))
    return t_s, unsettled


def independent_metrics(t, y, amplitude):
    amp = np.asarray(amplitude, dtype=np.float64)
    with np.errstate(all="ignore"):
        z = y / amp[:, None]
        bad = ~np.isfinite(z) | (np.abs(z) > DIVERGENCE_FACTOR)
        diverged = bad.any(axis=1)
        t10, reached10 = _first_crossing(t, z, RISE_LOW)
        t90, reached90 = _first_crossing(t, z, RISE_HIGH)
        never_rose = ~(reached10 & reached90)
        t_r = np.where(never_rose, t[-1], t90 - t10)
        t_s, unsettled = _settling_time(t, z)
        overshoot = np.maximum(0.0, np.nanmax(np.where(np.isfinite(z), z, -np.inf), axis=1) - 1.0)
        span = t[-1] - t[0]
        tail = t >= t[-1] - STEADY_FRACTION * span - 1e-9 * span
        e_ss = np.mean(np.abs(y[:, tail] - amp[:, None]), axis=1)
    t_r = t_r.copy()
    t_s = t_s.copy()
    overshoot = overshoot.copy()
    e_ss = e_ss.copy()
    for arr in (t_r, t_s, overshoot, e_ss):
        arr[diverged] = np.inf
    unsettled = unsettled & ~diverged
    return t_r, t_s, overshoot, e_ss, diverged, unsettled


def _linear_matrices(J_L: float, plant: _Plant):
    """Frictionless compliant plant. Current lag is a fifth state. Exact ZOH."""
    n, jm, ks, cs = plant.N, plant.J_m, plant.k_s, plant.c_s
    a_wm_thm = -ks / (n * n * jm)
    a_wm_wm = -(plant.b_m + cs / (n * n)) / jm
    a_wm_thl = ks / (n * jm)
    a_wm_wl = cs / (n * jm)
    a_wl_thm = ks / (n * J_L)
    a_wl_wm = cs / (n * J_L)
    a_wl_thl = -ks / J_L
    a_wl_wl = -(cs + plant.b_L) / J_L
    b_i = plant.eta * plant.K_t / jm
    mechanical = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [a_wm_thm, a_wm_wm, a_wm_thl, a_wm_wl],
        [0.0, 0.0, 0.0, 1.0],
        [a_wl_thm, a_wl_wm, a_wl_thl, a_wl_wl],
    ])
    if plant.motor_feedback:
        output = np.array([1.0 / n, 0.0, 0.0, 0.0])
    else:
        output = np.array([0.0, 0.0, 1.0, 0.0])
    if not plant.current_lag:
        continuous = mechanical
        drive = np.array([0.0, b_i, 0.0, 0.0])
        measured = output
    else:
        continuous = np.zeros((5, 5))
        continuous[:4, :4] = mechanical
        continuous[:4, 4] = np.array([0.0, b_i, 0.0, 0.0])
        continuous[4, 4] = -plant.current_bw
        drive = np.zeros(5)
        drive[4] = plant.current_bw
        measured = np.zeros(5)
        measured[:4] = output
    size = continuous.shape[0]
    augmented = np.zeros((size + 1, size + 1))
    augmented[:size, :size] = continuous
    augmented[:size, size] = drive
    discrete = expm(augmented * plant.dt)
    return discrete[:size, :size], discrete[:size, size], measured


def independent_radii(J_L, gains, plant: _Plant):
    """PD and full spectral radii, one row per case."""
    pd = np.empty(len(J_L))
    full = np.empty(len(J_L))
    for i, (load, gain) in enumerate(zip(J_L, gains)):
        Ad, Bd, C = _linear_matrices(float(load), plant)
        n = Ad.shape[0]
        kp, ki, kd = (float(v) for v in gain)
        tf = kd / (kp * plant.N_d)
        a, b = tf / (tf + plant.dt), kd / (tf + plant.dt)
        u_x = -(kp + b) * C
        M = np.zeros((n + 3, n + 3))
        M[:n, :n] = Ad + np.outer(Bd, u_x)
        M[:n, n] = Bd
        M[:n, n + 1] = Bd * a
        M[:n, n + 2] = Bd * b
        M[n, :n] = -ki * plant.dt * C
        M[n, n] = 1.0
        M[n + 1, :n] = -b * C
        M[n + 1, n + 1] = a
        M[n + 1, n + 2] = b
        M[n + 2, :n] = C
        full[i] = float(np.max(np.abs(np.linalg.eigvals(M))))
        M_pd = np.delete(np.delete(M, n, axis=0), n, axis=1)
        pd[i] = float(np.max(np.abs(np.linalg.eigvals(M_pd))))
    return pd, full


def independent_pass(t_r, t_s, overshoot, e_ss, diverged, unsettled, radii_pd, radii_full, specs, plant: _Plant):
    stable = (radii_pd <= 1.0 - plant.radius_margin) & (radii_full < 1.0 + plant.full_radius_tol)
    met = (
        (t_r <= specs["T_r_max"])
        & (t_s <= specs["T_s_max"])
        & (overshoot <= specs["OS_max"])
        & (e_ss <= specs["e_ss_max"])
    )
    finite = np.isfinite(t_r) & np.isfinite(t_s) & np.isfinite(overshoot) & np.isfinite(e_ss)
    return (~diverged) & (~unsettled) & stable & finite & met


def _cases(n: int):
    data = np.load(ROOT / "experiments" / "splits" / "sumitomo_final" / "validation.npz")
    rows = [
        row for row in csv.DictReader(
            line for line in (ROOT / "experiments" / "results" / "oracle_tags_sumitomo_final" / "validation.csv").open()
            if not line.startswith("#")
        )
        if row["passed"] == "True"
    ]
    if len(rows) < n:
        raise AssertionError(f"need {n} oracle-feasible validation cases, found {len(rows)}")
    pick = np.random.default_rng(SEED).choice(len(rows), size=n, replace=False)
    rows = [rows[int(i)] for i in np.sort(pick)]
    index = np.array([int(row["case"]) for row in rows])
    gains = np.column_stack([
        np.array([float(row[key]) for row in rows]) for key in ("K_p", "K_i", "K_d")
    ])
    specs = {key: np.asarray(data[key], dtype=float)[index] for key in ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")}
    return (
        np.asarray(data["J_L"], dtype=float)[index],
        np.asarray(data["tau_ext"], dtype=float)[index],
        gains,
        specs,
    )


def test_independent_simulator_matches_the_primary_plant():
    from gaingen.config import load_config
    from gaingen.env import score_gains
    from gaingen.rewards import load_reward_config
    from gaingen.specs import Specs, load_spec_config

    cfg = load_config(ROOT / "configs" / "plant_sumitomo_final.yaml")
    spec_cfg = load_spec_config(ROOT / "configs" / "specs_sumitomo_final.yaml", cfg)
    reward_cfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    plant = _Plant(cfg.plant, cfg.controller, cfg.sim, cfg.stability)
    J_L, tau, gains, spec = _cases(N_CASES)
    specs = Specs(**spec)
    _, radii, _, _, _, passed, response = score_gains(
        cfg, reward_cfg, specs, J_L, gains, tau_ext=tau,
    )
    t, y = independent_response(gains, J_L, spec["A"], tau, plant)
    t_r, t_s, overshoot, e_ss, diverged, unsettled = independent_metrics(t, y, spec["A"])
    pd, full = independent_radii(J_L, gains, plant)
    own_pass = independent_pass(t_r, t_s, overshoot, e_ss, diverged, unsettled, pd, full, spec, plant)
    agreement = float(np.mean(own_pass == np.asarray(passed)))
    radius_gap = max(float(np.max(np.abs(pd - radii.pd))), float(np.max(np.abs(full - radii.full))))
    # Median over samples of |y_independent - y_repo| / |A|.
    trajectory = np.abs(y - response.y) / np.abs(spec["A"][:, None])
    assert agreement >= 0.99, agreement
    assert radius_gap <= 1e-10, radius_gap
    assert float(np.median(trajectory)) < 0.001, float(np.median(trajectory))
    assert len(J_L) >= 200
