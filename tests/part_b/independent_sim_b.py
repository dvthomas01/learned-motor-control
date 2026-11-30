"""Independent Part B simulator, PID, disturbance events, and pass rule.

Shares no code with gaingen: it reads the yaml files and the saved split
directly and uses only NumPy, SciPy, and PyYAML. Written from CLAUDE_PART_B.md
sections 4.1 to 4.4 and 5.1, with Part A's tests/test_independent_sim.py as
the model. Units are SI; angles and torques are output side unless named
_motor.

Choices that differ on purpose from the main simulator, so that agreement
means something:

- Plant integration is RK4 at 40 substeps per control period with the current
  lag as a fifth ODE state (main: 10 substeps, exact exponential lag).
- Events act at their exact time t_d, not on the next control sample. A torque
  is averaged over each substep it partly covers, so an impact's impulse is
  exactly pulse * duration. A payload switch happens at the first substep
  boundary at or after t_d (25 us resolution).
- Bumpless transfer is derived from brief 4.1, not from schedule.py. The
  derivative filter's state is the filtered rate v in rad/s, which does not
  depend on the gains. The derivative command is -K_d v. On the sample where
  K_p or K_d changes, v is still updated with the old filter time constant, so
  the filtered rate equals what the old filter would have produced, and the
  command changes only by the new K_d. The integrator is in amperes, so a K_i
  change is bumpless by construction.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import yaml
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[2]
PLANT_YAML = ROOT / "configs" / "plant_sumitomo_final.yaml"
ADAPTIVE_YAML = ROOT / "configs" / "part_b" / "adaptive.yaml"
SPLIT = ROOT / "experiments" / "splits" / "sumitomo_final" / "validation.npz"
TAGS = ROOT / "experiments" / "results" / "oracle_tags_sumitomo_final" / "validation.csv"

SUBSTEPS = 40
CASE_SEED = 20261129
ARCMIN = math.pi / (180.0 * 60.0)   # rad per arcmin

RISE_LOW = 0.1
RISE_HIGH = 0.9
SETTLING_BAND = 0.02
STEADY_FRACTION = 0.1
DIVERGENCE_FACTOR = 10.0

# Case mix for the comparison (inputs only, not part of the model).
SHAPES = ("constant", "step", "walk", "kpkd_ramp", "holding_switch")
LOG_DEV_MAX = 0.6        # natural-log units, largest schedule deviation from the base gains
WALK_STEP = 0.08         # natural-log units per decision
P_NO_EVENT = 0.2
P_RANDOMIZED = 0.7
P_FEEDFORWARD = 0.5
P_NOISY_ESTIMATE = 0.5   # of feedforward cases
ESTIMATE_NOISE = 0.1     # multiplicative std on the torque estimate
RANDOM_FIELDS = ("tau_c_factor", "zeta_s", "k_s_factor", "backlash_arcmin", "current_bw_factor")
LOG_UNIFORM_FIELDS = ("tau_c_factor", "current_bw_factor")


# --- plant --------------------------------------------------------------------


@dataclass(frozen=True)
class Plant:
    """Parameters read from the yaml. Randomized fields may be (batch,) arrays."""

    J_m: float          # kg·m², motor side
    K_t: float          # N·m/A
    b_m: float          # N·m·s/rad, motor side
    i_max: float        # A
    I_rated: float      # A
    N: float
    eta: float
    tau_c: object       # N·m, motor side
    omega_eps: float    # rad/s, motor side
    k_s: object         # N·m/rad
    c_s: object         # N·m·s/rad
    b_L: float          # N·m·s/rad
    J_L_nominal: float  # kg·m²
    lost_motion: object  # rad, peak-to-peak
    current_bw: object  # rad/s
    V_bus: float        # V
    K_e: float          # V·s/rad
    friction: bool
    compliance: bool
    saturation: bool
    current_lag: bool
    voltage_limit: bool
    backlash: bool
    motor_feedback: bool
    N_d: float
    dt: float           # s, control period
    horizon: float      # s
    radius_margin: float
    full_radius_tol: float


def compliance_damping(J_m: float, N: float, k_s, J_L_nominal: float, zeta) -> np.ndarray:
    """c_s (N·m·s/rad) giving compliance-mode damping ratio zeta at J_L_nominal.

    The mode joins the reflected rotor J_m N² and the load through k_s, so its
    reduced inertia is their series combination.
    """
    J_r = J_m * N * N
    J_red = J_r * J_L_nominal / (J_r + J_L_nominal)
    return 2.0 * np.asarray(zeta, dtype=float) * np.sqrt(np.asarray(k_s, dtype=float) * J_red)


def load_plant(path: Path = PLANT_YAML) -> Plant:
    raw = yaml.safe_load(Path(path).read_text())
    motor, gear, comp, load = raw["motor"], raw["gearbox"], raw["compliance"], raw["load"]
    feat = raw["features"]
    J_m, N, k_s = float(motor["J_m"]), float(gear["N"]), float(comp["k_s"])
    J_nom = float(load["J_L_nominal"])
    if comp.get("zeta_s") is not None:
        c_s = float(compliance_damping(J_m, N, k_s, J_nom, float(comp["zeta_s"])))
    else:
        c_s = float(comp["c_s"])
    return Plant(
        J_m=J_m, K_t=float(motor["K_t"]), b_m=float(motor["b_m"]), i_max=float(motor["i_max"]),
        I_rated=float(motor["I_rated"]), N=N, eta=float(gear["eta"]), tau_c=float(gear["tau_c"]),
        omega_eps=float(gear["omega_eps"]), k_s=k_s, c_s=c_s, b_L=float(load["b_L"]),
        J_L_nominal=J_nom, lost_motion=float(gear["lost_motion_arcmin"]) * ARCMIN,
        current_bw=2.0 * math.pi * float(raw["current_loop"]["bandwidth_hz"]),
        V_bus=float(raw["voltage"]["V_bus"]), K_e=float(raw["voltage"]["K_e"]),
        friction=bool(feat["friction"]), compliance=bool(feat["compliance"]),
        saturation=bool(feat["saturation"]), current_lag=bool(feat["current_lag"]),
        voltage_limit=bool(feat["voltage_limit"]), backlash=bool(feat["backlash"]),
        motor_feedback=raw["controller"]["feedback"] == "motor",
        N_d=float(raw["controller"]["N_d"]), dt=1.0 / float(raw["sim"]["control_rate_hz"]),
        horizon=float(raw["sim"]["horizon_s"]),
        radius_margin=float(raw["stability"]["radius_margin"]),
        full_radius_tol=float(raw["stability"]["full_radius_tol"]),
    )


def with_overrides(plant: Plant, **changes) -> Plant:
    return replace(plant, **changes)


def broadcast(plant: Plant, batch: int) -> Plant:
    """Every randomizable field as a (batch,) array."""
    return replace(plant, **{
        name: np.broadcast_to(np.asarray(getattr(plant, name), dtype=float), (batch,)).copy()
        for name in ("tau_c", "k_s", "c_s", "lost_motion", "current_bw")
    })


def randomize(plant: Plant, draws: list[dict | None]) -> Plant:
    """Per-case plant (brief 4.3). None keeps the base plant for that case.

    tau_c, k_s, and the current bandwidth are scaled by their factors. c_s is
    rebuilt so the compliance mode has the drawn damping ratio at J_L_nominal
    with the drawn k_s. Backlash is the drawn lost motion in arcmin.
    """
    out = broadcast(plant, len(draws))
    tau_c, k_s, c_s = out.tau_c.copy(), out.k_s.copy(), out.c_s.copy()
    lost, bw = out.lost_motion.copy(), out.current_bw.copy()
    for i, d in enumerate(draws):
        if d is None:
            continue
        tau_c[i] = plant.tau_c * d["tau_c_factor"]
        k_s[i] = plant.k_s * d["k_s_factor"]
        c_s[i] = compliance_damping(plant.J_m, plant.N, k_s[i], plant.J_L_nominal, d["zeta_s"])
        lost[i] = d["backlash_arcmin"] * ARCMIN
        bw[i] = plant.current_bw * d["current_bw_factor"]
    return replace(out, tau_c=tau_c, k_s=k_s, c_s=c_s, lost_motion=lost, current_bw=bw)


def row(plant: Plant, i: int) -> Plant:
    """Scalar plant for case i."""
    return replace(plant, **{
        f.name: float(np.asarray(getattr(plant, f.name)).reshape(-1)[i])
        for f in fields(plant) if isinstance(getattr(plant, f.name), np.ndarray)
    })


def rated_torque(plant: Plant) -> float:
    """Rated output torque, N·m: continuous current through the gearbox."""
    return plant.K_t * plant.I_rated * plant.N * plant.eta


def feedforward(tau_hat: np.ndarray, plant: Plant) -> np.ndarray:
    """Current (A) that holds output torque tau_hat at rest.

    The external torque enters the load balance with a plus sign, and one amp
    gives K_t N eta at the output, so the holding current is the negative ratio.
    """
    return -np.asarray(tau_hat, dtype=float) / (plant.K_t * plant.N * plant.eta)


# --- plant dynamics -------------------------------------------------------------


def _clip(i, plant: Plant):
    return np.clip(i, -plant.i_max, plant.i_max) if plant.saturation else i


def _delivered(i, omega_m, plant: Plant):
    i = _clip(i, plant)
    if not plant.voltage_limit:
        return i
    back = plant.K_e * omega_m
    i = np.where((i > 0.0) & (back >= plant.V_bus), 0.0, i)
    return np.where((i < 0.0) & (back <= -plant.V_bus), 0.0, i)


def _shaft(theta_m, omega_m, theta_L, omega_L, plant: Plant):
    phi = theta_m / plant.N - theta_L
    dphi = omega_m / plant.N - omega_L
    if not plant.backlash:
        return plant.k_s * phi + plant.c_s * dphi
    gap = 0.5 * plant.lost_motion
    phi_s = np.where(phi > gap, phi - gap, np.where(phi < -gap, phi + gap, 0.0))
    return np.where(np.abs(phi) > gap, plant.k_s * phi_s + plant.c_s * dphi, 0.0)


def _deriv(state, i_cmd, J_L, tau, plant: Plant):
    """state (5, batch): motor angle, motor speed, load angle, load speed, lagged current."""
    theta_m, omega_m, theta_L, omega_L, i_lag = state
    if plant.current_lag:
        di = plant.current_bw * (_clip(i_cmd, plant) - i_lag)
        i_used = i_lag
    else:
        di = np.zeros_like(i_lag)
        i_used = i_cmd
    tau_m = plant.eta * plant.K_t * _delivered(i_used, omega_m, plant) - plant.b_m * omega_m
    if plant.friction:
        tau_m = tau_m - plant.tau_c * np.tanh(omega_m / plant.omega_eps)
    if not plant.compliance:
        raise ValueError("written for the compliant primary plant")
    tau_s = _shaft(theta_m, omega_m, theta_L, omega_L, plant)
    return np.stack([
        omega_m, (tau_m - tau_s / plant.N) / plant.J_m,
        omega_L, (tau_s + tau - plant.b_L * omega_L) / J_L, di,
    ])


def _rk4(state, i_cmd, J_L, tau, plant: Plant, h: float):
    a = _deriv(state, i_cmd, J_L, tau, plant)
    b = _deriv(state + 0.5 * h * a, i_cmd, J_L, tau, plant)
    c = _deriv(state + 0.5 * h * b, i_cmd, J_L, tau, plant)
    d = _deriv(state + h * c, i_cmd, J_L, tau, plant)
    return state + (h / 6.0) * (a + 2.0 * b + 2.0 * c + d)


# --- disturbance events -----------------------------------------------------------


@dataclass(frozen=True)
class Event:
    """One event. t_d in s from the step. Torques N·m, output side."""

    kind: str            # "torque_step", "payload", or "impact"
    t_d: float
    timing: str          # "during_move" or "holding"
    delta_tau: float     # torque step, held from t_d
    factor: float        # payload, J_L multiplier at t_d
    pulse_tau: float     # impact torque
    duration: float      # impact length, s


def _as_tuple(ev) -> tuple:
    if ev is None:
        return ()
    return ev if isinstance(ev, tuple) else (ev,)


class _EventTable:
    """Torque pieces (start, end, magnitude) and payload switches (time, factor), by slot."""

    def __init__(self, events: list, tau0: np.ndarray):
        batch = len(events)
        slots = max([len(_as_tuple(e)) for e in events] + [0])
        self.tau0 = np.asarray(tau0, dtype=float)
        self.t0 = np.full((slots, batch), np.inf)
        self.t1 = np.full((slots, batch), np.inf)
        self.mag = np.zeros((slots, batch))
        self.t_pay = np.full((slots, batch), np.inf)
        self.factor = np.ones((slots, batch))
        for i, e in enumerate(events):
            for s, ev in enumerate(_as_tuple(e)):
                if ev.kind == "torque_step":
                    self.t0[s, i], self.mag[s, i] = ev.t_d, ev.delta_tau
                elif ev.kind == "impact":
                    self.t0[s, i], self.t1[s, i] = ev.t_d, ev.t_d + ev.duration
                    self.mag[s, i] = ev.pulse_tau
                elif ev.kind == "payload":
                    self.t_pay[s, i], self.factor[s, i] = ev.t_d, ev.factor
                else:
                    raise ValueError(f"unknown event kind {ev.kind!r}")
        self.done = np.zeros((slots, batch), dtype=bool)

    def torque(self, s0: float, s1: float) -> np.ndarray:
        """Mean external torque over [s0, s1], N·m."""
        cover = np.clip(np.minimum(s1, self.t1) - np.maximum(s0, self.t0), 0.0, s1 - s0)
        return self.tau0 + np.sum(self.mag * cover, axis=0) / (s1 - s0)

    def switch_payload(self, s0: float, state: np.ndarray, J: np.ndarray, J_base: np.ndarray) -> np.ndarray:
        """Apply due payload switches at time s0, conserving J_L omega_L. Returns the new J."""
        for s in range(self.t_pay.shape[0]):
            hit = ~self.done[s] & (s0 >= self.t_pay[s])
            if np.any(hit):
                J_new = np.where(hit, J_base * self.factor[s], J)
                state[3] = np.where(hit, state[3] * J / J_new, state[3])
                J = J_new
                self.done[s] |= hit
        return J


def _integrate_period(state, i_cmd, J, J_base, table: _EventTable, t_k: float, plant: Plant):
    h = plant.dt / SUBSTEPS
    for j in range(SUBSTEPS):
        s0 = t_k + j * h
        J = table.switch_payload(s0, state, J, J_base)
        state = _rk4(state, i_cmd, J, table.torque(s0, s0 + h), plant, h)
    return state, J


def integrate_open_loop(i_cmd, J_L, tau0, events, plant: Plant, n_periods: int):
    """Apply i_cmd[:, k] (A) for control period k. Returns (state (5, batch), final J_L)."""
    J_base = np.asarray(J_L, dtype=float)
    J = J_base.copy()
    table = _EventTable(list(events), tau0)
    state = np.zeros((5, len(J)))
    for k in range(n_periods):
        state, J = _integrate_period(state, i_cmd[:, k], J, J_base, table, k * plant.dt, plant)
    return state, J


# --- PID with bumpless gain changes -------------------------------------------------


def filter_rate(rate, dy, gains_old, dt: float, N_d: float):
    """Filtered rate (rad/s) after a measurement increment dy (rad), with the old filter.

    Backward Euler of Tf dv/dt + v = dy/dt with Tf = K_d / (K_p N_d).
    """
    gains_old = np.asarray(gains_old, dtype=float)
    tf = gains_old[..., 2] / (gains_old[..., 0] * N_d)
    return (tf * rate + dy) / (tf + dt)


def bumpless(integral, rate, e, gains, gains_prev):
    """Brief 4.1 switch rule in rate form. Returns (rate (rad/s), integral (A)).

    rate is the old filter's rate on this sample, so the old derivative output
    is D = -K_d rate. The new output keeps that rate, D' = -K_d' rate, or is 0
    when K_d is 0. The integrator takes (K_p - K_p') e + (D - D'), so the new
    command equals the old one. The identity when K_p and K_d do not change.
    """
    kp0, kd0 = gains_prev[..., 0], gains_prev[..., 2]
    kp1, kd1 = gains[..., 0], gains[..., 2]
    changed = (kp1 != kp0) | (kd1 != kd0)
    rate_new = np.where(kd0 == 0.0, 0.0, rate)
    absorbed = integral + (kp0 - kp1) * e - kd0 * rate + kd1 * rate_new
    return np.where(changed, rate_new, rate), np.where(changed, absorbed, integral)


def pid_step(integral, rate, y_prev, r, meas, gains, gains_prev, i_ff, i_max, dt: float, N_d: float):
    """One control sample. Returns (u (A), (integral (A), rate (rad/s))).

    gains_prev are the gains of the previous sample, whose filter is used on
    this one. Anti-windup holds the integrator while the total command,
    feedforward included, is past the limit and the error pushes it further.
    """
    gains = np.asarray(gains, dtype=float)
    gains_prev = np.asarray(gains_prev, dtype=float)
    e = r - meas
    rate = filter_rate(rate, meas - y_prev, gains_prev, dt, N_d)
    rate, integral = bumpless(integral, rate, e, gains, gains_prev)
    u = gains[..., 0] * e + integral - gains[..., 2] * rate + i_ff
    winding = (np.abs(u) > i_max) & (np.sign(e) == np.sign(u))
    integral = np.where(winding, integral, integral + gains[..., 1] * dt * e)
    return u, (integral, rate)


def simulate(schedule, J_L, amplitude, tau0, events, i_ff, plant: Plant, return_integral: bool = False):
    """Closed loop with a per-sample schedule (batch, n, 3). Returns t (n,), y (batch, n), i_cmd (batch, n)."""
    schedule = np.asarray(schedule, dtype=float)
    batch, n, _ = schedule.shape
    if n != int(round(plant.horizon / plant.dt)) + 1:
        raise ValueError("schedule length must be horizon / dt + 1")
    amp = np.broadcast_to(np.asarray(amplitude, dtype=float), (batch,))
    J_base = np.asarray(J_L, dtype=float)
    J = J_base.copy()
    table = _EventTable(list(events), tau0)
    i_ff = np.asarray(i_ff, dtype=float)
    i_lim = plant.i_max if plant.saturation else np.inf
    state = np.zeros((5, batch))
    integral = np.zeros(batch)
    rate = np.zeros(batch)
    y = np.empty((batch, n))
    i_cmd = np.empty((batch, n))
    y_prev = None
    with np.errstate(all="ignore"):
        for k in range(n):
            meas = state[0] / plant.N if plant.motor_feedback else state[2]
            if k == 0:
                y_prev = meas.copy()
            prev = schedule[:, max(k - 1, 0)]
            u, (integral, rate) = pid_step(
                integral, rate, y_prev, amp, meas, schedule[:, k], prev, i_ff, i_lim, plant.dt, plant.N_d,
            )
            y_prev = meas
            y[:, k] = state[2]
            i_cmd[:, k] = u
            if k < n - 1:
                state, J = _integrate_period(state, u, J, J_base, table, k * plant.dt, plant)
    t = np.arange(n) * plant.dt
    if return_integral:
        return t, y, i_cmd, integral
    return t, y, i_cmd


# --- step metrics (Part A definitions) -----------------------------------------------


def _first_crossing(t, z, level):
    above = z >= level
    reached = above.any(axis=1)
    k = np.argmax(above, axis=1)
    rows = np.arange(len(z))
    k0 = np.maximum(k - 1, 0)
    z0, z1 = z[rows, k0], z[rows, k]
    frac = np.where(k > 0, (level - z0) / (z1 - z0), 0.0)
    return t[k0] + frac * (t[k] - t[k0]), reached


def _last_exit(t, z):
    """Interpolated last exit from the ±2% band around 1, and whether the record ends outside."""
    n = z.shape[1]
    outside = np.abs(z - 1.0) > SETTLING_BAND
    ends_out = outside[:, -1].copy()
    ever = outside.any(axis=1)
    j = n - 1 - np.argmax(outside[:, ::-1], axis=1)
    j1 = np.minimum(j + 1, n - 1)
    rows = np.arange(len(z))
    zj, zj1 = z[rows, j], z[rows, j1]
    edge = np.where(zj > 1.0, 1.0 + SETTLING_BAND, 1.0 - SETTLING_BAND)
    frac = np.where(j1 > j, (zj - edge) / (zj - zj1), 0.0)
    t_exit = t[j] + frac * (t[j1] - t[j])
    return np.where(ends_out, t[-1], np.where(ever, t_exit, t[0])), ends_out


def step_metrics(t, y, amplitude):
    """(t_r, t_s, overshoot, e_ss, diverged, unsettled), each (batch,)."""
    amp = np.asarray(amplitude, dtype=float)
    with np.errstate(all="ignore"):
        z = y / amp[:, None]
        diverged = (~np.isfinite(z) | (np.abs(z) > DIVERGENCE_FACTOR)).any(axis=1)
        t10, r10 = _first_crossing(t, z, RISE_LOW)
        t90, r90 = _first_crossing(t, z, RISE_HIGH)
        t_r = np.where(r10 & r90, t90 - t10, t[-1])
        t_s, unsettled = _last_exit(t, z)
        overshoot = np.maximum(0.0, np.nanmax(np.where(np.isfinite(z), z, -np.inf), axis=1) - 1.0)
        span = t[-1] - t[0]
        tail = t >= t[-1] - STEADY_FRACTION * span - 1e-9 * span
        e_ss = np.mean(np.abs(y[:, tail] - amp[:, None]), axis=1)
    out = [np.array(a, dtype=float) for a in (t_r, t_s, overshoot, e_ss)]
    for a in out:
        a[diverged] = np.inf
    return (*out, diverged, unsettled & ~diverged)


# --- frozen linear stability (Part A rule, per gain set used) --------------------------


def _linear_plant(J_L: float, plant: Plant):
    """Frictionless, no saturation or backlash. Exact zero-order hold at the control rate."""
    n, jm, ks, cs = plant.N, plant.J_m, plant.k_s, plant.c_s
    mech = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [-ks / (n * n * jm), -(plant.b_m + cs / (n * n)) / jm, ks / (n * jm), cs / (n * jm)],
        [0.0, 0.0, 0.0, 1.0],
        [ks / (n * J_L), cs / (n * J_L), -ks / J_L, -(cs + plant.b_L) / J_L],
    ])
    b_i = plant.eta * plant.K_t / jm
    out = np.array([1.0 / n, 0.0, 0.0, 0.0]) if plant.motor_feedback else np.array([0.0, 0.0, 1.0, 0.0])
    if plant.current_lag:
        A = np.zeros((5, 5))
        A[:4, :4] = mech
        A[1, 4] = b_i
        A[4, 4] = -plant.current_bw
        B = np.zeros(5)
        B[4] = plant.current_bw
        C = np.append(out, 0.0)
    else:
        A, B, C = mech, np.array([0.0, b_i, 0.0, 0.0]), out
    m = A.shape[0]
    aug = np.zeros((m + 1, m + 1))
    aug[:m, :m] = A
    aug[:m, m] = B
    ed = expm(aug * plant.dt)
    return ed[:m, :m], ed[:m, m], C


def radii(Ad, Bd, C, gains, plant: Plant) -> tuple[float, float]:
    """(PD radius, full radius) of the discrete loop: plant, PID with filter, integrator."""
    m = Ad.shape[0]
    kp, ki, kd = (float(v) for v in gains)
    tf = kd / (kp * plant.N_d)
    a, b = tf / (tf + plant.dt), kd / (tf + plant.dt)
    M = np.zeros((m + 3, m + 3))
    M[:m, :m] = Ad + np.outer(Bd, -(kp + b) * C)
    M[:m, m] = Bd
    M[:m, m + 1] = Bd * a
    M[:m, m + 2] = Bd * b
    M[m, :m] = -ki * plant.dt * C
    M[m, m] = 1.0
    M[m + 1, :m] = -b * C
    M[m + 1, m + 1] = a
    M[m + 1, m + 2] = b
    M[m + 2, :m] = C
    full = float(np.max(np.abs(np.linalg.eigvals(M))))
    M_pd = np.delete(np.delete(M, m, axis=0), m, axis=1)
    return float(np.max(np.abs(np.linalg.eigvals(M_pd)))), full


def used_pairs(schedule_row, J_L: float, event, dt: float) -> np.ndarray:
    """Unique (K_p, K_i, K_d, J_L) pairs: each sample's gains with every inertia active during its period."""
    n = len(schedule_row)
    t = np.arange(n) * dt
    J_before = np.full(n, J_L)
    rows = [np.column_stack([schedule_row, J_before])]
    for ev in _as_tuple(event):
        if ev.kind != "payload":
            continue
        # The switch happens at the first substep start at or after t_d.
        last_substep = t + dt - dt / SUBSTEPS
        before = t < ev.t_d
        after = last_substep >= ev.t_d
        rows = [np.column_stack([schedule_row[before], np.full(before.sum(), J_L)]),
                np.column_stack([schedule_row[after], np.full(after.sum(), J_L * ev.factor)])]
    return np.unique(np.concatenate(rows), axis=0)


def frozen_stable(schedule_row, J_L: float, event, plant_row: Plant) -> bool:
    cache: dict[float, tuple] = {}
    for kp, ki, kd, J in used_pairs(schedule_row, J_L, event, plant_row.dt):
        if J not in cache:
            cache[J] = _linear_plant(float(J), plant_row)
        pd, full = radii(*cache[J], (kp, ki, kd), plant_row)
        if not (pd <= 1.0 - plant_row.radius_margin and full < 1.0 + plant_row.full_radius_tol):
            return False
    return True


# --- section 5.1 pass rule --------------------------------------------------------------


PARTS = ("diverged", "unsettled", "stable", "rise_ok", "settle_ok", "overshoot_ok", "e_ss_ok", "peak_ok", "recovery_ok")


def _meets(m, i_spec: dict) -> tuple[bool, bool, bool, bool]:
    t_r, t_s, os_, e_ss = (float(a[0]) for a in m[:4])
    return (
        t_r <= i_spec["T_r_max"], t_s <= i_spec["T_s_max"],
        os_ <= i_spec["OS_max"], e_ss <= i_spec["e_ss_max"],
    )


def pass_rule(t, y, spec: dict, events: list, stable: np.ndarray, hold_peak: float) -> dict:
    """Brief 5.1, per row. Returns PARTS flags plus 'passed', each (batch,).

    No event or an event during the move: Part A's envelope on the whole
    record. Event while holding: the envelope on the samples up to t_d; from
    t_d on, peak |y - A| <= hold_peak |A|, back in the ±2% band within T_s_max
    of t_d and staying, and the whole-record steady-state error within limit.
    Divergence and unsettled come from the whole record and are checked first.
    """
    batch = len(y)
    amp = np.asarray(spec["A"], dtype=float)
    whole = step_metrics(t, y, amp)
    out = {name: np.zeros(batch, dtype=bool) for name in PARTS}
    out["diverged"], out["unsettled"] = whole[4].copy(), whole[5].copy()
    out["stable"] = np.asarray(stable, dtype=bool).copy()
    out["peak_ok"][:] = True
    out["recovery_ok"][:] = True
    for i in range(batch):
        if out["diverged"][i]:
            out["peak_ok"][i] = out["recovery_ok"][i] = False
            continue
        s = {k: float(np.asarray(v)[i]) for k, v in spec.items()}
        ev = events[i]
        if isinstance(ev, tuple):
            raise ValueError("the 5.1 rule here is written for at most one event")
        if ev is None or ev.timing == "during_move":
            m = tuple(a[i:i + 1] for a in whole)
            ok = _meets(m, s)
            unsettled = bool(whole[5][i])
        else:
            pre = t <= ev.t_d
            m = step_metrics(t[pre], y[i:i + 1, pre], amp[i:i + 1])
            ok = list(_meets(m, s))
            unsettled = bool(m[5][0]) or bool(whole[5][i])
            ok[3] = ok[3] and float(whole[3][i]) <= s["e_ss_max"]
            post = t >= ev.t_d
            z = y[i:i + 1, post] / amp[i]
            out["peak_ok"][i] = float(np.max(np.abs(z - 1.0))) <= hold_peak
            t_exit, ends_out = _last_exit(t[post], z)
            out["recovery_ok"][i] = (not ends_out[0]) and float(t_exit[0]) - ev.t_d <= s["T_s_max"]
        out["rise_ok"][i], out["settle_ok"][i], out["overshoot_ok"][i], out["e_ss_ok"][i] = ok
        out["settle_ok"][i] &= not unsettled
    out["passed"] = (
        ~out["diverged"] & ~out["unsettled"] & out["stable"] & out["rise_ok"] & out["settle_ok"]
        & out["overshoot_ok"] & out["e_ss_ok"] & out["peak_ok"] & out["recovery_ok"]
    )
    return out


# --- seeded comparison cases ------------------------------------------------------------


@dataclass(frozen=True)
class Cases:
    split_index: np.ndarray   # validation split row
    J_L: np.ndarray           # kg·m²
    tau_ext: np.ndarray       # N·m, held from t = 0
    tau_hat: np.ndarray       # N·m, initial estimate
    ff_on: np.ndarray         # bool
    spec: dict                # T_r_max, T_s_max, OS_max, A, e_ss_max, each (batch,)
    base_gains: np.ndarray    # (batch, 3), oracle gains from the Part A tags
    schedule: np.ndarray      # (batch, n, 3) per-sample gains
    shape: list
    events: list              # Event or None
    draws: list               # randomization dict or None


def _feasible_rows() -> list[dict]:
    with TAGS.open() as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    return [r for r in rows if r["passed"] == "True"]


def _decision_devs(shape: str, n_dec: int, T_s_max: float, period_s: float, rng) -> np.ndarray:
    dev = np.zeros((n_dec, 3))
    if shape == "step":
        dev[int(rng.integers(1, n_dec)):] = rng.uniform(-LOG_DEV_MAX, LOG_DEV_MAX, 3)
    elif shape == "walk":
        dev[1:] = np.cumsum(rng.uniform(-WALK_STEP, WALK_STEP, (n_dec - 1, 3)), axis=0)
    elif shape == "kpkd_ramp":
        j0 = int(rng.integers(1, n_dec // 2))
        j1 = int(rng.integers(j0 + 1, n_dec))
        target = rng.uniform(-LOG_DEV_MAX, LOG_DEV_MAX, 2)
        ramp = np.clip((np.arange(n_dec) - j0) / (j1 - j0), 0.0, 1.0)
        dev[:, 0], dev[:, 2] = ramp * target[0], ramp * target[1]
    elif shape == "holding_switch":
        j = min(int(math.ceil(T_s_max / period_s)) + int(rng.integers(0, 10)), n_dec - 1)
        dev[j:] = rng.uniform(-LOG_DEV_MAX, LOG_DEV_MAX, 3)
    elif shape != "constant":
        raise ValueError(shape)
    return np.clip(dev, -LOG_DEV_MAX, LOG_DEV_MAX)


def _event(T_s_max: float, horizon: float, rated: float, bounds: dict, rng) -> Event | None:
    """At most one event, drawn from the brief's 4.2 rules and the yaml bounds."""
    if rng.uniform() < P_NO_EVENT:
        return None
    kind = ("torque_step", "payload", "impact")[int(rng.integers(3))]
    timing = ("during_move", "holding")[int(rng.integers(2))]
    if timing == "during_move":
        hi = T_s_max
        lo = min(bounds["during_move_start_s"], hi)
    else:
        lo, hi = T_s_max, horizon - bounds["holding_end_margin_s"]
    t_d = float(rng.uniform(lo, hi))
    if kind == "torque_step":
        f = bounds["torque_fraction_max"]
        return Event(kind, t_d, timing, float(rng.uniform(-f, f)) * rated, 1.0, 0.0, 0.0)
    if kind == "payload":
        lo_f, hi_f = np.log(bounds["inertia_factor_min"]), np.log(bounds["inertia_factor_max"])
        return Event(kind, t_d, timing, 0.0, float(np.exp(rng.uniform(lo_f, hi_f))), 0.0, 0.0)
    f = bounds["impact_fraction_max"]
    pulse = float(rng.uniform(-f, f)) * rated
    dur = float(rng.uniform(bounds["impact_duration_min_s"], bounds["impact_duration_max_s"]))
    return Event(kind, t_d, timing, 0.0, 1.0, pulse, dur)


def _draw(ranges: dict, rng) -> dict:
    out = {}
    for name in RANDOM_FIELDS:
        lo, hi = (float(v) for v in ranges[name])
        out[name] = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if name in LOG_UNIFORM_FIELDS \
            else float(rng.uniform(lo, hi))
    return out


def make_cases(n_cases: int, seed: int) -> Cases:
    plant = load_plant()
    adaptive = yaml.safe_load(ADAPTIVE_YAML.read_text())
    bounds, ranges = adaptive["disturbances"], adaptive["randomization"]
    period = int(bounds["decision_period"])
    rng = np.random.default_rng(seed)
    rows = _feasible_rows()
    pick = np.sort(rng.choice(len(rows), size=n_cases, replace=False))
    rows = [rows[int(i)] for i in pick]
    data = np.load(SPLIT)
    idx = np.array([int(r["case"]) for r in rows])
    spec = {k: np.asarray(data[k], dtype=float)[idx] for k in ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")}
    J_L = np.asarray(data["J_L"], dtype=float)[idx]
    tau_ext = np.asarray(data["tau_ext"], dtype=float)[idx]
    base = np.array([[float(r[k]) for k in ("K_p", "K_i", "K_d")] for r in rows])
    n = int(round(plant.horizon / plant.dt)) + 1
    n_dec = int(math.ceil(n / period))
    which = np.minimum(np.arange(n) // period, n_dec - 1)
    rated = rated_torque(plant)
    schedule = np.empty((n_cases, n, 3))
    shapes, events, draws = [], [], []
    ff_on = np.zeros(n_cases, dtype=bool)
    tau_hat = tau_ext.copy()
    for i in range(n_cases):
        shape = SHAPES[i % len(SHAPES)]
        dev = _decision_devs(shape, n_dec, spec["T_s_max"][i], period * plant.dt, rng)
        schedule[i] = (base[i] * np.exp(dev))[which]
        shapes.append(shape)
        events.append(_event(spec["T_s_max"][i], plant.horizon, rated, bounds, rng))
        draws.append(_draw(ranges, rng) if rng.uniform() < P_RANDOMIZED else None)
        ff_on[i] = rng.uniform() < P_FEEDFORWARD
        if ff_on[i] and rng.uniform() < P_NOISY_ESTIMATE:
            tau_hat[i] = tau_ext[i] * max(1.0 + ESTIMATE_NOISE * rng.standard_normal(), 1e-3)
    return Cases(idx, J_L, tau_ext, tau_hat, ff_on, spec, base, schedule, shapes, events, draws)


def run_cases(cases: Cases, root: Path = ROOT) -> dict:
    """Independent response and pass flags for every case."""
    base = load_plant(root / "configs" / "plant_sumitomo_final.yaml")
    hold_peak = float(yaml.safe_load((root / "configs" / "part_b" / "adaptive.yaml").read_text())
                      ["disturbances"]["hold_peak_fraction"])
    plant = randomize(base, cases.draws)
    i_ff = np.where(cases.ff_on, feedforward(cases.tau_hat, plant), 0.0)
    t, y, i_cmd = simulate(cases.schedule, cases.J_L, cases.spec["A"], cases.tau_ext, cases.events, i_ff, plant)
    stable = np.array([
        frozen_stable(cases.schedule[i], float(cases.J_L[i]), cases.events[i], row(plant, i))
        for i in range(len(cases.J_L))
    ])
    parts = pass_rule(t, y, cases.spec, cases.events, stable, hold_peak)
    passed = parts.pop("passed")
    return {"t": t, "y": y, "i_cmd": i_cmd, "passed": passed, "parts": parts}


def certificate_cases(n_cases: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Gain pairs (previous, next) for the certificate comparison, from oracle gains."""
    rng = np.random.default_rng(seed + 1)
    rows = _feasible_rows()
    pick = rng.choice(len(rows), size=n_cases, replace=True)
    prev = np.array([[float(rows[int(i)][k]) for k in ("K_p", "K_i", "K_d")] for i in pick])
    step = rng.uniform(-0.25, 0.25, (n_cases, 3))
    step[rng.uniform(size=n_cases) < 0.1] = 0.0   # some unchanged pairs
    return prev, prev * np.exp(step)
