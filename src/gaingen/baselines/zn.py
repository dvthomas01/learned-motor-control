"""B1 Ziegler-Nichols: closed-loop ultimate-gain tuning on the nominal load.

Linear plant for tuning (Dami 2026-10-26): saturation and Coulomb friction off;
compliance, viscous damping, and the discrete control loop kept. With those off
the dynamics are exactly linear, so A and B are read off plant.derivatives
instead of a second copy of the physics.

K_u and T_u come from the zero-order-hold discrete loop K_p G(z) at its first
phase crossover (-180 deg): K_u = 1 / |G|, T_u = 2 pi / omega. A P-only
simulation sweep on the same linear plant cross-checks both. The classic rule
then gives K_p = 0.6 K_u, K_i = 1.2 K_u / T_u, K_d = 0.075 K_u T_u, used for
every test case even if outside the policy's gain ranges.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml
from scipy.linalg import expm
from scipy.optimize import brentq

from gaingen.config import Config, _get, _positive
from gaingen.plant import derivatives
from gaingen.sim import simulate_step

DEFAULT_BASELINES_PATH = Path(__file__).resolve().parents[3] / "configs" / "baselines.yaml"


@dataclass(frozen=True)
class ZNConfig:
    kp: float
    ki: float
    kd: float
    frequency_points: int
    sweep_horizon_s: float
    sweep_steps: int
    sweep_bracket: tuple[float, float]


def load_zn_config(path: str | Path = DEFAULT_BASELINES_PATH) -> ZNConfig:
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping at top level")
    rule = _get(raw, "zn", "rule")
    sweep = _get(raw, "zn", "sweep")
    if not isinstance(rule, dict) or not isinstance(sweep, dict):
        raise ValueError("zn.rule and zn.sweep must be mappings")
    points = _get(raw, "zn", "frequency_points")
    steps = _get({"sweep": sweep}, "sweep", "bisection_steps")
    for name, v in (("frequency_points", points), ("sweep.bisection_steps", steps)):
        if not isinstance(v, int) or isinstance(v, bool) or v < 2:
            raise ValueError(f"zn.{name} must be an integer >= 2, got {v!r}")
    bracket = _get({"sweep": sweep}, "sweep", "bracket")
    if not (isinstance(bracket, list) and len(bracket) == 2 and 0 < bracket[0] < 1 < bracket[1]):
        raise ValueError(f"zn.sweep.bracket must be [lo, hi] with 0 < lo < 1 < hi, got {bracket!r}")
    r = {"rule": rule}
    return ZNConfig(
        kp=_positive(r, "rule", "kp"), ki=_positive(r, "rule", "ki"), kd=_positive(r, "rule", "kd"),
        frequency_points=points,
        sweep_horizon_s=_positive({"sweep": sweep}, "sweep", "horizon_s"),
        sweep_steps=steps,
        sweep_bracket=(float(bracket[0]), float(bracket[1])),
    )


def linear_zn_config(cfg: Config) -> Config:
    """Friction, saturation, backlash, and voltage limit off. Current lag stays if it was on."""
    return replace(
        cfg,
        plant=replace(cfg.plant, saturation=False, friction=False, backlash=False, voltage_limit=False),
    )


def linear_plant(lin: Config, J_L: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Continuous (A, B, C): x' = A x + B i, y = C x = theta_L. lin must have friction and saturation off.

    Mechanical state is 4. When current_lag is on, a fifth state is the applied
    current with i_dot = current_bw * (i_cmd - i).
    """
    if lin.plant.friction or lin.plant.saturation:
        raise ValueError("linear_plant needs friction and saturation off (use linear_zn_config)")
    J = np.full(4, J_L)
    A = derivatives(np.eye(4), np.zeros(4), J, lin.plant).T
    B = derivatives(np.zeros((1, 4)), np.ones(1), J[:1], lin.plant)[0]
    if lin.controller.feedback == "motor":
        C = np.array([1.0 / lin.plant.N, 0.0, 0.0, 0.0])
    else:
        C = np.array([0.0, 0.0, 1.0, 0.0])
    if not lin.plant.current_lag:
        return A, B, C
    wc = float(lin.plant.current_bw)
    if not (np.isfinite(wc) and wc > 0.0):
        raise ValueError("current_lag is on: plant.current_bw must be positive")
    A5 = np.zeros((5, 5))
    A5[:4, :4] = A
    A5[:4, 4] = B
    A5[4, 4] = -wc
    B5 = np.zeros(5)
    B5[4] = wc
    C5 = np.zeros(5)
    C5[:4] = C
    return A5, B5, C5


def discretize(lin: Config, J_L: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact zero-order-hold (Ad, Bd, C) at the control period."""
    A, B, C = linear_plant(lin, J_L)
    n = A.shape[0]
    dt = 1.0 / lin.sim.control_rate_hz
    M = np.zeros((n + 1, n + 1))
    M[:n, :n], M[:n, n] = A, B
    E = expm(M * dt)
    return E[:n, :n], E[:n, n], C


def closed_loop_radius(lin: Config, J_L: float, K_p: float) -> float:
    """Spectral radius of the discrete P-only loop at gain K_p (A/rad)."""
    Ad, Bd, C = discretize(lin, J_L)
    return float(np.max(np.abs(np.linalg.eigvals(Ad - K_p * np.outer(Bd, C)))))


def pid_closed_loop(lin: Config, J_L: float, gains: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Discrete closed loop of the PID in gaingen.controller on the linear plant (no saturation, so no windup).

    State s = [x (4), I, D, y_prev]; s[k+1] = M s[k] + N_r r, y = out @ s. gains (K_p, K_i, K_d).
    """
    Ad, Bd, C = discretize(lin, J_L)
    n = Ad.shape[0]
    kp, ki, kd = (float(v) for v in gains)
    dt = 1.0 / lin.sim.control_rate_hz
    tf = kd / (kp * lin.controller.N_d)
    a, b = tf / (tf + dt), kd / (tf + dt)
    # u = kp r - (kp + b) C x + I + a D + b y_prev
    u_x, u_I, u_D, u_y, u_r = -(kp + b) * C, 1.0, a, b, kp
    M = np.zeros((n + 3, n + 3))
    M[:n, :n] = Ad + np.outer(Bd, u_x)
    M[:n, n], M[:n, n + 1], M[:n, n + 2] = Bd * u_I, Bd * u_D, Bd * u_y
    M[n, :n], M[n, n] = -ki * dt * C, 1.0
    M[n + 1, :n], M[n + 1, n + 1], M[n + 1, n + 2] = -b * C, a, b
    M[n + 2, :n] = C
    N_r = np.zeros(n + 3)
    N_r[:n], N_r[n] = Bd * u_r, ki * dt
    out = np.zeros(n + 3)
    out[:n] = C
    return M, N_r, out


def pid_closed_loop_radius(lin: Config, J_L: float, gains: np.ndarray) -> float:
    """Spectral radius of the linear discrete PID loop. With K_i = 0 the (uncontrollable) integrator is dropped."""
    M = pid_closed_loop(lin, J_L, gains)[0]
    if gains[1] == 0:
        n = M.shape[0] - 3
        M = np.delete(np.delete(M, n, axis=0), n, axis=1)
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def ultimate_from_frequency(lin: Config, J_L: float, n_points: int) -> tuple[float, float, list[tuple[float, float]]]:
    """(K_u A/rad, T_u s, all crossings [(omega rad/s, gain margin A/rad)]) from the first -180 deg crossing."""
    Ad, Bd, C = discretize(lin, J_L)
    dt = 1.0 / lin.sim.control_rate_hz
    lam, V = np.linalg.eig(Ad)
    residues = (C @ V) * np.linalg.solve(V, Bd)

    def G(w):
        z = np.exp(1j * np.asarray(w) * dt)
        return np.sum(residues / (z[..., None] - lam), axis=-1)

    w = np.linspace(0.0, np.pi / dt, n_points + 1)[1:-1]
    g = G(w)
    phase = np.unwrap(np.angle(g))
    # Crossings of odd multiples of pi: k = floor((phase + pi) / 2 pi) changes between grid points.
    k = np.floor((phase + np.pi) / (2 * np.pi))
    crossings = []
    for i in np.flatnonzero(np.diff(k) != 0):
        target = 2 * np.pi * max(k[i], k[i + 1]) - np.pi
        f = lambda x: phase[i] + np.angle(G(x) / g[i]) - target
        wc = brentq(f, w[i], w[i + 1], xtol=1e-12)
        crossings.append((float(wc), float(1.0 / abs(G(wc)))))
    if not crossings:
        raise RuntimeError("no phase crossover below Nyquist; the P-only loop has no ultimate gain")
    wc, K_u = crossings[0]
    return K_u, 2 * np.pi / wc, crossings


def zn_gains(K_u: float, T_u: float, zcfg: ZNConfig) -> np.ndarray:
    """Classic Ziegler-Nichols PID gains (K_p, K_i, K_d)."""
    return np.array([zcfg.kp * K_u, zcfg.ki * K_u / T_u, zcfg.kd * K_u * T_u])


def oscillation(t: np.ndarray, y: np.ndarray, ref: float) -> tuple[float, float]:
    """(growth rate 1/s, period s) of y - ref over the second half of t, from peaks between zero crossings."""
    half = t >= t[-1] / 2
    tt, z = t[half], y[half] - ref
    zc = np.flatnonzero(np.diff(np.signbit(z)))
    if len(zc) < 4:
        return -np.inf, np.nan
    peaks_t, peaks = [], []
    for a, b in zip(zc[:-1], zc[1:]):
        k = a + 1 + np.argmax(np.abs(z[a + 1:b + 1]))
        peaks_t.append(tt[k])
        peaks.append(abs(z[k]))
    rate = np.polyfit(peaks_t, np.log(peaks), 1)[0]
    period = 2.0 * np.mean(np.diff(tt[zc]))
    return float(rate), float(period)


def sweep_ultimate(lin: Config, J_L: float, K_ref: float, zcfg: ZNConfig, amplitude: float = 0.1) -> tuple[float, float]:
    """(K_u, T_u) from P-only simulations on the linear plant: bisect K_p on the oscillation growth sign.

    K_ref (A/rad) sets the bracket [lo, hi] * K_ref. amplitude (rad) is irrelevant for a linear plant.
    """
    sim_cfg = replace(lin, sim=replace(lin.sim, horizon_s=zcfg.sweep_horizon_s))

    def rate_period(K):
        r = simulate_step(np.array([[K, 0.0, 0.0]]), np.array([J_L]), amplitude, sim_cfg)
        return oscillation(r.t, r.y[0], amplitude)

    lo, hi = zcfg.sweep_bracket[0] * K_ref, zcfg.sweep_bracket[1] * K_ref
    if rate_period(lo)[0] >= 0 or rate_period(hi)[0] <= 0:
        raise RuntimeError("sweep bracket does not contain the stability boundary")
    for _ in range(zcfg.sweep_steps):
        mid = np.sqrt(lo * hi)
        if rate_period(mid)[0] > 0:
            hi = mid
        else:
            lo = mid
    K_u = np.sqrt(lo * hi)
    return float(K_u), rate_period(K_u)[1]
