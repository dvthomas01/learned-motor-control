"""B6 rigid-body pole placement. Declared before any test-split evaluation."""

import copy
import inspect
from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import expm

from gaingen.baselines.pole_placement import (
    load_pole_placement_config,
    load_pole_placement_extension,
    pole_placement_gains,
)
from gaingen.baselines.zn import linear_zn_config, pid_closed_loop
from gaingen.metrics import compute_metrics
from gaingen.sim import simulate_step
from tests.conftest import REPO_ROOT


def test_shipped_grid_is_the_declared_nine():
    pp = load_pole_placement_config(REPO_ROOT / "configs" / "baselines.yaml")
    assert pp.alphas == (2.0, 4.0, 8.0)
    assert pp.margins == (1.0, 1.2, 1.5)
    assert pp.rise_coeff == pytest.approx(1.8)
    assert pp.settle_nepers == pytest.approx(4.0)


def test_extension_grid_is_the_declared_nine():
    ext = load_pole_placement_extension(REPO_ROOT / "configs" / "baselines.yaml")
    assert ext.alpha == pytest.approx(4.0)
    assert ext.margins == (1.5, 2.0, 3.0)
    assert ext.os_factors == (1.0, 0.5, 0.25)


def test_gains_match_the_rigid_body_formula(cfg):
    J_L = np.array([0.05])
    OS, T_r, T_s = np.array([0.13]), np.array([0.2]), np.array([0.5])
    alpha, margin = 4.0, 1.2
    zeta = -np.log(0.13) / np.sqrt(np.pi**2 + np.log(0.13) ** 2)
    omega = margin * max(1.8 / 0.2, 4.0 / (zeta * 0.5))
    J_tot = 0.05 + cfg.plant.J_m * cfg.plant.N**2
    kT = cfg.plant.K_t * cfg.plant.N * cfg.plant.eta
    raw = np.array([
        J_tot * (1.0 + 2.0 * zeta * alpha) * omega**2 / kT,
        J_tot * alpha * omega**3 / kT,
        J_tot * (2.0 * zeta + alpha) * omega / kT,
    ])
    expected = np.clip(raw, cfg.gain_ranges.low, cfg.gain_ranges.high)
    gains, clipped = pole_placement_gains(
        J_L, T_r, T_s, OS, cfg, alpha=alpha, margin=margin,
    )
    np.testing.assert_allclose(gains[0], expected)
    assert clipped.shape == (1, 3)
    assert bool(clipped[0].any()) == bool(np.any(raw != expected))


def test_viscous_friction_does_not_enter_and_torque_is_not_an_input(cfg):
    plant = copy.copy(cfg.plant)
    object.__setattr__(plant, "b_m", cfg.plant.b_m * 50.0)
    object.__setattr__(plant, "b_L", cfg.plant.b_L * 50.0)
    twin = copy.copy(cfg)
    object.__setattr__(twin, "plant", plant)
    args = dict(
        J_L_hat=np.array([0.02, 0.2]),
        T_r_max=np.array([0.1, 0.3]),
        T_s_max=np.array([0.4, 0.8]),
        OS_max=np.array([0.05, 0.2]),
        alpha=2.0,
        margin=1.0,
    )
    a, _ = pole_placement_gains(cfg=cfg, **args)
    b, _ = pole_placement_gains(cfg=twin, **args)
    np.testing.assert_array_equal(a, b)
    assert "tau" not in inspect.signature(pole_placement_gains).parameters


def _designed_poles(OS: float, T_r: float, T_s: float, alpha: float, margin: float, formula):
    """Continuous design poles, rad/s. Output-side rigid body, ideal PID."""
    log_os = np.log(OS)
    zeta = -log_os / np.sqrt(np.pi**2 + log_os**2)
    omega = margin * max(formula.rise_coeff / T_r, formula.settle_nepers / (zeta * T_s))
    wd = omega * np.sqrt(1.0 - zeta**2)
    poles = np.array([-zeta * omega + 1j * wd, -zeta * omega - 1j * wd, -alpha * omega])
    return zeta, omega, poles


def _match_poles(designed: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """Absolute error (rad/s) pairing each designed pole with its nearest measured pole."""
    left = list(measured)
    err = []
    for pole in designed:
        i = min(range(len(left)), key=lambda k: abs(left[k] - pole))
        err.append(abs(left.pop(i) - pole))
    return np.asarray(err)


def _continuous_pid_metrics(J: float, gains: np.ndarray, plant, amplitude: float):
    """10–90% rise time (s) and overshoot of an ideal continuous PID on the rigid body.

    Derivative on the measurement, no filter. J is kg·m², gains are (K_p, K_i, K_d),
    amplitude is rad.
    """
    J_tot = J + plant.J_m * plant.N**2
    kT = plant.K_t * plant.N * plant.eta
    K_p, K_i, K_d = (float(v) for v in gains)
    A = np.array([
        [0.0, 1.0, 0.0],
        [-kT * K_p / J_tot, -kT * K_d / J_tot, kT / J_tot],
        [-K_i, 0.0, 0.0],
    ])
    B = np.array([0.0, kT * K_p / J_tot, K_i])
    dt = 1.0e-4
    M = np.zeros((4, 4))
    M[:3, :3] = A
    M[:3, 3] = B
    E = expm(M * dt)
    Ad, Bd = E[:3, :3], E[:3, 3]
    x = np.zeros(3)
    y = np.empty(20000)
    for k in range(len(y)):
        y[k] = x[0]
        x = Ad @ x + Bd * amplitude
    t = np.arange(len(y)) * dt
    z = y / amplitude

    def _cross(level: float) -> float:
        i = int(np.flatnonzero(z >= level)[0])
        return t[i - 1] + (level - z[i - 1]) / (z[i] - z[i - 1]) * dt

    return _cross(0.9) - _cross(0.1), float(max(z.max() - 1.0, 0.0))


def test_ideal_plant_poles_match_the_design_and_rise_tracks_it(cfg):
    """Rigid lossless plant, output-side frame.

    kT = K_t N eta (N·m/A) and J_tot = J_L + J_m N^2 (kg·m²). Nonidealities are
    off and k_s is high enough that the compliance poles sit well above the
    design. With a fast derivative filter the discrete eigenvalues match the
    three designed poles. The shipped filter keeps the oscillatory pair.

    Rise time is the continuous ideal-PID rise, not rise_coeff/omega. The PID
    zero makes the step faster than that second-order rule and pushes overshoot
    above OS_max. Overshoot is checked only to be above that target.
    """
    assert cfg.controller.feedback == "output"
    assert cfg.plant.torque_per_amp == pytest.approx(cfg.plant.K_t * cfg.plant.N * cfg.plant.eta)
    J_ref = cfg.plant.J_m * cfg.plant.N**2
    assert cfg.plant.J_m_reflected == pytest.approx(J_ref)

    # Compliance near 800 rad/s at the heaviest case: fast next to the loop, slow
    # next to the 1 kHz Nyquist, and damped so it does not ring into the step.
    J_heavy = 0.10
    J_eq = J_ref * J_heavy / (J_ref + J_heavy)
    omega_c = 800.0
    k_s = omega_c**2 * J_eq
    c_s = 2.0 * 0.7 * omega_c * J_eq
    rigid = replace(
        cfg.plant,
        friction=False, backlash=False, current_lag=False, voltage_limit=False,
        saturation=False, compliance=True, b_m=0.0, b_L=0.0, tau_c=0.0,
        k_s=k_s, c_s=c_s,
    )
    ideal = replace(cfg, plant=rigid, load_torque=None)
    sharp = replace(ideal, controller=replace(ideal.controller, N_d=1.0e4))
    formula = load_pole_placement_config()
    alpha, margin = 4.0, 1.0
    cases = (
        (0.02, 0.15, 0.50, 0.10),
        (0.05, 0.20, 0.60, 0.16),
        (0.10, 0.25, 0.80, 0.20),
    )
    dt = 1.0 / cfg.sim.control_rate_hz
    amplitude = 0.3
    for J, T_r, T_s, OS in cases:
        gains, clipped = pole_placement_gains(
            np.array([J]), np.array([T_r]), np.array([T_s]), np.array([OS]),
            ideal, alpha, margin, formula,
        )
        assert not clipped.any()
        _, omega, designed = _designed_poles(OS, T_r, T_s, alpha, margin, formula)
        # A fast derivative filter realizes all three designed poles. The shipped
        # N_d leaves the oscillatory pair in place and moves the real pole.
        for plant_cfg, which in ((sharp, "all"), (ideal, "pair")):
            M = pid_closed_loop(linear_zn_config(plant_cfg), J, gains[0])[0]
            measured = np.log(np.linalg.eigvals(M).astype(np.complex128)) / dt
            err = _match_poles(designed, measured)
            limit = 0.20 * np.abs(designed)
            if which == "pair":
                err, limit = err[:2], limit[:2]
            assert np.all(err < limit)
        resp = simulate_step(gains, np.array([J]), amplitude, ideal, tau_ext=0.0)
        met = compute_metrics(resp.t, resp.y, amplitude, resp.i_cmd, resp.i_applied, np.inf)
        assert not met.diverged[0]
        t_r_cont, os_cont = _continuous_pid_metrics(J, gains[0], ideal.plant, amplitude)
        assert met.t_r[0] == pytest.approx(t_r_cont, rel=0.15)
        # The zero, not a units error: both are well under the second-order rule.
        assert t_r_cont < 0.75 * formula.rise_coeff / omega
        assert met.overshoot[0] > OS
        assert os_cont > OS


def test_os_factor_retargets_the_damping_ratio(cfg):
    """c * OS_max is the overshoot the damping ratio is computed from."""
    J = np.array([0.05, 0.2])
    T_r = np.array([0.2, 0.3])
    T_s = np.array([0.5, 0.8])
    OS = np.array([0.20, 0.16])
    c = 0.5
    scaled, _ = pole_placement_gains(J, T_r, T_s, OS * c, cfg, alpha=4.0, margin=1.5)
    factored, _ = pole_placement_gains(J, T_r, T_s, OS, cfg, alpha=4.0, margin=1.5, os_factor=c)
    np.testing.assert_allclose(factored, scaled)
    with pytest.raises(ValueError):
        pole_placement_gains(J[:1], T_r[:1], T_s[:1], OS[:1], cfg, alpha=4.0, margin=1.5, os_factor=0.0)


def test_gains_outside_the_range_are_clipped(cfg):
    gains, clipped = pole_placement_gains(
        np.array([cfg.load.J_L_train_max]),
        np.array([0.02]), np.array([0.04]), np.array([0.01]),
        cfg, alpha=8.0, margin=1.5,
    )
    assert clipped[0].any()
    assert np.all(gains[0] >= cfg.gain_ranges.low)
    assert np.all(gains[0] <= cfg.gain_ranges.high)
