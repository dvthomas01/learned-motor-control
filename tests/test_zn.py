from dataclasses import replace

import numpy as np
import pytest

from gaingen.baselines.zn import (
    closed_loop_radius,
    discretize,
    linear_plant,
    linear_zn_config,
    load_zn_config,
    pid_closed_loop,
    pid_closed_loop_radius,
    sweep_ultimate,
    ultimate_from_frequency,
    zn_gains,
)
from gaingen.plant import derivatives
from gaingen.sim import simulate_step
from tests.conftest import REPO_ROOT


@pytest.fixture
def zcfg():
    return load_zn_config(REPO_ROOT / "configs" / "baselines.yaml")


@pytest.fixture
def lin(cfg):
    return linear_zn_config(cfg)


def test_config(zcfg):
    assert (zcfg.kp, zcfg.ki, zcfg.kd) == (0.6, 1.2, 0.075)


def test_linear_config_turns_off_saturation_friction_backlash_and_voltage(cfg, lin):
    assert not lin.plant.saturation and not lin.plant.friction
    assert not lin.plant.backlash and not lin.plant.voltage_limit
    assert lin.plant.compliance == cfg.plant.compliance
    assert lin.plant.current_lag == cfg.plant.current_lag
    restored = replace(
        lin.plant,
        saturation=cfg.plant.saturation,
        friction=cfg.plant.friction,
        backlash=cfg.plant.backlash,
        voltage_limit=cfg.plant.voltage_limit,
    )
    assert restored == cfg.plant
    assert lin.sim == cfg.sim and lin.controller == cfg.controller


def test_linear_plant_matches_plant_derivatives(lin):
    A, B, C = linear_plant(lin, 0.05)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 4))
    u = rng.normal(size=20)
    expected = derivatives(x, u, np.full(20, 0.05), lin.plant)
    np.testing.assert_allclose(x @ A.T + np.outer(u, B), expected, rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(C, [0.0, 0.0, 1.0, 0.0])


def test_discretization_matches_simulator_under_p_control(lin):
    # P-only loop with the exact ZOH model reproduces the RK4 simulator step response.
    K_p, J_L, A_step = 5.0, 0.05, 0.3
    Ad, Bd, C = discretize(lin, J_L)
    resp = simulate_step(np.array([[K_p, 0.0, 0.0]]), np.array([J_L]), A_step, lin)
    x = np.zeros(4)
    y = []
    for _ in range(len(resp.t)):
        y.append(C @ x)
        x = Ad @ x + Bd * (K_p * (A_step - C @ x))
    np.testing.assert_allclose(y, resp.y[0], atol=1e-8)


def test_ultimate_gain_is_the_stability_boundary(lin):
    K_u, T_u, _ = ultimate_from_frequency(lin, 0.05, n_points=200000)
    assert K_u > 0 and T_u > 0
    assert closed_loop_radius(lin, 0.05, 0.999 * K_u) < 1.0
    assert closed_loop_radius(lin, 0.05, 1.001 * K_u) > 1.0


def test_ultimate_period_matches_closed_loop_pole_angle(lin):
    K_u, T_u, _ = ultimate_from_frequency(lin, 0.05, n_points=200000)
    Ad, Bd, C = discretize(lin, 0.05)
    poles = np.linalg.eigvals(Ad - K_u * np.outer(Bd, C))
    p = poles[np.argmax(np.abs(poles))]
    dt = 1.0 / lin.sim.control_rate_hz
    assert 2 * np.pi * dt / abs(np.angle(p)) == pytest.approx(T_u, rel=1e-3)


def test_pid_closed_loop_matches_simulator(lin):
    # Full discrete PID (derivative on measurement, filtered) on the linear plant vs RK4 sim.
    gains = np.array([60.0, 40.0, 1.5])
    J_L, A_step = 0.05, 0.3
    M, N_r, out = pid_closed_loop(lin, J_L, gains)
    # 40 RK4 substeps: the remaining gap is RK4 error (falls 16x per substep doubling).
    fine = replace(lin, sim=replace(lin.sim, substeps=40))
    resp = simulate_step(gains[None], np.array([J_L]), A_step, fine)
    s = np.zeros(M.shape[0])
    y = []
    for _ in range(len(resp.t)):
        y.append(out @ s)
        s = M @ s + N_r * A_step
    np.testing.assert_allclose(y, resp.y[0], atol=5e-9)


def test_pid_radius_reduces_to_p_only(lin):
    K = 20.0
    r_pid = pid_closed_loop_radius(lin, 0.05, np.array([K, 0.0, 0.0]))
    assert r_pid == pytest.approx(closed_loop_radius(lin, 0.05, K), abs=1e-9)


def test_zn_rule(zcfg):
    np.testing.assert_allclose(zn_gains(10.0, 0.2, zcfg), [6.0, 60.0, 0.15])


def test_sweep_agrees_with_frequency_response(lin, zcfg):
    K_u, T_u, _ = ultimate_from_frequency(lin, 0.05, n_points=zcfg.frequency_points)
    K_s, T_s = sweep_ultimate(lin, 0.05, K_u, zcfg)
    assert K_s == pytest.approx(K_u, rel=0.02)
    assert T_s == pytest.approx(T_u, rel=0.05)
