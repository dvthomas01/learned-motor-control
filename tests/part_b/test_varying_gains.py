"""Time-varying gains stay off the Part A kernel, and gain changes are bumpless."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from gaingen.adaptive.schedule import bumpless_deriv, expand_decisions
from gaingen.adaptive.sim import constant_schedule, simulate_schedule
from gaingen.controller import pid_scalar
from gaingen.sim import simulate_step


def test_fixed_gain_path_matches_a_constant_schedule(cfg):
    gains = np.array([[32.0, 95.0, 2.1], [10.0, 1.0, 0.4]])
    J_L = np.array([0.05, 0.02])
    amplitude = np.array([0.5, -0.3])
    fixed = simulate_step(gains, J_L, amplitude, cfg)
    n = len(fixed.t)
    varying = simulate_schedule(constant_schedule(gains, n), J_L, amplitude, cfg)[0]
    np.testing.assert_array_equal(varying.y, fixed.y)
    np.testing.assert_array_equal(varying.i_cmd, fixed.i_cmd)
    np.testing.assert_array_equal(varying.x_final, fixed.x_final)


def test_decisions_are_held_for_the_configured_period():
    decisions = np.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])
    schedule = expand_decisions(decisions, n_samples=5, decision_period=2)
    expected = np.array([
        [1.0, 2.0, 3.0],
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
        [4.0, 5.0, 6.0],
        [4.0, 5.0, 6.0],
    ])
    np.testing.assert_array_equal(schedule[0], expected)


def test_changing_ki_does_not_jump_the_command():
    dt = 0.001
    N_d = 20.0
    integral, deriv, y_prev = 0.2, -0.05, 0.1
    y = 0.1  # zero measurement increment
    u_lo, _, _ = pid_scalar(integral, deriv, y_prev, 0.4, y, 30.0, 10.0, 2.0, dt, N_d, np.inf)
    u_hi, _, _ = pid_scalar(integral, deriv, y_prev, 0.4, y, 30.0, 80.0, 2.0, dt, N_d, np.inf)
    assert u_lo == u_hi


def test_kp_or_kd_change_keeps_the_filtered_rate(cfg):
    dt = cfg.sim.dt_control
    N_d = cfg.controller.N_d
    # Build a nonzero derivative state with a real measurement increment.
    integral, deriv, y_prev = 0.0, 0.0, 0.0
    _, _, deriv = pid_scalar(integral, deriv, y_prev, 0.5, 0.02, 20.0, 5.0, 1.5, dt, N_d, np.inf)
    assert deriv != 0.0
    kd_prev, kp_prev = 1.5, 20.0
    rate_before = -deriv / kd_prev
    for kp, kd in ((40.0, 1.5), (20.0, 4.0), (8.0, 0.4)):
        state = bumpless_deriv(deriv, kd_prev, kp, kd, N_d, dt)
        _, _, deriv_out = pid_scalar(0.0, state, 0.02, 0.5, 0.02, kp, 5.0, kd, dt, N_d, np.inf)
        rate_after = -deriv_out / kd
        np.testing.assert_allclose(rate_after, rate_before, rtol=0.0, atol=1e-12)


def test_payload_step_conserves_load_angular_momentum(cfg):
    plant = replace(
        cfg.plant,
        friction=False, compliance=False, saturation=False,
        current_lag=False, voltage_limit=False, backlash=False,
        b_m=0.0, b_L=0.0,
    )
    short = replace(cfg, plant=plant, sim=replace(cfg.sim, horizon_s=cfg.sim.dt_control))
    n = short.sim.n_steps + 1
    assert n == 2
    J0, J1, omega0 = 0.05, 0.10, 2.0
    gains = np.array([[[4.0, 0.0, 0.2], [4.0, 0.0, 0.2]]])
    state = np.array([[0.0, 0.0, 0.01, omega0]])
    resp = simulate_schedule(
        gains, np.array([J1]), 0.01, short,
        J_profile=np.full((1, n), J1),
        initial_state=state,
        J_consistent=np.array([J0]),
    )[0]
    assert resp.x_final[0, 3] == omega0 * J0 / J1
