"""Time-varying gains stay off the Part A kernel, and gain changes are bumpless."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from gaingen.adaptive.schedule import bumpless_switch, expand_decisions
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


def test_kp_or_kd_change_keeps_the_filtered_rate_and_the_command(cfg):
    """On a still switch sample the rate and the command both match the old gains (moving case: test_b1_fixes)."""
    dt = cfg.sim.dt_control
    N_d = cfg.controller.N_d
    # Build a nonzero derivative state with a real measurement increment.
    _, _, deriv = pid_scalar(0.0, 0.0, 0.0, 0.5, 0.02, 20.0, 5.0, 1.5, dt, N_d, np.inf)
    assert deriv != 0.0
    kp_prev, kd_prev = 20.0, 1.5
    u_old, _, old_out = pid_scalar(0.0, deriv, 0.02, 0.5, 0.02, kp_prev, 5.0, kd_prev, dt, N_d, np.inf)
    rate_old = -old_out / kd_prev
    for kp, kd in ((40.0, 1.5), (20.0, 4.0), (8.0, 0.4)):
        integral, state = bumpless_switch(0.0, deriv, 0.02, 0.5, 0.02, kp_prev, kd_prev, kp, kd, N_d, dt)
        u_new, _, deriv_out = pid_scalar(integral, state, 0.02, 0.5, 0.02, kp, 5.0, kd, dt, N_d, np.inf)
        np.testing.assert_allclose(-deriv_out / kd, rate_old, rtol=1e-12)
        np.testing.assert_allclose(u_new, u_old, rtol=1e-12)


def test_bumpless_switch_is_continuous_at_no_change(cfg):
    dt = cfg.sim.dt_control
    N_d = cfg.controller.N_d
    assert bumpless_switch(0.2, 0.37, 0.01, 0.5, 0.01, 20.0, 1.5, 20.0, 1.5, N_d, dt) == (0.2, 0.37)
    near = bumpless_switch(0.2, 0.37, 0.01, 0.5, 0.01, 20.0, 1.5, 20.0 * (1 + 1e-9), 1.5, N_d, dt)
    np.testing.assert_allclose(near, (0.2, 0.37), rtol=1e-7)


def test_chunk_boundary_applies_the_transfer(cfg):
    """A chunk told the previous gains matches one long schedule that switches at that sample."""
    gains_a = np.array([[20.0, 5.0, 1.5]])
    gains_b = np.array([[40.0, 5.0, 0.6]])
    n = cfg.sim.n_steps + 1
    k = 300
    long = np.concatenate([np.repeat(gains_a[:, None], k, axis=1), np.repeat(gains_b[:, None], n - k, axis=1)], axis=1)
    whole = simulate_schedule(long, np.array([0.05]), 0.4, cfg)[0]
    first_cfg = replace(cfg, sim=replace(cfg.sim, horizon_s=k * cfg.sim.dt_control))
    first, ctrl = simulate_schedule(
        np.repeat(gains_a[:, None], k, axis=1), np.array([0.05]), 0.4, first_cfg, integrate_last=True,
    )
    rest_cfg = replace(cfg, sim=replace(cfg.sim, horizon_s=(n - 1 - k) * cfg.sim.dt_control))
    rest, _ = simulate_schedule(
        np.repeat(gains_b[:, None], n - k, axis=1), np.array([0.05]), 0.4, rest_cfg,
        initial_state=first.x_final, controller_state=ctrl, fresh=False, previous_gains=gains_a,
    )
    np.testing.assert_array_equal(np.concatenate([first.y, rest.y], axis=1), whole.y)


@pytest.mark.parametrize("compliance", [False, True], ids=["rigid", "compliant"])
def test_payload_step_conserves_angular_momentum(cfg, compliance):
    """Rigid: (J_L + J_m N^2) omega_L is conserved and omega_m = N omega_L. Compliant: J_L omega_L, motor untouched."""
    plant = replace(
        cfg.plant,
        friction=False, compliance=compliance, saturation=False,
        current_lag=False, voltage_limit=False, backlash=False,
        b_m=0.0, b_L=0.0, c_s=0.0,
    )
    short = replace(cfg, plant=plant, sim=replace(cfg.sim, horizon_s=cfg.sim.dt_control))
    n = short.sim.n_steps + 1
    assert n == 2
    J0, J1, omega0 = 0.05, 0.10, 2.0
    gains = np.array([[[4.0, 0.0, 0.2], [4.0, 0.0, 0.2]]])
    state = np.array([[plant.N * 0.01, plant.N * omega0, 0.01, omega0]])
    states = np.zeros((1, n, 4))
    simulate_schedule(
        gains, np.array([J1]), 0.01, short,
        J_profile=np.full((1, n), J1),
        initial_state=state,
        J_consistent=np.array([J0]),
        states_out=states,
    )
    after = states[0, 0]
    if compliance:
        np.testing.assert_allclose(J1 * after[3], J0 * omega0, rtol=1e-15)
        np.testing.assert_array_equal(after[:3], state[0, :3])
    else:
        J_ref = plant.J_m_reflected
        np.testing.assert_allclose((J1 + J_ref) * after[3], (J0 + J_ref) * omega0, rtol=1e-12)
        np.testing.assert_allclose(after[1], plant.N * after[3], rtol=1e-12)
