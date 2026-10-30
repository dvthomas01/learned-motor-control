"""Output-side load torque. Default zero must not change a sample.

tau_ext is N·m on the output side, constant from t = 0. It is an argument of
the step, not a plant field. Positive torque accelerates the load in the
positive direction, the same sign as the shaft torque.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from gaingen.baselines.zn import linear_zn_config
from gaingen.controller import pid_scalar
from gaingen.plant import deriv_scalar, pack, rk4_scalar
from gaingen.sim import simulate_step
from gaingen.stability import closed_loop_radii

# Derivative gain (A·s/rad) used only so the rigid Ki=0 loop settles inside the horizon.
_SETTLE_KD = 2.0
# Load inertia (kg·m²) heavy enough that an overload does not diverge in 2 s.
_OVERLOAD_J_L = 5.0
# Torque (N·m) past the output torque the motor can make at i_max.
_OVERLOAD_MARGIN = 1.0


def _flags_off(cfg, *, compliance: bool, saturation: bool):
    """Friction, backlash, voltage limit, and current lag off. Compliance and saturation as asked."""
    plant = replace(
        cfg.plant,
        friction=False,
        compliance=compliance,
        saturation=saturation,
        backlash=False,
        voltage_limit=False,
        current_lag=False,
    )
    return replace(cfg, plant=plant)


def test_omitted_torque_matches_explicit_zero_bitwise(cfg):
    gains = np.array([[32.0, 95.0, 2.1], [10.0, 1.0, 0.5]])
    J_L = np.array([0.05, 0.2])
    omitted = simulate_step(gains, J_L, 0.5, cfg)
    scalar = simulate_step(gains, J_L, 0.5, cfg, tau_ext=0.0)
    zeros = simulate_step(gains, J_L, 0.5, cfg, tau_ext=np.zeros(len(J_L)))
    for other in (scalar, zeros):
        np.testing.assert_array_equal(other.y, omitted.y)
        np.testing.assert_array_equal(other.x_final, omitted.x_final)
        np.testing.assert_array_equal(other.i_applied, omitted.i_applied)


def test_scalar_rk4_explicit_zero_matches_omitted(cfg):
    p = pack(cfg.plant)
    state = (0.01, -0.2, 0.003, 0.4, 1.25, 0.05, p, cfg.sim.dt_sub)
    assert rk4_scalar(*state) == rk4_scalar(*state, 0.0)


def test_load_torque_adds_to_both_couplings(cfg):
    """Rest, zero current: alpha_L = tau_ext / J_L (compliance) or / J_tot (rigid)."""
    J_L = 0.05
    tau_ext = 1.0  # N·m, output side
    compliant = pack(_flags_off(cfg, compliance=True, saturation=False).plant)
    d_c = deriv_scalar(0.0, 0.0, 0.0, 0.0, 0.0, J_L, compliant, tau_ext)
    assert d_c[3] == pytest.approx(tau_ext / J_L)
    assert d_c[1] == pytest.approx(0.0, abs=1e-15)

    rigid_plant = _flags_off(cfg, compliance=False, saturation=False).plant
    d_r = deriv_scalar(0.0, 0.0, 0.0, 0.0, 0.0, J_L, pack(rigid_plant), tau_ext)
    J_tot = J_L + rigid_plant.J_m * rigid_plant.N * rigid_plant.N
    assert d_r[3] == pytest.approx(tau_ext / J_tot)
    assert d_r[1] == pytest.approx(rigid_plant.N * d_r[3])


def test_steady_state_error_matches_held_load_formula(cfg):
    """Ki = 0 and the listed nonlinearities off: A - y_ss = -tau_ext / (K_t N eta K_p)."""
    lin = _flags_off(cfg, compliance=False, saturation=False)
    p = lin.plant
    kp = 20.0
    gains = np.array([[kp, 0.0, _SETTLE_KD], [kp, 0.0, _SETTLE_KD]])
    J_L = np.array([0.02, 0.2])
    amplitude = np.array([0.4, -0.3])
    tau_ext = np.array([0.8, -1.2])  # N·m, output side
    resp = simulate_step(gains, J_L, amplitude, lin, tau_ext=tau_ext)
    y_ss = resp.y[:, -200:].mean(axis=1)
    expected = -tau_ext / (p.K_t * p.N * p.eta * kp)
    np.testing.assert_allclose(amplitude - y_ss, expected, atol=1e-4, rtol=0.0)
    np.testing.assert_allclose(resp.x_final[:, [1, 3]], 0.0, atol=1e-3)


def test_anti_windup_stops_integrator_when_load_exceeds_current_limit(cfg):
    sat = _flags_off(cfg, compliance=False, saturation=True)
    p = sat.plant
    holding = p.K_t * p.i_max * p.N * p.eta  # N·m, output side, at ±i_max
    tau_ext = -(holding + _OVERLOAD_MARGIN)
    kp, ki, kd = 8.0, 30.0, 0.5
    gains = np.array([[kp, ki, kd]])
    J_L = np.array([_OVERLOAD_J_L])
    amplitude = 0.5
    resp = simulate_step(gains, J_L, amplitude, sat, tau_ext=tau_ext)

    dt = sat.sim.dt_control
    integral = 0.0
    deriv = 0.0
    y_prev = 0.0
    grew = False
    froze_after_growth = False
    for k in range(resp.y_meas.shape[1]):
        meas = float(resp.y_meas[0, k])
        if k == 0:
            y_prev = meas
        u, new_integral, deriv = pid_scalar(
            integral, deriv, y_prev, amplitude, meas, kp, ki, kd, dt, sat.controller.N_d, p.i_max
        )
        assert u == resp.i_cmd[0, k]
        error = amplitude - meas
        winding_up = abs(u) > p.i_max and np.sign(error) == np.sign(u)
        if (not winding_up) and error > 0.0 and new_integral > integral:
            grew = True
        if winding_up:
            assert new_integral == integral
            froze_after_growth = froze_after_growth or grew
        y_prev = meas
        integral = new_integral
    assert grew
    assert froze_after_growth
    assert np.all(np.isfinite(resp.y))
    # The held load pulls the output past the step and the current stays past i_max.
    assert resp.y[0, -1] < amplitude
    assert abs(resp.i_cmd[0, -1]) > p.i_max
    assert np.sign(resp.i_cmd[0, -1]) == np.sign(amplitude - resp.y[0, -1])


def test_energy_and_passivity_hold_at_zero_torque(cfg):
    from tests import test_plant

    test_plant.test_energy_conserved_without_input_or_damping(cfg)
    test_plant.test_energy_non_increasing_with_losses_and_no_input(cfg)


def test_closed_loop_radii_ignore_load_torque(cfg):
    gains = np.array([[32.0, 95.0, 2.1]])
    J_L = np.array([0.05])
    before = closed_loop_radii(cfg, J_L, gains)
    quiet = simulate_step(gains, J_L, 0.5, cfg, tau_ext=0.0)
    loaded = simulate_step(gains, J_L, 0.5, cfg, tau_ext=1.5)
    after = closed_loop_radii(linear_zn_config(cfg), J_L, gains)
    assert not np.array_equal(quiet.y, loaded.y)
    np.testing.assert_array_equal(before.pd, after.pd)
    np.testing.assert_array_equal(before.full, after.full)
