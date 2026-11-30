"""B1 fixes found by the metrics audit and the xcheck cross-check (2026-11-29).

Bumpless gain change (CLAUDE_PART_B.md section 4.1): on the sample where K_p or
K_d changes, the command equals what the old gains would have produced, for any
controller and plant state, including a moving measurement. The derivative
state is re-encoded so the filtered rate matches the old filter's, and the
integrator absorbs what is left of the jump in the P and D terms.

Payload switch on a rigid plant: total reflected momentum is conserved and the
coupling omega_m = N omega_L holds after the switch.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gaingen.adaptive.schedule import bumpless_switch
from gaingen.adaptive.sim import constant_schedule, simulate_schedule
from gaingen.config import load_config
from gaingen.controller import pid_scalar

ROOT = Path(__file__).resolve().parents[2]
PRIMARY = ROOT / "configs" / "plant_sumitomo_final.yaml"
BASE = ROOT / "configs" / "plant.yaml"
J_L = 0.05
AMPLITUDE = 0.4
MOVING_K = 60       # control samples; the load is accelerating hard here
HOLDING_K = 1500    # control samples; well after settling

# (K_p factor, K_i factor, K_d factor) applied from the switch sample on.
KINDS = {
    "kp-up": (2.0, 1.0, 1.0),
    "kp-down": (0.5, 1.0, 1.0),
    "kd-up": (1.0, 1.0, 2.0),
    "kd-down": (1.0, 1.0, 0.5),
    "both": (0.5, 1.0, 3.0),
    "ki-and-kp": (1.5, 4.0, 1.0),
    "kd-to-zero": (1.0, 1.0, 0.0),
}


@pytest.fixture(scope="module")
def primary():
    return load_config(PRIMARY)


def _rule_gains(cfg, kd_scale=1.0):
    """Rigid-body PD at 40 rad/s, damping 0.7, K_i = 5 K_p (A/rad, A/(rad s), A s/rad)."""
    J = J_L + cfg.plant.J_m_reflected
    k_a = cfg.plant.torque_per_amp
    kp = J * 40.0**2 / k_a
    return np.array([[kp, 5.0 * kp, kd_scale * 2.0 * 0.7 * J * 40.0 / k_a]])


def _run(cfg, schedule, i_ff):
    resp, _ = simulate_schedule(schedule, np.array([J_L]), AMPLITUDE, cfg, i_ff=np.array([i_ff]))
    return resp


def _switch(base, k, factors):
    switched = base.copy()
    switched[:, k:, :] *= np.asarray(factors)
    return switched


@pytest.mark.parametrize("i_ff", [0.0, 0.3], ids=["no-ff", "ff"])
@pytest.mark.parametrize("k", [MOVING_K, HOLDING_K], ids=["moving", "holding"])
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_gain_switch_keeps_the_command_continuous(primary, kind, k, i_ff):
    n = primary.sim.n_steps + 1
    base = constant_schedule(_rule_gains(primary), n)
    old = _run(primary, base, i_ff)
    new = _run(primary, _switch(base, k, KINDS[kind]), i_ff)
    np.testing.assert_array_equal(new.y_meas[:, : k + 1], old.y_meas[:, : k + 1])
    if k == MOVING_K:
        assert abs(old.y_meas[0, k] - old.y_meas[0, k - 1]) > 1e-4
    np.testing.assert_allclose(new.i_cmd[0, k], old.i_cmd[0, k], rtol=1e-12, atol=1e-12)
    assert not np.array_equal(new.i_cmd[0, k + 1:], old.i_cmd[0, k + 1:])


@pytest.mark.parametrize("k", [MOVING_K, HOLDING_K], ids=["moving", "holding"])
def test_switch_from_zero_kd_keeps_the_command_continuous(primary, k):
    n = primary.sim.n_steps + 1
    base = constant_schedule(_rule_gains(primary, kd_scale=0.0), n)
    switched = base.copy()
    switched[:, k:, 2] = _rule_gains(primary)[0, 2]
    old = _run(primary, base, 0.0)
    new = _run(primary, switched, 0.0)
    np.testing.assert_allclose(new.i_cmd[0, k], old.i_cmd[0, k], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kp_factor, kd_factor", [(2.0, 1.0), (1.0, 2.0), (1.0, 0.5), (0.5, 3.0)])
def test_switch_keeps_the_filtered_rate_with_a_moving_measurement(primary, kp_factor, kd_factor):
    dt, N_d = primary.sim.dt_control, primary.controller.N_d
    kp, ki, kd = 20.0, 5.0, 1.5
    r, y_prev, y = 0.5, 0.010, 0.012   # rad; the measurement moves 2 mrad on the switch sample
    _, _, deriv = pid_scalar(0.0, 0.0, 0.0, r, y_prev, kp, ki, kd, dt, N_d, np.inf)
    integral = 0.2
    u_old, _, d_old = pid_scalar(integral, deriv, y_prev, r, y, kp, ki, kd, dt, N_d, np.inf)
    kp2, kd2 = kp * kp_factor, kd * kd_factor
    integral2, deriv2 = bumpless_switch(integral, deriv, y_prev, r, y, kp, kd, kp2, kd2, N_d, dt)
    u_new, _, d_new = pid_scalar(integral2, deriv2, y_prev, r, y, kp2, ki, kd2, dt, N_d, np.inf)
    np.testing.assert_allclose(-d_new / kd2, -d_old / kd, rtol=1e-12)
    np.testing.assert_allclose(u_new, u_old, rtol=1e-12)


def test_switch_without_a_pd_change_is_the_identity(primary):
    dt, N_d = primary.sim.dt_control, primary.controller.N_d
    out = bumpless_switch(0.2, 0.37, 0.01, 0.5, 0.012, 20.0, 1.5, 20.0, 1.5, N_d, dt)
    assert out == (0.2, 0.37)


def test_rigid_payload_switch_conserves_total_momentum_and_stays_rigid():
    cfg = load_config(BASE)
    plant = replace(cfg.plant, compliance=False, friction=False, saturation=False, b_m=0.0, b_L=0.0)
    short = replace(cfg, plant=plant, sim=replace(cfg.sim, horizon_s=cfg.sim.dt_control))
    J0, J1, omega_L = 0.05, 0.10, 2.0   # kg m^2, kg m^2, rad/s
    state = np.array([[0.0, plant.N * omega_L, 0.0, omega_L]])
    states = np.zeros((1, 2, 4))
    simulate_schedule(
        np.array([[[1e-12, 0.0, 0.0]] * 2]), np.array([J0]), 1e-3, short,
        J_profile=np.array([[J0, J1]]), initial_state=state, states_out=states,
    )
    before, after = states[0, 0], states[0, 1]
    J_m = plant.J_m_reflected
    np.testing.assert_allclose(after[1], plant.N * after[3], rtol=1e-12)
    np.testing.assert_allclose((J1 + J_m) * after[3], (J0 + J_m) * before[3], rtol=1e-9)
