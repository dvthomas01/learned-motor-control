"""Disturbance profiles and the pass rule. Events default off."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from gaingen.adaptive.criteria import disturbance_pass
from gaingen.adaptive.disturbances import (
    DURING_MOVE, HOLDING, IMPACT, PAYLOAD, TORQUE_STEP,
    DisturbanceEvent, apply_event, load_disturbance_config, sample_event,
)
from gaingen.adaptive.sim import constant_schedule, simulate_schedule
from gaingen.config import load_config, rated_output_torque
from gaingen.metrics import SETTLING_BAND
from gaingen.rewards import load_reward_config
from gaingen.sim import StepResponse, simulate_step
from gaingen.specs import Specs, load_spec_config
from gaingen.stability import closed_loop_radii, is_stable

ROOT = Path(__file__).resolve().parents[2]
ADAPTIVE_YAML = ROOT / "configs" / "part_b" / "adaptive.yaml"


def test_config_defaults_leave_every_event_off():
    cfg = load_disturbance_config(ADAPTIVE_YAML)
    assert cfg.enabled is False
    assert cfg.torque_step is False and cfg.payload is False and cfg.impact is False
    assert cfg.decision_period == 20
    assert cfg.hold_peak_fraction == 0.05


def test_constant_torque_matches_the_fixed_gain_simulator(cfg):
    gains = np.array([[32.0, 95.0, 2.1]])
    J_L = np.array([0.05])
    fixed = simulate_step(gains, J_L, 0.5, cfg, tau_ext=0.2)
    n = len(fixed.t)
    torque = np.full((1, n), 0.2)
    varying = simulate_schedule(constant_schedule(gains, n), J_L, 0.5, cfg, tau_profile=torque)[0]
    np.testing.assert_array_equal(varying.y, fixed.y)
    np.testing.assert_array_equal(varying.x_final, fixed.x_final)


def test_event_profiles_switch_at_the_declared_time(cfg):
    dcfg = replace(load_disturbance_config(ADAPTIVE_YAML), torque_step=True, payload=True, impact=True)
    t = np.array([0.0, 0.01, 0.02, 0.03])
    torque_event = DisturbanceEvent(TORQUE_STEP, 0.02, DURING_MOVE, 1.5, 1.0, 0.0, 0.0)
    _, torque = apply_event(torque_event, t, 0.05, 0.25)
    np.testing.assert_array_equal(torque, [0.25, 0.25, 1.75, 1.75])
    payload = DisturbanceEvent(PAYLOAD, 0.02, HOLDING, 0.0, 2.0, 0.0, 0.0)
    inertia, _ = apply_event(payload, t, 0.05, 0.0)
    np.testing.assert_array_equal(inertia, [0.05, 0.05, 0.10, 0.10])
    impact = DisturbanceEvent(IMPACT, 0.01, DURING_MOVE, 0.0, 1.0, -3.0, 0.015)
    _, pulse = apply_event(impact, t, 0.05, 0.0)
    np.testing.assert_array_equal(pulse, [0.0, -3.0, -3.0, 0.0])
    primary = load_config(ROOT / "configs" / "plant_sumitomo_final.yaml")
    drawn = sample_event(0.4, 2.0, primary, dcfg, np.random.default_rng(0), kind=IMPACT, timing=HOLDING)
    assert drawn.timing == HOLDING and drawn.t_d > 0.4
    assert abs(drawn.pulse_tau) <= dcfg.impact_fraction_max * rated_output_torque(primary) + 1e-12


def _specs(n, t_r=0.2, t_s=0.4, os=0.2, A=1.0):
    return Specs(
        T_r_max=np.full(n, t_r), T_s_max=np.full(n, t_s), OS_max=np.full(n, os),
        A=np.full(n, A), e_ss_max=np.full(n, 0.01 * A),
    )


def _response(y, dt=0.001):
    n = y.shape[1]
    t = np.arange(n) * dt
    zeros = np.zeros_like(y)
    return StepResponse(t=t, y=y, y_meas=y.copy(), i_cmd=zeros, i_applied=zeros, x_final=np.zeros((len(y), 4)))


def _reward():
    cfg = load_config(ROOT / "configs" / "plant.yaml")
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    return load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg), load_disturbance_config(ADAPTIVE_YAML)


def test_during_move_uses_the_original_envelope():
    reward, dcfg = _reward()
    # Reach 1.0 by 0.05 s and stay there. Rise and settling are inside the spec.
    y = np.ones((1, 500))
    y[0, :50] = np.linspace(0.0, 1.0, 50)
    event = DisturbanceEvent(TORQUE_STEP, 0.1, DURING_MOVE, 0.0, 1.0, 0.0, 0.0)
    assert disturbance_pass(_response(y), _specs(1), event, reward, dcfg, np.array([True]), np.inf)[0]
    y_bad = y.copy()
    y_bad[0, 200:] = 1.5
    assert not disturbance_pass(_response(y_bad), _specs(1), event, reward, dcfg, np.array([True]), np.inf)[0]


def test_holding_event_checks_the_record_before_and_the_recovery_after():
    reward, dcfg = _reward()
    y = np.ones((1, 800))
    y[0, :40] = np.linspace(0.0, 1.0, 40)
    specs = _specs(1, t_s=0.1)
    event = DisturbanceEvent(TORQUE_STEP, 0.5, HOLDING, 0.0, 1.0, 0.0, 0.0)
    # 4% of A, then back inside the band well before T_s_max.
    y[0, 501:530] = 1.04
    ok = disturbance_pass(_response(y), specs, event, reward, dcfg, np.array([True]), np.inf)
    assert ok[0]
    y_peak = y.copy()
    y_peak[0, 520] = 1.0 + dcfg.hold_peak_fraction + 0.02
    assert not disturbance_pass(_response(y_peak), specs, event, reward, dcfg, np.array([True]), np.inf)[0]
    y_late = y.copy()
    y_late[0, 700:] = 1.0 + 2.0 * SETTLING_BAND
    assert not disturbance_pass(_response(y_late), specs, event, reward, dcfg, np.array([True]), np.inf)[0]


def test_fixed_gains_still_use_the_part_a_stability_check(cfg):
    gains = np.array([[32.0, 95.0, 2.1]])
    radii = closed_loop_radii(cfg, np.array([0.05]), gains)
    assert is_stable(radii, cfg).shape == (1,)
