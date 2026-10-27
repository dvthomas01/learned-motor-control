from dataclasses import replace

import numpy as np
import pytest

from gaingen.baselines.oracle import evaluate, load_oracle_config
from gaingen.baselines.zn import linear_plant, linear_zn_config, pid_closed_loop_radius
from gaingen.config import FRICTION_STIFFNESS_LIMIT, friction_slope_output, friction_stiffness, variant_config
from gaingen.controller import normalized_from_gains
from gaingen.rewards import load_reward_config
from gaingen.sim import simulate_step
from gaingen.specs import Specs, load_spec_config
from tests.conftest import REPO_ROOT


@pytest.fixture
def spec_cfg(cfg):
    return load_spec_config(REPO_ROOT / "configs" / "specs.yaml", cfg)


@pytest.fixture
def rcfg(spec_cfg):
    return load_reward_config(REPO_ROOT / "configs" / "rewards.yaml", spec_cfg)


def test_default_feedback_is_output(cfg):
    assert cfg.controller.feedback == "output"


def test_friction_slope_at_output_is_N_squared_tau_c_over_omega_eps(cfg):
    p = cfg.plant
    assert friction_slope_output(p) == pytest.approx(p.N**2 * p.tau_c / p.omega_eps)
    assert friction_slope_output(p) == pytest.approx(125.0)


def test_variant_config_keeps_stiffness_strictly_below_limit(cfg):
    default = friction_stiffness(cfg.plant, cfg.sim)
    assert default < FRICTION_STIFFNESS_LIMIT
    for factor in (0.25, 0.5, 2.0, 4.0):
        v = variant_config(cfg, omega_eps_factor=factor)
        s = friction_stiffness(v.plant, v.sim)
        assert s < FRICTION_STIFFNESS_LIMIT
        assert v.plant.omega_eps == pytest.approx(cfg.plant.omega_eps * factor)
        if factor < 1.0:
            assert v.sim.dt_sub < cfg.sim.dt_sub
            assert v.sim.substeps > cfg.sim.substeps
        else:
            assert v.sim.substeps == cfg.sim.substeps


def test_variant_config_does_not_raise_the_stiffness_limit(cfg):
    tight = variant_config(cfg, omega_eps_factor=0.25)
    assert friction_stiffness(tight.plant, tight.sim) < FRICTION_STIFFNESS_LIMIT


def test_variant_config_scales_c_s_only(cfg):
    v = variant_config(cfg, c_s_factor=2.0)
    assert v.plant.c_s == pytest.approx(2.0 * cfg.plant.c_s)
    assert v.plant.omega_eps == cfg.plant.omega_eps
    assert v.sim.substeps == cfg.sim.substeps


def test_motor_feedback_measures_theta_m_over_N(cfg):
    motor = replace(cfg, controller=replace(cfg.controller, feedback="motor"))
    gains = np.array([[80.0, 1.0, 2.0]])
    J_L, A = np.array([0.05]), 0.3
    r = simulate_step(gains, J_L, A, motor)
    # Compliance: motor and load angles differ, so the controller must not see theta_L.
    assert np.max(np.abs(r.y_meas - r.y)) > 1e-4
    assert r.x_final[0, 0] / cfg.plant.N == pytest.approx(r.y_meas[0, -1], abs=1e-12)
    out = simulate_step(gains, J_L, A, cfg)
    assert out.y_meas[0, -1] == pytest.approx(out.y[0, -1], abs=1e-12)


def test_motor_feedback_matches_output_when_rigid(cfg):
    rigid = replace(cfg, plant=replace(cfg.plant, compliance=False, friction=False, saturation=False))
    motor = replace(rigid, controller=replace(rigid.controller, feedback="motor"))
    gains = np.array([[20.0, 5.0, 0.5]])
    J_L, A = np.array([0.05]), 0.3
    a, b = simulate_step(gains, J_L, A, rigid), simulate_step(gains, J_L, A, motor)
    np.testing.assert_allclose(a.y, b.y, atol=1e-12)
    np.testing.assert_allclose(b.y_meas, b.y, atol=1e-12)


def test_linear_plant_C_follows_feedback(cfg):
    lin = linear_zn_config(cfg)
    _, _, C_out = linear_plant(lin, 0.05)
    np.testing.assert_array_equal(C_out, [0.0, 0.0, 1.0, 0.0])
    motor = replace(lin, controller=replace(lin.controller, feedback="motor"))
    _, _, C_m = linear_plant(motor, 0.05)
    np.testing.assert_allclose(C_m, [1.0 / cfg.plant.N, 0.0, 0.0, 0.0])


def test_stability_constraint_caps_unstable_passing_gains(cfg, spec_cfg, rcfg):
    # B2 bin-2 gains meet the reference spec at the bin center on the nonlinear plant
    # but the frictionless linear loop is unstable (M3 diagnostic).
    s = Specs(T_r_max=np.array([0.133]), T_s_max=np.array([0.4]), OS_max=np.array([0.13]),
              A=np.array([0.57]), e_ss_max=np.array([0.0057]))
    gains = np.array([[88.19355441661008, 0.033220499921394704, 2.325335445541761]])
    action = normalized_from_gains(gains, cfg.gain_ranges)
    J_L = np.array([0.05])
    free, _ = evaluate(action, s, J_L, cfg, rcfg, 1.0)
    constrained, _ = evaluate(action, s, J_L, cfg, rcfg, 1.0, require_linear_stability=True)
    rad = pid_closed_loop_radius(linear_zn_config(cfg), 0.05, gains[0])
    assert rad >= 1.0
    assert free[0, 0] >= 1.0
    assert constrained[0, 0] < 1.0
