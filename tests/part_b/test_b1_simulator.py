"""B1 simulator extensions: feedforward, timing windows, randomization, analytic checks."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gaingen.adaptive.disturbances import (
    DURING_MOVE, HOLDING, IMPACT, PAYLOAD, TORQUE_STEP,
    DisturbanceEvent, apply_event, load_disturbance_config, sample_episode_event, sample_event,
)
from gaingen.adaptive.feedforward import feedforward_current
from gaingen.adaptive.randomization import (
    load_randomization_config, randomized_config, sample_plant_draws,
)
from gaingen.adaptive.sim import constant_schedule, simulate_schedule
from gaingen.config import compliance_mode, load_config, rated_output_torque

ROOT = Path(__file__).resolve().parents[2]
ADAPTIVE_YAML = ROOT / "configs" / "part_b" / "adaptive.yaml"
PRIMARY = ROOT / "configs" / "plant_sumitomo_final.yaml"


@pytest.fixture
def primary():
    return load_config(PRIMARY)


def _rule_gains(cfg, J_L, bandwidth, ki_over_kp):
    """Rigid-body PD at the given bandwidth (rad/s) and damping 0.7, plus K_i = ratio * K_p."""
    J = J_L + cfg.plant.J_m_reflected
    k_a = cfg.plant.torque_per_amp
    kp = J * bandwidth**2 / k_a
    kd = 2.0 * 0.7 * J * bandwidth / k_a
    return np.array([[kp, ki_over_kp * kp, kd]])


def test_ki_change_leaves_the_command_on_that_sample_unchanged(primary):
    gains = _rule_gains(primary, 0.05, 30.0, 5.0)
    n = primary.sim.n_steps + 1
    base = constant_schedule(gains, n)
    changed = base.copy()
    changed[:, 500:, 1] *= 8.0
    a = simulate_schedule(base, np.array([0.05]), 0.4, primary)[0]
    b = simulate_schedule(changed, np.array([0.05]), 0.4, primary)[0]
    np.testing.assert_array_equal(a.i_cmd[:, :501], b.i_cmd[:, :501])
    assert not np.array_equal(a.i_cmd[:, 501:], b.i_cmd[:, 501:])


def test_zero_feedforward_is_bit_identical_to_no_feedforward(primary):
    gains = _rule_gains(primary, 0.05, 30.0, 5.0)
    n = primary.sim.n_steps + 1
    tau = np.full((1, n), 5.0)
    a = simulate_schedule(constant_schedule(gains, n), np.array([0.05]), 0.4, primary, tau_profile=tau)[0]
    b = simulate_schedule(
        constant_schedule(gains, n), np.array([0.05]), 0.4, primary, tau_profile=tau, i_ff=np.zeros(1),
    )[0]
    np.testing.assert_array_equal(a.y, b.y)
    np.testing.assert_array_equal(a.i_cmd, b.i_cmd)


def test_torque_step_with_pd_only_settles_at_the_analytic_error(primary):
    """K_i = 0, no feedforward. Holding needs current -tau / (K_t N eta), so e = -tau / (K_t N eta K_p)."""
    plant = replace(primary.plant, friction=False)
    cfg = replace(primary, plant=plant)
    gains = _rule_gains(cfg, 0.05, 30.0, 0.0)
    n = cfg.sim.n_steps + 1
    t = np.arange(n) * cfg.sim.dt_control
    tau_step = 0.2 * rated_output_torque(cfg)
    event = DisturbanceEvent(TORQUE_STEP, 0.3, DURING_MOVE, tau_step, 1.0, 0.0, 0.0)
    inertia, torque = apply_event(event, t, 0.05, 0.0)
    resp = simulate_schedule(
        constant_schedule(gains, n), np.array([0.05]), 0.4, cfg,
        tau_profile=torque[None], J_profile=inertia[None],
    )[0]
    expected_error = -tau_step / (cfg.plant.torque_per_amp * gains[0, 0])
    error = 0.4 - resp.y[0, -1]
    np.testing.assert_allclose(error, expected_error, rtol=1e-4)


def test_impact_changes_momentum_by_the_pulse_integral(primary):
    plant = replace(
        primary.plant, friction=False, compliance=False, saturation=False,
        current_lag=False, voltage_limit=False, backlash=False, b_m=0.0, b_L=0.0,
    )
    cfg = replace(primary, plant=plant, sim=replace(primary.sim, horizon_s=0.3))
    n = cfg.sim.n_steps + 1
    t = np.arange(n) * cfg.sim.dt_control
    event = DisturbanceEvent(IMPACT, 0.1, DURING_MOVE, 0.0, 1.0, 30.0, 0.012)
    inertia, torque = apply_event(event, t, 0.05, 0.0)
    gains = np.array([[1e-9, 0.0, 0.0]])
    resp = simulate_schedule(
        constant_schedule(gains, n), np.array([0.05]), 0.01, cfg,
        tau_profile=torque[None], J_profile=inertia[None],
    )[0]
    J_tot = 0.05 + plant.J_m_reflected
    # The last sample is not integrated, so its torque does not count. The
    # near-zero PID still adds a tiny motor impulse, counted from i_applied.
    dt = cfg.sim.dt_control
    pulse_impulse = float(np.sum(torque[:-1]) * dt)
    motor_impulse = float(np.sum(resp.i_applied[0, :-1]) * dt * plant.torque_per_amp)
    assert pulse_impulse > 0.0 and abs(motor_impulse) < 1e-6 * pulse_impulse
    np.testing.assert_allclose(J_tot * resp.x_final[0, 3], pulse_impulse + motor_impulse, rtol=1e-12)


def test_exact_feedforward_holds_the_load_and_the_integrator_settles_near_zero(primary):
    # Fast enough that the tanh-friction creep finishes inside the 2 s horizon.
    gains = _rule_gains(primary, 0.05, 60.0, 10.0)
    n = primary.sim.n_steps + 1
    tau = -0.25 * rated_output_torque(primary)
    torque = np.full((1, n), tau)
    i_ff = feedforward_current(np.array([tau]), primary)
    np.testing.assert_allclose(i_ff * primary.plant.torque_per_amp, -tau)
    with_ff, ctrl_ff = simulate_schedule(
        constant_schedule(gains, n), np.array([0.05]), 0.4, primary, tau_profile=torque, i_ff=i_ff,
    )
    without, ctrl_none = simulate_schedule(
        constant_schedule(gains, n), np.array([0.05]), 0.4, primary, tau_profile=torque,
    )
    hold = float(i_ff[0])
    # Without feedforward the integrator carries the holding current.
    np.testing.assert_allclose(ctrl_none[0, 0], hold, rtol=1e-3)
    # With it, the integrator ends near zero and the command is the feedforward.
    assert abs(ctrl_ff[0, 0]) < 1e-3 * abs(hold)
    np.testing.assert_allclose(with_ff.i_cmd[0, -1], hold, rtol=1e-3)
    assert abs(0.4 - with_ff.y[0, -1]) < 0.01 * 0.4


def test_batched_and_single_runs_match_with_events(primary):
    n = primary.sim.n_steps + 1
    t = np.arange(n) * primary.sim.dt_control
    J = np.array([0.05, 0.2])
    gains = np.vstack([_rule_gains(primary, 0.05, 30.0, 5.0), _rule_gains(primary, 0.2, 20.0, 5.0)])
    events = [
        DisturbanceEvent(PAYLOAD, 0.6, HOLDING, 0.0, 1.7, 0.0, 0.0),
        DisturbanceEvent(IMPACT, 0.2, DURING_MOVE, 0.0, 1.0, -20.0, 0.01),
    ]
    profiles = [apply_event(e, t, j, 1.0) for e, j in zip(events, J)]
    inertia = np.stack([p[0] for p in profiles])
    torque = np.stack([p[1] for p in profiles])
    i_ff = feedforward_current(np.array([1.0, 1.0]), primary)
    amplitude = np.array([0.4, -0.6])
    batch = simulate_schedule(
        constant_schedule(gains, n), J, amplitude, primary,
        tau_profile=torque, J_profile=inertia, i_ff=i_ff,
    )[0]
    for row in range(2):
        single = simulate_schedule(
            constant_schedule(gains[row:row + 1], n), J[row:row + 1], amplitude[row:row + 1], primary,
            tau_profile=torque[row:row + 1], J_profile=inertia[row:row + 1], i_ff=i_ff[row:row + 1],
        )[0]
        np.testing.assert_array_equal(batch.y[row], single.y[0])
        np.testing.assert_array_equal(batch.i_cmd[row], single.i_cmd[0])


def test_event_timing_windows_follow_the_config(primary):
    dcfg = replace(load_disturbance_config(ADAPTIVE_YAML), enabled=True, torque_step=True, payload=True, impact=True)
    rng = np.random.default_rng(3)
    horizon = primary.sim.horizon_s
    for _ in range(300):
        during = sample_event(0.5, horizon, primary, dcfg, rng, timing=DURING_MOVE)
        assert dcfg.during_move_start_s <= during.t_d <= 0.5
        holding = sample_event(0.5, horizon, primary, dcfg, rng, timing=HOLDING)
        assert 0.5 <= holding.t_d <= horizon - dcfg.holding_end_margin_s


def test_episode_draw_has_the_declared_no_event_rate(primary):
    dcfg = replace(load_disturbance_config(ADAPTIVE_YAML), enabled=True, torque_step=True, payload=True, impact=True)
    rng = np.random.default_rng(5)
    draws = [sample_episode_event(0.4, primary.sim.horizon_s, primary, dcfg, rng) for _ in range(4000)]
    none = sum(d is None for d in draws) / len(draws)
    assert abs(none - dcfg.no_event_probability) < 0.02
    kinds = [d.kind for d in draws if d is not None]
    for kind in (TORQUE_STEP, PAYLOAD, IMPACT):
        assert abs(kinds.count(kind) / len(kinds) - 1.0 / 3.0) < 0.03
    timings = [d.timing for d in draws if d is not None]
    assert abs(timings.count(HOLDING) / len(timings) - 0.5) < 0.03


def test_disabled_events_never_draw(primary):
    dcfg = load_disturbance_config(ADAPTIVE_YAML)
    assert dcfg.enabled is False
    rng = np.random.default_rng(0)
    assert all(sample_episode_event(0.4, 2.0, primary, dcfg, rng) is None for _ in range(50))


def test_no_event_profiles_are_constant(primary):
    t = np.arange(5) * 0.001
    inertia, torque = apply_event(None, t, 0.05, 0.3)
    np.testing.assert_array_equal(inertia, np.full(5, 0.05))
    np.testing.assert_array_equal(torque, np.full(5, 0.3))


def test_randomization_draws_stay_in_range_and_reproduce(primary):
    rcfg = load_randomization_config(ADAPTIVE_YAML)
    a = sample_plant_draws(500, rcfg, np.random.default_rng(9))
    b = sample_plant_draws(500, rcfg, np.random.default_rng(9))
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])
    assert np.all((a["tau_c_factor"] >= rcfg.tau_c_factor[0]) & (a["tau_c_factor"] <= rcfg.tau_c_factor[1]))
    assert np.all((a["zeta_s"] >= rcfg.zeta_s[0]) & (a["zeta_s"] <= rcfg.zeta_s[1]))
    assert np.all((a["k_s_factor"] >= rcfg.k_s_factor[0]) & (a["k_s_factor"] <= rcfg.k_s_factor[1]))
    assert np.all((a["backlash_arcmin"] >= rcfg.backlash_arcmin[0]) & (a["backlash_arcmin"] <= rcfg.backlash_arcmin[1]))
    assert np.all((a["current_bw_factor"] >= rcfg.current_bw_factor[0]) & (a["current_bw_factor"] <= rcfg.current_bw_factor[1]))
    c = sample_plant_draws(500, rcfg, np.random.default_rng(10))
    assert not np.array_equal(a["k_s_factor"], c["k_s_factor"])


def test_randomized_config_applies_each_draw(primary):
    draw = {
        "tau_c_factor": 1.5, "zeta_s": 0.04, "k_s_factor": 0.8,
        "backlash_arcmin": 1.5, "current_bw_factor": 0.6,
    }
    out = randomized_config(primary, draw)
    p, q = primary.plant, out.plant
    assert q.tau_c == p.tau_c * 1.5
    assert q.k_s == p.k_s * 0.8
    assert q.current_bw == p.current_bw * 0.6
    np.testing.assert_allclose(q.lost_motion, 1.5 * np.pi / (180 * 60))
    _, zeta = compliance_mode(q, primary.load.J_L_nominal)
    np.testing.assert_allclose(zeta, 0.04, rtol=1e-12)
    np.testing.assert_array_equal(out.gain_ranges.low, primary.gain_ranges.low)
    np.testing.assert_array_equal(out.gain_ranges.high, primary.gain_ranges.high)
    assert out.zeta_s == 0.04
