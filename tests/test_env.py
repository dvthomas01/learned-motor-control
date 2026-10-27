import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from gaingen.controller import gains_from_normalized
from gaingen.env import GainGenEnv, normalize_context
from gaingen.metrics import metrics_from_response
from gaingen.rewards import hand_shaped_reward, spec_reward
from gaingen.sim import simulate_step
from gaingen.specs import Specs
from gaingen.stability import closed_loop_radii, is_stable


@pytest.fixture
def env(cfg):
    return GainGenEnv(cfg=cfg)


def _one_spec(T_r=0.1, T_s=0.4, OS=0.1, A=0.5):
    return Specs(T_r_max=np.array([T_r]), T_s_max=np.array([T_s]), OS_max=np.array([OS]),
                 A=np.array([A]), e_ss_max=np.array([0.01 * A]))


@pytest.mark.parametrize("reward", ["spec", "hand_shaped"])
def test_check_env_passes(cfg, reward):
    check_env(GainGenEnv(cfg=cfg, reward=reward), skip_render_check=True)


def test_check_env_passes_with_load_noise_and_sensor_noise(cfg):
    from dataclasses import replace

    noisy = replace(cfg, sensor=replace(cfg.sensor, noise=True))
    check_env(GainGenEnv(cfg=noisy, load_noise_std=0.1), skip_render_check=True)


def test_episode_is_one_step(env):
    env.reset(seed=0)
    _, reward, terminated, truncated, info = env.step(np.zeros(3, dtype=np.float32))
    assert terminated and not truncated
    assert isinstance(reward, float)


def test_reset_is_seeded(env, cfg):
    a, info_a = env.reset(seed=5)
    b, info_b = GainGenEnv(cfg=cfg).reset(seed=5)
    c, _ = env.reset(seed=6)
    np.testing.assert_array_equal(a, b)
    assert info_a["J_L"] == info_b["J_L"]
    assert not np.array_equal(a, c)


def test_training_observations_lie_in_unit_box(env):
    obs = np.array([env.reset(seed=s)[0] for s in range(500)])
    assert obs.dtype == np.float32 and obs.shape == (500, 5)
    assert np.all(np.abs(obs) <= 1.0 + 1e-6)


def test_context_normalization_maps_range_ends_to_unit_box(cfg, env):
    r, load = env.spec_cfg.ranges, cfg.load
    lo = Specs(np.array([r.T_r_max_lo]), np.array([r.T_s_max_lo]), np.array([r.OS_max_lo]),
               np.array([r.A_lo]), np.array([0.0]))
    hi = Specs(np.array([r.T_r_max_hi]), np.array([r.T_s_max_hi]), np.array([r.OS_max_hi]),
               np.array([r.A_hi]), np.array([0.0]))
    np.testing.assert_allclose(normalize_context(lo, np.array([load.J_L_train_min]), env.spec_cfg, cfg), -1.0)
    np.testing.assert_allclose(normalize_context(hi, np.array([load.J_L_train_max]), env.spec_cfg, cfg), 1.0)


def test_extrapolation_load_maps_outside_unit_box(cfg, env):
    # One decade below the training range lands half a range-width below -1, not clipped.
    span = np.log(cfg.load.J_L_train_max / cfg.load.J_L_train_min)
    J = cfg.load.J_L_train_min * np.exp(-0.5 * span)
    obs = normalize_context(_one_spec(), np.array([J]), env.spec_cfg, cfg)
    assert obs[0, 4] == pytest.approx(-2.0)


def test_case_far_outside_observation_space_is_rejected(env):
    with pytest.raises(ValueError, match="observation space"):
        env.reset(seed=0, options={"specs": _one_spec(), "J_L": 1e12})  # maps to about +13


def test_reward_equals_direct_computation(env, cfg):
    obs, info = env.reset(seed=3)
    action = np.array([0.3, -0.2, 0.1], dtype=np.float32)
    _, reward, _, _, step_info = env.step(action)

    gains = gains_from_normalized(action.astype(np.float64)[None], cfg.gain_ranges)
    s = info["specs"]
    resp = simulate_step(gains, np.array([info["J_L"]]), s.A, cfg)
    m = metrics_from_response(resp, s.A, cfg)
    stable = is_stable(closed_loop_radii(cfg, np.array([info["J_L"]]), gains), cfg)
    assert reward == pytest.approx(spec_reward(m, s, env.reward_cfg, stable=stable)[0], abs=0)
    np.testing.assert_allclose(step_info["gains"], gains[0])
    assert step_info["t_s"] == m.t_s[0]
    assert "radius" in step_info and "stable" in step_info
    assert step_info["stable"] == bool(stable[0])


def test_hand_shaped_reward_kind(cfg):
    env = GainGenEnv(cfg=cfg, reward="hand_shaped")
    _, info = env.reset(seed=3)
    action = np.zeros(3, dtype=np.float32)
    _, reward, _, _, _ = env.step(action)
    gains = gains_from_normalized(action.astype(np.float64)[None], cfg.gain_ranges)
    s = info["specs"]
    resp = simulate_step(gains, np.array([info["J_L"]]), s.A, cfg)
    m = metrics_from_response(resp, s.A, cfg)
    stable = is_stable(closed_loop_radii(cfg, np.array([info["J_L"]]), gains), cfg)
    assert reward == pytest.approx(hand_shaped_reward(resp.t, resp.y, m, s, env.reward_cfg, stable=stable)[0], abs=0)


def test_info_reports_spec_reward_and_pass_for_every_reward_kind(cfg):
    env = GainGenEnv(cfg=cfg, reward="hand_shaped")
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.zeros(3, dtype=np.float32))
    for key in ("passed", "spec_reward", "diverged", "unsettled", "never_rose", "sat_frac", "effort", "i_peak",
                "radius", "stable"):
        assert key in info


def test_options_fix_the_test_case(env):
    s = _one_spec(T_r=0.2, A=1.0)
    obs, info = env.reset(seed=0, options={"specs": s, "J_L": 0.123})
    assert info["J_L"] == 0.123 and info["J_L_hat"] == 0.123
    assert info["specs"].T_r_max[0] == 0.2


def test_load_estimate_noise_is_seeded_and_does_not_change_true_load(cfg):
    clean = GainGenEnv(cfg=cfg, load_noise_std=0.0)
    noisy = GainGenEnv(cfg=cfg, load_noise_std=0.1)
    _, ic = clean.reset(seed=11)
    _, i1 = noisy.reset(seed=11)
    _, i2 = GainGenEnv(cfg=cfg, load_noise_std=0.1).reset(seed=11)
    assert ic["J_L_hat"] == ic["J_L"]
    assert i1["J_L_hat"] != i1["J_L"]
    assert i1["J_L_hat"] == i2["J_L_hat"]


def test_load_noise_is_multiplicative_with_requested_std(cfg):
    env = GainGenEnv(cfg=cfg, load_noise_std=0.1)
    ratios = []
    for s in range(3000):
        _, info = env.reset(seed=s)
        ratios.append(info["J_L_hat"] / info["J_L"] - 1.0)
    assert np.std(ratios) == pytest.approx(0.1, rel=0.05)
    assert abs(np.mean(ratios)) < 0.01


def test_custom_load_sampler_is_used(cfg):
    env = GainGenEnv(cfg=cfg, load_sampler=lambda rng, n: np.full(n, 0.07))
    _, info = env.reset(seed=0)
    assert info["J_L"] == 0.07


def test_actions_outside_unit_box_are_clipped(env, cfg):
    env.reset(seed=1)
    _, _, _, _, info = env.step(np.array([5.0, -5.0, 0.0], dtype=np.float32))
    np.testing.assert_allclose(info["gains"][:2], [cfg.gain_ranges.high[0], cfg.gain_ranges.low[1]])


def test_step_before_reset_raises(cfg):
    with pytest.raises(RuntimeError, match="reset"):
        GainGenEnv(cfg=cfg).step(np.zeros(3, dtype=np.float32))


def test_unknown_reward_kind_raises(cfg):
    with pytest.raises(ValueError, match="reward"):
        GainGenEnv(cfg=cfg, reward="shaped")


def test_negative_load_noise_raises(cfg):
    with pytest.raises(ValueError, match="load_noise_std"):
        GainGenEnv(cfg=cfg, load_noise_std=-0.1)
