import time

import numpy as np
import pytest

from gaingen.controller import normalized_from_gains
from gaingen.env import GainGenEnv
from gaingen.rewards import r_fail
from gaingen.specs import Specs
from gaingen.vec_env import GainGenVecEnv
from tests.test_stability import UNSTABLE_GAINS


def _one_spec(T_r=0.4, T_s=1.0, OS=0.25, A=0.5):
    return Specs(T_r_max=np.array([T_r]), T_s_max=np.array([T_s]), OS_max=np.array([OS]),
                 A=np.array([A]), e_ss_max=np.array([0.01 * A]))


def test_batch_step_matches_scalar_env(cfg):
    specs = _one_spec()
    J = np.array([0.05, 0.02, 0.2])
    action = np.array([0.2, -0.3, 0.1], dtype=np.float32)
    vec = GainGenVecEnv(n_envs=3, cfg=cfg)
    vec.reset(options={"specs": Specs(**{k: np.repeat(v, 3) for k, v in vars(specs).items()}), "J_L": J})
    obs, rewards, dones, infos = vec.step(np.tile(action, (3, 1)))
    assert obs.shape == (3, 5) and obs.dtype == np.float32
    assert rewards.shape == (3,) and dones.shape == (3,) and np.all(dones)
    assert len(infos) == 3
    for i, J_i in enumerate(J):
        env = GainGenEnv(cfg=cfg)
        env.reset(options={"specs": specs, "J_L": float(J_i)})
        _, r, term, trunc, info = env.step(action)
        assert term and not trunc
        assert rewards[i] == pytest.approx(r, abs=0)
        assert infos[i]["stable"] == info["stable"]
        assert infos[i]["passed"] == info["passed"]
        assert infos[i]["radius"] == pytest.approx(info["radius"])
        np.testing.assert_allclose(infos[i]["gains"], info["gains"])


def test_unstable_gains_are_a_hard_failure(cfg):
    action = normalized_from_gains(UNSTABLE_GAINS, cfg.gain_ranges).astype(np.float32)
    vec = GainGenVecEnv(n_envs=1, cfg=cfg)
    vec.reset(options={"specs": _one_spec(), "J_L": np.array([cfg.load.J_L_nominal])})
    _, rewards, _, infos = vec.step(action)
    assert not infos[0]["stable"]
    assert not infos[0]["passed"]
    assert rewards[0] == r_fail(vec.reward_cfg)
    assert "radius" in infos[0] and infos[0]["radius"] > 1.0


def test_terminal_observation_is_the_pre_reset_context(cfg):
    vec = GainGenVecEnv(n_envs=2, cfg=cfg)
    obs0 = vec.reset(seed=1)
    obs1, _, dones, infos = vec.step(np.zeros((2, 3), dtype=np.float32))
    assert np.all(dones)
    for i in range(2):
        np.testing.assert_array_equal(infos[i]["terminal_observation"], obs0[i])
    assert not np.array_equal(obs0, obs1)


def test_reset_is_seeded(cfg):
    a = GainGenVecEnv(n_envs=8, cfg=cfg).reset(seed=3)
    b = GainGenVecEnv(n_envs=8, cfg=cfg).reset(seed=3)
    c = GainGenVecEnv(n_envs=8, cfg=cfg).reset(seed=4)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_throughput_beats_scalar_loop(cfg):
    n, steps = 64, 4
    vec = GainGenVecEnv(n_envs=n, cfg=cfg)
    vec.reset(seed=0)
    vec.step(np.zeros((n, 3), dtype=np.float32))  # warmup (Numba)
    t0 = time.perf_counter()
    for _ in range(steps):
        vec.step(np.zeros((n, 3), dtype=np.float32))
    rate = n * steps / (time.perf_counter() - t0)
    assert rate > 1000, f"{rate:.0f} steps/s; batched simulate_step should beat the scalar env"
