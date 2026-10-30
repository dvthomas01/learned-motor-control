"""Batched one-step environment over simulate_step. Used by PPO instead of SubprocVecEnv.

Each of n_envs is one contextual-bandit episode: observe, output gains, simulate, score,
done. Unstable gains fail in score_gains the same way as the scalar env.
"""

from __future__ import annotations

import numpy as np

from gaingen.config import Config, load_config
from gaingen.controller import gains_from_normalized
from gaingen.env import (
    DEFAULT_REWARDS_PATH,
    OBS_BOUND,
    REWARD_KINDS,
    MIN_LOAD_ESTIMATE_RATIO,
    LoadSampler,
    SpecSampler,
    context_dim,
    estimate_torque,
    load_torque_params,
    normalize_context,
    sample_tau_ext,
    score_gains,
    training_load_sampler,
    training_spec_sampler,
)
from gaingen.rewards import RewardConfig, load_reward_config
from gaingen.specs import DEFAULT_SPECS_PATH, SpecConfig, Specs, load_spec_config


class GainGenVecEnv:
    """n parallel GainGen episodes sharing one batched simulate_step call per step()."""

    def __init__(
        self,
        n_envs: int,
        cfg: Config | None = None,
        spec_cfg: SpecConfig | None = None,
        reward_cfg: RewardConfig | None = None,
        reward: str = "spec",
        load_sampler: LoadSampler | None = None,
        spec_sampler: SpecSampler | None = None,
        load_noise_std: float = 0.0,
        torque_noise_std: float = 0.0,
        seed: int | None = None,
    ) -> None:
        if n_envs < 1:
            raise ValueError(f"n_envs must be >= 1, got {n_envs}")
        if reward not in REWARD_KINDS:
            raise ValueError(f"reward must be one of {REWARD_KINDS}, got {reward!r}")
        if not load_noise_std >= 0:
            raise ValueError(f"load_noise_std must be non-negative, got {load_noise_std}")
        if not torque_noise_std >= 0:
            raise ValueError(f"torque_noise_std must be non-negative, got {torque_noise_std}")
        self.n_envs = int(n_envs)
        self.cfg = cfg if cfg is not None else load_config()
        self.spec_cfg = spec_cfg if spec_cfg is not None else load_spec_config(DEFAULT_SPECS_PATH, self.cfg)
        self.reward_cfg = reward_cfg if reward_cfg is not None else load_reward_config(DEFAULT_REWARDS_PATH, self.spec_cfg)
        self.reward_kind = reward
        self.load_sampler = load_sampler if load_sampler is not None else training_load_sampler(self.cfg)
        self.spec_sampler = spec_sampler if spec_sampler is not None else training_spec_sampler(self.spec_cfg)
        self.load_noise_std = float(load_noise_std)
        self.torque_noise_std = float(torque_noise_std)
        self._rng = np.random.default_rng(seed)
        self._specs: Specs | None = None
        self._J_L: np.ndarray | None = None
        self._J_L_hat: np.ndarray | None = None
        self._tau_ext: np.ndarray | None = None  # N·m, output side; None when load torque is off
        self._tau_hat: np.ndarray | None = None  # N·m

    def reset(self, seed: int | None = None, options: dict | None = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._draw(options)
        return self._obs()

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        if self._specs is None or self._J_L is None or self._J_L_hat is None:
            raise RuntimeError("call reset() before step()")
        actions = np.asarray(actions, dtype=np.float64)
        if actions.shape != (self.n_envs, 3):
            raise ValueError(f"actions must have shape ({self.n_envs}, 3), got {actions.shape}")
        gains = gains_from_normalized(actions, self.cfg.gain_ranges)
        rng = self._rng if self.cfg.sensor.noise else None
        m, radii, stable, reward, r_spec, passed, _ = score_gains(
            self.cfg, self.reward_cfg, self._specs, self._J_L, gains, self.reward_kind, rng,
            tau_ext=self._tau_ext)
        terminal_obs = self._obs()
        infos = []
        for i in range(self.n_envs):
            info = {
                "gains": gains[i], "J_L": float(self._J_L[i]), "J_L_hat": float(self._J_L_hat[i]),
                "passed": bool(passed[i]), "spec_reward": float(r_spec[i]),
                "radius": float(radii.full[i]), "radius_pd": float(radii.pd[i]),
                "stable": bool(stable[i]),
                "terminal_observation": terminal_obs[i],
                **{k: v[i].item() for k, v in vars(m).items()},
            }
            if self._tau_ext is not None:
                info["tau_ext"] = float(self._tau_ext[i])
                info["tau_ext_hat"] = float(self._tau_hat[i])
            infos.append(info)
        self._draw()
        return self._obs(), np.asarray(reward, dtype=np.float64), np.ones(self.n_envs, dtype=bool), infos

    def _draw(self, options: dict | None = None) -> None:
        options = options or {}
        if "J_L" in options:
            J_L = np.asarray(options["J_L"], dtype=float)
            specs = options["specs"]
            if J_L.shape != (self.n_envs,) or len(specs.A) != self.n_envs:
                raise ValueError(f"options must supply {self.n_envs} loads and specs")
            J_L_hat = J_L.copy()
        else:
            specs = self.spec_sampler(self._rng, self.n_envs)
            J_L = self.load_sampler(self._rng, self.n_envs)
            if self.load_noise_std == 0.0:
                J_L_hat = J_L.copy()
            else:
                ratio = np.maximum(1.0 + self.load_noise_std * self._rng.standard_normal(self.n_envs),
                                   MIN_LOAD_ESTIMATE_RATIO)
                J_L_hat = J_L * ratio
        tau_ext, tau_hat = self._sample_torque(options)
        obs = normalize_context(specs, J_L_hat, self.spec_cfg, self.cfg, tau_hat)
        if np.any(np.abs(obs) > OBS_BOUND):
            raise ValueError(f"case maps outside the observation space (±{OBS_BOUND})")
        self._specs, self._J_L, self._J_L_hat = specs, J_L, J_L_hat
        self._tau_ext, self._tau_hat = tau_ext, tau_hat

    def _sample_torque(self, options: dict) -> tuple[np.ndarray | None, np.ndarray | None]:
        """True tau_ext and tau_ext_hat, N·m, shape (n_envs,). None when load torque is off."""
        if load_torque_params(self.cfg) is None:
            return None, None
        if "tau_ext" in options:
            tau = np.asarray(options["tau_ext"], dtype=float)
            if tau.shape != (self.n_envs,):
                raise ValueError(f"tau_ext must have shape ({self.n_envs},), got {tau.shape}")
            return tau, tau.copy()
        tau = sample_tau_ext(self.n_envs, self.cfg, self._rng)
        if self.torque_noise_std == 0.0:
            return tau, tau.copy()
        return tau, estimate_torque(tau, self.torque_noise_std, self._rng)

    def _obs(self) -> np.ndarray:
        assert self._specs is not None and self._J_L_hat is not None
        return normalize_context(self._specs, self._J_L_hat, self.spec_cfg, self.cfg, self._tau_hat)


def sb3_vec_env(n_envs: int, **kwargs):
    """Stable-Baselines3 VecEnv wrapping GainGenVecEnv. Imports SB3 only when called."""
    import gymnasium as gym
    from stable_baselines3.common.vec_env.base_vec_env import VecEnv

    inner = GainGenVecEnv(n_envs, **kwargs)

    class _SB3(VecEnv):
        def __init__(self) -> None:
            super().__init__(
                n_envs,
                gym.spaces.Box(-OBS_BOUND, OBS_BOUND, shape=(context_dim(inner.cfg),), dtype=np.float32),
                gym.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32),
            )
            self.inner = inner
            self._actions: np.ndarray | None = None
            self.render_mode = None

        def reset(self):
            return self.inner.reset()

        def step_async(self, actions):
            self._actions = actions

        def step_wait(self):
            assert self._actions is not None
            obs, rewards, dones, infos = self.inner.step(self._actions)
            return obs, rewards.astype(np.float32), dones, infos

        def close(self):
            return None

        def get_attr(self, attr_name, indices=None):
            return [getattr(self.inner, attr_name) for _ in self._get_indices(indices)]

        def set_attr(self, attr_name, value, indices=None):
            setattr(self.inner, attr_name, value)

        def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
            fn = getattr(self.inner, method_name)
            return [fn(*method_args, **method_kwargs) for _ in self._get_indices(indices)]

        def env_is_wrapped(self, wrapper_class, indices=None):
            return [False for _ in self._get_indices(indices)]

    return _SB3()
