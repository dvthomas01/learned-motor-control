"""Gymnasium contextual-bandit environment: one decision per episode.

reset() draws a load J_L and a spec, and observes the spec plus a load
estimate J_L_hat = J_L (1 + load_noise_std * eps), eps ~ N(0, 1). step() maps
the action in [-1, 1]^3 to log-scaled (K_p, K_i, K_d), simulates one step
response on the true J_L, scores it, and ends the episode.

Observation (float32, shape (5,)): [T_r_max, T_s_max, OS_max, A, J_L_hat], each
mapped so its training range spans [-1, 1]. T_r_max, T_s_max, A, and J_L_hat
use a log scale, OS_max a linear one. Values outside the training range (held-out
specs, extrapolation loads) map outside [-1, 1] and are not clipped; reset()
refuses cases beyond ±OBS_BOUND.

Every reward kind reports the spec-envelope result in info ("passed",
"spec_reward"), so success rate is always measured the same way.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np

from gaingen.config import Config, load_config
from gaingen.controller import gains_from_normalized
from gaingen.metrics import metrics_from_response
from gaingen.rewards import RewardConfig, hand_shaped_reward, load_reward_config, passes, spec_reward
from gaingen.sim import simulate_step
from gaingen.specs import DEFAULT_SPECS_PATH, SpecConfig, Specs, load_spec_config
from gaingen.splits import load_split_config, sample_train_loads, sample_train_specs
from gaingen.stability import closed_loop_radii, is_stable

DEFAULT_REWARDS_PATH = Path(__file__).resolve().parents[2] / "configs" / "rewards.yaml"
REWARD_KINDS = ("spec", "hand_shaped")
MIN_LOAD_ESTIMATE_RATIO = 1e-3  # keeps J_L_hat positive; never reached at the 5 to 20% noise levels used
OBS_BOUND = 10.0  # 4.5 training-range widths past each end; a load one decade outside maps to about ±2

LoadSampler = Callable[[np.random.Generator, int], np.ndarray]
SpecSampler = Callable[[np.random.Generator, int], Specs]


def training_load_sampler(cfg: Config) -> LoadSampler:
    """Log-uniform on the training load range with held-out interiors removed."""
    split = load_split_config()
    return lambda rng, n: sample_train_loads(n, cfg, split, rng)


def training_spec_sampler(spec_cfg: SpecConfig) -> SpecSampler:
    """sample_specs with the held-out (T_r, OS) box rejected."""
    split = load_split_config()
    return lambda rng, n: sample_train_specs(n, spec_cfg, split, rng)


def score_gains(
    cfg: Config,
    reward_cfg: RewardConfig,
    specs: Specs,
    J_L: np.ndarray,
    gains: np.ndarray,
    reward_kind: str = "spec",
    rng: np.random.Generator | None = None,
):
    """Simulate and score a batch. Unstable gains get r_fail, same as diverged/unsettled.

    Returns (metrics, radii, stable, reward, spec_reward, passed, response).
    """
    if reward_kind not in REWARD_KINDS:
        raise ValueError(f"reward must be one of {REWARD_KINDS}, got {reward_kind!r}")
    resp = simulate_step(gains, J_L, specs.A, cfg, rng)
    m = metrics_from_response(resp, specs.A, cfg)
    radii = closed_loop_radii(cfg, J_L, gains)
    stable = is_stable(radii, cfg)
    r_spec = spec_reward(m, specs, reward_cfg, stable=stable)
    if reward_kind == "spec":
        reward = r_spec
    else:
        reward = hand_shaped_reward(resp.t, resp.y, m, specs, reward_cfg, stable=stable)
    passed = passes(m, specs, reward_cfg, stable=stable)
    return m, radii, stable, reward, r_spec, passed, resp


def log_uniform_loads(cfg: Config) -> LoadSampler:
    """Sampler over the full training load range. Held-out sub-intervals are removed in M4."""
    lo, hi = np.log(cfg.load.J_L_train_min), np.log(cfg.load.J_L_train_max)
    return lambda rng, n: np.exp(rng.uniform(lo, hi, n))


def normalize_context(specs: Specs, J_L_hat: np.ndarray, spec_cfg: SpecConfig, cfg: Config) -> np.ndarray:
    """Context (batch, 5) as described in the module docstring, float32."""
    r = spec_cfg.ranges

    def log_unit(x, lo, hi):
        return 2.0 * (np.log(x) - np.log(lo)) / (np.log(hi) - np.log(lo)) - 1.0

    obs = np.column_stack([
        log_unit(specs.T_r_max, r.T_r_max_lo, r.T_r_max_hi),
        log_unit(specs.T_s_max, r.T_s_max_lo, r.T_s_max_hi),
        2.0 * (specs.OS_max - r.OS_max_lo) / (r.OS_max_hi - r.OS_max_lo) - 1.0,
        log_unit(np.abs(specs.A), r.A_lo, r.A_hi),
        log_unit(J_L_hat, cfg.load.J_L_train_min, cfg.load.J_L_train_max),
    ])
    return obs.astype(np.float32)


class GainGenEnv(gym.Env):
    """Spec-conditioned PID gain selection for one simulated actuator."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        cfg: Config | None = None,
        spec_cfg: SpecConfig | None = None,
        reward_cfg: RewardConfig | None = None,
        reward: str = "spec",
        load_sampler: LoadSampler | None = None,
        spec_sampler: SpecSampler | None = None,
        load_noise_std: float = 0.0,
    ) -> None:
        if reward not in REWARD_KINDS:
            raise ValueError(f"reward must be one of {REWARD_KINDS}, got {reward!r}")
        if not load_noise_std >= 0:
            raise ValueError(f"load_noise_std must be non-negative, got {load_noise_std}")
        self.cfg = cfg if cfg is not None else load_config()
        self.spec_cfg = spec_cfg if spec_cfg is not None else load_spec_config(DEFAULT_SPECS_PATH, self.cfg)
        self.reward_cfg = reward_cfg if reward_cfg is not None else load_reward_config(DEFAULT_REWARDS_PATH, self.spec_cfg)
        self.reward_kind = reward
        self.load_sampler = load_sampler if load_sampler is not None else training_load_sampler(self.cfg)
        self.spec_sampler = spec_sampler if spec_sampler is not None else training_spec_sampler(self.spec_cfg)
        self.load_noise_std = float(load_noise_std)

        self.observation_space = gym.spaces.Box(-OBS_BOUND, OBS_BOUND, shape=(5,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self._case: tuple[Specs, float, float] | None = None

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """Draw a new case. options may fix it: {"specs": Specs of length 1, "J_L": kg·m²}."""
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        specs = options.get("specs") or self.spec_sampler(rng, 1)
        J_L = float(options["J_L"]) if "J_L" in options else float(self.load_sampler(rng, 1)[0])
        if "J_L" in options or self.load_noise_std == 0.0:
            J_L_hat = J_L
        else:
            ratio = max(1.0 + self.load_noise_std * rng.standard_normal(), MIN_LOAD_ESTIMATE_RATIO)
            J_L_hat = J_L * ratio
        self._case = (specs, J_L, J_L_hat)
        obs = normalize_context(specs, np.array([J_L_hat]), self.spec_cfg, self.cfg)[0]
        if np.any(np.abs(obs) > OBS_BOUND):
            raise ValueError(f"case maps outside the observation space (±{OBS_BOUND}): {obs}")
        return obs, {"specs": specs, "J_L": J_L, "J_L_hat": J_L_hat}

    def step(self, action: np.ndarray):
        if self._case is None:
            raise RuntimeError("call reset() before step()")
        specs, J_L, J_L_hat = self._case
        self._case = None

        gains = gains_from_normalized(np.asarray(action, dtype=np.float64).reshape(1, 3), self.cfg.gain_ranges)
        rng = self.np_random if self.cfg.sensor.noise else None
        m, radii, stable, reward, r_spec, passed, _ = score_gains(
            self.cfg, self.reward_cfg, specs, np.array([J_L]), gains, self.reward_kind, rng)
        info = {
            "gains": gains[0], "J_L": J_L, "J_L_hat": J_L_hat,
            "passed": bool(passed[0]), "spec_reward": float(r_spec[0]),
            "radius": float(radii.full[0]), "radius_pd": float(radii.pd[0]),
            "stable": bool(stable[0]),
            **{k: v[0].item() for k, v in vars(m).items()},
        }
        obs = normalize_context(specs, np.array([J_L_hat]), self.spec_cfg, self.cfg)[0]
        return obs, float(reward[0]), True, False, info
