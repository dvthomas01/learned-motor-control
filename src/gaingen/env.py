"""Gymnasium contextual-bandit environment: one decision per episode.

reset() draws a load J_L and a spec, and observes the spec plus a load
estimate J_L_hat = J_L (1 + load_noise_std * eps), eps ~ N(0, 1). step() maps
the action in [-1, 1]^3 to log-scaled (K_p, K_i, K_d), simulates one step
response on the true J_L, scores it, and ends the episode.

Observation (float32): [T_r_max, T_s_max, OS_max, A, J_L_hat], each mapped so its
training range spans [-1, 1]. T_r_max, T_s_max, A, and J_L_hat use a log scale,
OS_max a linear one. When load torque is on, a sixth element is tau_ext_hat
(N·m, output side) divided by tau_max. Values outside the training range
(held-out specs, extrapolation loads, a noisy torque estimate) map outside
[-1, 1] and are not clipped; reset() refuses cases beyond ±OBS_BOUND. Load
torque off keeps shape (5,).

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
from gaingen.rewards import (
    RewardConfig,
    hand_shaped_fixed_reward,
    hand_shaped_reward,
    load_reward_config,
    passes,
    spec_reward,
)
from gaingen.sim import simulate_step
from gaingen.specs import DEFAULT_SPECS_PATH, SpecConfig, Specs, load_spec_config
from gaingen.splits import load_split_config, sample_train_loads, sample_train_specs
from gaingen.stability import closed_loop_radii, is_stable

DEFAULT_REWARDS_PATH = Path(__file__).resolve().parents[2] / "configs" / "rewards.yaml"
REWARD_KINDS = ("spec", "hand_shaped", "hand_shaped_fixed")
MIN_LOAD_ESTIMATE_RATIO = 1e-3  # keeps J_L_hat positive; never reached at the 5 to 20% noise levels used
OBS_BOUND = 10.0  # 4.5 training-range widths past each end; a load one decade outside maps to about ±2
OBS_DIM = 5  # T_r_max, T_s_max, OS_max, A, J_L_hat
OBS_DIM_WITH_TORQUE = 6  # plus tau_ext_hat / tau_max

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


def load_torque_params(cfg: Config):
    """Load-torque settings, or None when the feature is off.

    Read with getattr so this works before Config grows a load_torque field.
    """
    return getattr(cfg, "load_torque", None)


def context_dim(cfg: Config) -> int:
    """Observation length: 6 when load torque is on, else 5."""
    if load_torque_params(cfg) is None:
        return OBS_DIM
    return OBS_DIM_WITH_TORQUE


def rated_output_torque(cfg: Config) -> float:
    """Rated output torque, N·m (K_t * I_rated * N * eta)."""
    # Merge should call gaingen.config.rated_output_torque.
    import gaingen.config as config_mod

    fn = getattr(config_mod, "rated_output_torque", None)
    if fn is not None:
        return float(fn(cfg))
    lt = load_torque_params(cfg)
    if lt is None:
        raise ValueError("rated output torque requires load_torque")
    plant = cfg.plant
    return float(plant.K_t * float(lt.I_rated) * plant.N * plant.eta)


def tau_max(cfg: Config) -> float:
    """Largest |tau_ext| in the training draw, N·m on the output side."""
    lt = load_torque_params(cfg)
    if lt is None:
        raise ValueError("tau_max requires load_torque")
    limit = float(lt.fraction_max) * rated_output_torque(cfg)
    if limit <= 0.0:
        raise ValueError(f"tau_max must be positive, got {limit}")
    return limit


def sample_tau_ext(n: int, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    """External torque, N·m on the output side, shape (n,).

    Fraction is uniform on [0, fraction_max) (NumPy's half-open uniform), then
    a random sign. The draw stays inside [-tau_max, tau_max].
    """
    lt = load_torque_params(cfg)
    if lt is None:
        raise ValueError("sample_tau_ext requires load_torque")
    n = int(n)
    frac = rng.uniform(0.0, float(lt.fraction_max), n)
    sign = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    return sign * frac * rated_output_torque(cfg)


def estimate_torque(tau_ext: np.ndarray, noise_std: float, rng: np.random.Generator) -> np.ndarray:
    """Torque estimate, N·m. noise_std is dimensionless, same ratio as the load estimate.

    ratio = max(1 + noise_std * standard_normal, MIN_LOAD_ESTIMATE_RATIO),
    tau_hat = tau_ext * ratio. noise_std == 0 returns a copy and does not draw.
    """
    if noise_std < 0.0:
        raise ValueError(f"torque noise std must be non-negative, got {noise_std}")
    tau = np.asarray(tau_ext, dtype=float)
    if noise_std == 0.0:
        return tau.copy()
    z = rng.standard_normal(tau.shape)
    ratio = np.maximum(1.0 + noise_std * z, MIN_LOAD_ESTIMATE_RATIO)
    return tau * ratio


def call_simulate_step(gains, J_L, amplitude, cfg: Config, rng, tau_ext=None):
    """simulate_step, forwarding tau_ext (N·m, output side) only when it is set.

    None means zero torque. The keyword is omitted so the zero-torque case draws
    no extra random numbers and still runs if simulate_step has no tau_ext yet.
    """
    if tau_ext is None:
        return simulate_step(gains, J_L, amplitude, cfg, rng)
    return simulate_step(gains, J_L, amplitude, cfg, rng, tau_ext=np.asarray(tau_ext, dtype=float))


def score_gains(
    cfg: Config,
    reward_cfg: RewardConfig,
    specs: Specs,
    J_L: np.ndarray,
    gains: np.ndarray,
    reward_kind: str = "spec",
    rng: np.random.Generator | None = None,
    tau_ext: np.ndarray | None = None,
):
    """Simulate and score a batch. Unstable gains get r_fail, same as diverged/unsettled.

    tau_ext is N·m on the output side, aligned with J_L. None means zeros and
    does not pass a torque argument into simulate_step. Stability radii ignore
    torque: a constant load does not enter the linear plant.

    Returns (metrics, radii, stable, reward, spec_reward, passed, response).
    """
    if reward_kind not in REWARD_KINDS:
        raise ValueError(f"reward must be one of {REWARD_KINDS}, got {reward_kind!r}")
    if tau_ext is not None:
        tau_ext = np.asarray(tau_ext, dtype=float).reshape(-1)
        n = len(np.asarray(J_L))
        if tau_ext.shape != (n,):
            raise ValueError(f"tau_ext must align with J_L, length {n}, got {tau_ext.shape}")
    resp = call_simulate_step(gains, J_L, specs.A, cfg, rng, tau_ext)
    m = metrics_from_response(resp, specs.A, cfg)
    radii = closed_loop_radii(cfg, J_L, gains)
    stable = is_stable(radii, cfg)
    r_spec = spec_reward(m, specs, reward_cfg, stable=stable)
    if reward_kind == "spec":
        reward = r_spec
    elif reward_kind == "hand_shaped_fixed":
        reward = hand_shaped_fixed_reward(resp.t, resp.y, m, specs, reward_cfg, stable=stable)
    else:
        reward = hand_shaped_reward(resp.t, resp.y, m, specs, reward_cfg, stable=stable)
    passed = passes(m, specs, reward_cfg, stable=stable)
    return m, radii, stable, reward, r_spec, passed, resp


def log_uniform_loads(cfg: Config) -> LoadSampler:
    """Sampler over the full training load range. Held-out sub-intervals are removed in M4."""
    lo, hi = np.log(cfg.load.J_L_train_min), np.log(cfg.load.J_L_train_max)
    return lambda rng, n: np.exp(rng.uniform(lo, hi, n))


def normalize_context(
    specs: Specs,
    J_L_hat: np.ndarray,
    spec_cfg: SpecConfig,
    cfg: Config,
    tau_ext_hat: np.ndarray | None = None,
) -> np.ndarray:
    """Context, float32. Shape (batch, 5), or (batch, 6) when load torque is on.

    The sixth column is tau_ext_hat / tau_max, dimensionless. tau_ext_hat is
    N·m on the output side. Load torque off ignores tau_ext_hat.
    """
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
    if load_torque_params(cfg) is None:
        return obs.astype(np.float32)
    if tau_ext_hat is None:
        raise ValueError("tau_ext_hat (N·m) is required when load_torque is set")
    hat = np.asarray(tau_ext_hat, dtype=float).reshape(-1)
    if hat.shape != (obs.shape[0],):
        raise ValueError(f"tau_ext_hat length {hat.shape[0]} does not match batch {obs.shape[0]}")
    column = (hat / tau_max(cfg)).reshape(-1, 1)
    return np.column_stack([obs, column]).astype(np.float32)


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
        torque_noise_std: float = 0.0,
    ) -> None:
        if reward not in REWARD_KINDS:
            raise ValueError(f"reward must be one of {REWARD_KINDS}, got {reward!r}")
        if not load_noise_std >= 0:
            raise ValueError(f"load_noise_std must be non-negative, got {load_noise_std}")
        if not torque_noise_std >= 0:
            raise ValueError(f"torque_noise_std must be non-negative, got {torque_noise_std}")
        self.cfg = cfg if cfg is not None else load_config()
        self.spec_cfg = spec_cfg if spec_cfg is not None else load_spec_config(DEFAULT_SPECS_PATH, self.cfg)
        self.reward_cfg = reward_cfg if reward_cfg is not None else load_reward_config(DEFAULT_REWARDS_PATH, self.spec_cfg)
        self.reward_kind = reward
        self.load_sampler = load_sampler if load_sampler is not None else training_load_sampler(self.cfg)
        self.spec_sampler = spec_sampler if spec_sampler is not None else training_spec_sampler(self.spec_cfg)
        self.load_noise_std = float(load_noise_std)
        self.torque_noise_std = float(torque_noise_std)

        dim = context_dim(self.cfg)
        self.observation_space = gym.spaces.Box(-OBS_BOUND, OBS_BOUND, shape=(dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self._case: tuple[Specs, float, float, float | None, float | None] | None = None

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """Draw a new case. options may fix specs, J_L (kg·m²), and tau_ext (N·m)."""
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
        tau_ext, tau_hat = self._sample_torque(options, rng)
        self._case = (specs, J_L, J_L_hat, tau_ext, tau_hat)
        obs = self._context(specs, J_L_hat, tau_hat)
        if np.any(np.abs(obs) > OBS_BOUND):
            raise ValueError(f"case maps outside the observation space (±{OBS_BOUND}): {obs}")
        return obs, self._case_info(specs, J_L, J_L_hat, tau_ext, tau_hat)

    def step(self, action: np.ndarray):
        if self._case is None:
            raise RuntimeError("call reset() before step()")
        specs, J_L, J_L_hat, tau_ext, tau_hat = self._case
        self._case = None

        gains = gains_from_normalized(np.asarray(action, dtype=np.float64).reshape(1, 3), self.cfg.gain_ranges)
        rng = self.np_random if self.cfg.sensor.noise else None
        tau_arg = None if tau_ext is None else np.array([tau_ext])
        m, radii, stable, reward, r_spec, passed, _ = score_gains(
            self.cfg, self.reward_cfg, specs, np.array([J_L]), gains, self.reward_kind, rng,
            tau_ext=tau_arg)
        info = {
            "gains": gains[0], "J_L": J_L, "J_L_hat": J_L_hat,
            "passed": bool(passed[0]), "spec_reward": float(r_spec[0]),
            "radius": float(radii.full[0]), "radius_pd": float(radii.pd[0]),
            "stable": bool(stable[0]),
            **{k: v[0].item() for k, v in vars(m).items()},
        }
        if tau_ext is not None:
            info["tau_ext"] = tau_ext
            info["tau_ext_hat"] = tau_hat
        obs = self._context(specs, J_L_hat, tau_hat)
        return obs, float(reward[0]), True, False, info

    def _sample_torque(self, options: dict[str, Any], rng) -> tuple[float | None, float | None]:
        """True tau_ext and tau_ext_hat, N·m. (None, None) when load torque is off."""
        if load_torque_params(self.cfg) is None:
            return None, None
        if "tau_ext" in options:
            # A fixed case skips estimate noise, same as a fixed J_L.
            tau_ext = float(options["tau_ext"])
            return tau_ext, tau_ext
        tau_ext = float(sample_tau_ext(1, self.cfg, rng)[0])
        if self.torque_noise_std == 0.0:
            return tau_ext, tau_ext
        tau_hat = float(estimate_torque(np.array([tau_ext]), self.torque_noise_std, rng)[0])
        return tau_ext, tau_hat

    def _context(self, specs: Specs, J_L_hat: float, tau_hat: float | None) -> np.ndarray:
        hat = None if tau_hat is None else np.array([tau_hat])
        return normalize_context(specs, np.array([J_L_hat]), self.spec_cfg, self.cfg, hat)[0]

    @staticmethod
    def _case_info(specs, J_L, J_L_hat, tau_ext, tau_hat) -> dict[str, Any]:
        info: dict[str, Any] = {"specs": specs, "J_L": J_L, "J_L_hat": J_L_hat}
        if tau_ext is not None:
            info["tau_ext"] = tau_ext
            info["tau_ext_hat"] = tau_hat
        return info
