"""PPO training entry. Smoke tests use train_ppo.yaml; paper runs use train_m4.yaml."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from gaingen.config import load_config
from gaingen.env import DEFAULT_REWARDS_PATH
from gaingen.rewards import VARIANTS, load_reward_config
from gaingen.specs import DEFAULT_SPECS_PATH, load_spec_config
from gaingen.vec_env import sb3_vec_env

DEFAULT_TRAIN_PATH = Path(__file__).resolve().parents[2] / "configs" / "train_ppo.yaml"
DEFAULT_M4_PATH = Path(__file__).resolve().parents[2] / "configs" / "train_m4.yaml"


def load_train_config(path: str | Path = DEFAULT_TRAIN_PATH) -> dict:
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return raw


def make_ppo(
    train_cfg: dict | None = None,
    plant_cfg=None,
    reward_variant: str | None = None,
    seed: int | None = None,
    spec_cfg=None,
):
    """Build a PPO model on GainGenSB3VecEnv. Caller owns learn()."""
    from stable_baselines3 import PPO

    train_cfg = train_cfg if train_cfg is not None else load_train_config()
    cfg = plant_cfg if plant_cfg is not None else load_config()
    if spec_cfg is None:
        spec_cfg = load_spec_config(DEFAULT_SPECS_PATH, cfg)
    reward_cfg = load_reward_config(DEFAULT_REWARDS_PATH, spec_cfg)
    if reward_variant is not None:
        if reward_variant not in VARIANTS:
            raise ValueError(f"reward_variant must be one of {VARIANTS}, got {reward_variant!r}")
        reward_cfg = replace(reward_cfg, variant=reward_variant)
    if train_cfg.get("hand_shaped"):
        hs_kw = {k: float(v) for k, v in train_cfg["hand_shaped"].items()
                 if k in ("w_iae", "w_os", "w_ts", "diverged_penalty")}
        reward_cfg = replace(reward_cfg, hand_shaped=replace(reward_cfg.hand_shaped, **hs_kw))
    if train_cfg.get("hand_shaped_fixed"):
        fixed_keys = ("w_iae", "w_os", "w_ts", "w_ss", "term_cap")
        fixed_kw = {k: float(v) for k, v in train_cfg["hand_shaped_fixed"].items() if k in fixed_keys}
        reward_cfg = replace(
            reward_cfg, hand_shaped_fixed=replace(reward_cfg.hand_shaped_fixed, **fixed_kw),
        )
    seed = int(train_cfg["seed"] if seed is None else seed)
    env = sb3_vec_env(
        int(train_cfg["n_envs"]),
        cfg=cfg,
        spec_cfg=spec_cfg,
        reward_cfg=reward_cfg,
        reward=train_cfg.get("reward", "spec"),
        seed=seed,
    )
    policy_kwargs = {}
    if "net_arch" in train_cfg:
        policy_kwargs["net_arch"] = list(train_cfg["net_arch"])
    if "log_std_init" in train_cfg:
        policy_kwargs["log_std_init"] = float(train_cfg["log_std_init"])
    return PPO(
        train_cfg.get("policy", "MlpPolicy"),
        env,
        learning_rate=float(train_cfg["learning_rate"]),
        n_steps=int(train_cfg["n_steps"]),
        batch_size=int(train_cfg["batch_size"]),
        n_epochs=int(train_cfg["n_epochs"]),
        gamma=float(train_cfg["gamma"]),
        gae_lambda=float(train_cfg["gae_lambda"]),
        clip_range=float(train_cfg["clip_range"]),
        ent_coef=float(train_cfg["ent_coef"]),
        vf_coef=float(train_cfg["vf_coef"]),
        max_grad_norm=float(train_cfg["max_grad_norm"]),
        tensorboard_log=train_cfg.get("tensorboard_log"),
        seed=seed,
        verbose=0,
        policy_kwargs=policy_kwargs or None,
    )


def smoke(train_cfg: dict | None = None, plant_cfg=None, save_path: str | Path | None = None) -> dict:
    """A few PPO updates. Returns rollout stats. Optionally save and reload the policy."""
    from stable_baselines3 import PPO

    train_cfg = train_cfg if train_cfg is not None else load_train_config()
    model = make_ppo(train_cfg, plant_cfg)
    model.learn(total_timesteps=int(train_cfg["total_timesteps"]))
    n_envs = int(train_cfg["n_envs"])
    if save_path is not None:
        path = str(save_path)
        model.save(path)
        loaded = PPO.load(path)
        obs = np.zeros((n_envs, 5), dtype=np.float32)
        action, _ = loaded.predict(obs, deterministic=True)
        if np.asarray(action).shape != (n_envs, 3):
            raise RuntimeError(f"reloaded policy action shape {np.asarray(action).shape}, expected ({n_envs}, 3)")
    return {"total_timesteps": int(train_cfg["total_timesteps"]), "n_envs": n_envs}


if __name__ == "__main__":
    print(smoke())
