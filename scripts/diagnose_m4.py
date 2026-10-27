"""Diagnose the 250k M4 runs from TensorBoard logs and checkpoints. No new training.

The 250k trainer did not log per-episode failure modes or action-bound clips.
Those series are reconstructed from an untrained PPO (same config and seed: a
proxy for the first 50k, when TB std stays near 1) and from each seed's final
checkpoint (proxy for the last 50k). train/std over time comes from TB.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from dataclasses import replace

from gaingen.config import load_config
from gaingen.controller import gains_from_normalized, normalized_from_gains
from gaingen.diagnostics import (
    FAIL_KEYS,
    GAIN_NAMES,
    action_bound_fractions,
    failure_fractions,
    gaussian_bound_clip_prob,
)
from gaingen.env import DEFAULT_REWARDS_PATH, normalize_context, score_gains
from gaingen.rewards import load_reward_config
from gaingen.specs import Specs, load_spec_config
from gaingen.splits import load_split_config, sample_train_loads, sample_train_specs
from gaingen.train import DEFAULT_M4_PATH, load_train_config, make_ppo

ROOT = Path(__file__).resolve().parents[1]
TB_DIR = ROOT / "experiments" / "tb"
M4_DIR = ROOT / "experiments" / "results" / "m4"
FIG_DIR = ROOT / "figures"
N_ACTION = 50_000
N_SIM = 8_192
SIM_CHUNK = 512
FIRST_T = 50_000
CLIP_TRIGGER = 0.5


def _slice_specs(specs: Specs, sl) -> Specs:
    return Specs(**{k: v[sl] for k, v in vars(specs).items()})


def _concat_metrics(parts):
    from gaingen.metrics import StepMetrics
    keys = vars(parts[0])
    return StepMetrics(**{k: np.concatenate([getattr(p, k) for p in parts]) for k in keys})


def load_tb_scalar(variant: str, seed: int, tag: str) -> tuple[np.ndarray, np.ndarray]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    best_xy, best_last = None, -1
    for path in sorted(TB_DIR.glob(f"m4_{variant}_seed{seed}_*")):
        ea = EventAccumulator(str(path), size_guidance={"scalars": 0})
        ea.Reload()
        if tag not in ea.Tags().get("scalars", []):
            continue
        ev = ea.Scalars(tag)
        xs = np.array([e.step for e in ev], dtype=float)
        ys = np.array([e.value for e in ev], dtype=float)
        if xs[-1] > best_last:
            best_last = xs[-1]
            best_xy = (xs, ys)
    if best_xy is None:
        raise FileNotFoundError(f"no TB {tag} for {variant} seed {seed}")
    return best_xy


def median_across_seeds(series: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    t_hi = min(s[0][-1] for s in series)
    grid = np.unique(np.concatenate([s[0][s[0] <= t_hi] for s in series]))
    stacked = np.stack([np.interp(grid, t, y) for t, y in series], axis=0)
    return grid, np.median(stacked, axis=0)


def sample_unclipped(model, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import torch

    obs_t, _ = model.policy.obs_to_tensor(np.asarray(obs, dtype=np.float32))
    with torch.no_grad():
        dist = model.policy.get_distribution(obs_t)
        gaussian = dist.distribution
        sample = gaussian.sample().cpu().numpy()
        std = gaussian.stddev.cpu().numpy()
    return sample.astype(np.float64), std.astype(np.float64)


def training_batch(cfg, spec_cfg, n: int, seed: int):
    split = load_split_config()
    rng = np.random.default_rng(10_000 + seed)
    J_L = sample_train_loads(n, cfg, split, rng)
    specs = sample_train_specs(n, spec_cfg, split, rng)
    obs = normalize_context(specs, J_L, spec_cfg, cfg)
    return specs, J_L, obs


def score_batch(cfg, rcfg, specs, J_L, gains):
    n = len(J_L)
    ms, stables, rewards = [], [], []
    for i in range(0, n, SIM_CHUNK):
        sl = slice(i, i + SIM_CHUNK)
        m, _, stable, reward, _, _, _ = score_gains(
            cfg, rcfg, _slice_specs(specs, sl), J_L[sl], gains[sl])
        ms.append(m)
        stables.append(np.asarray(stable, dtype=bool))
        rewards.append(np.asarray(reward, dtype=float))
    return _concat_metrics(ms), np.concatenate(stables), np.concatenate(rewards)


def snapshot(model, cfg, rcfg, specs, J_L, obs):
    unclipped, std = sample_unclipped(model, obs)
    per_gain, any_clip = action_bound_fractions(unclipped)
    gains = gains_from_normalized(unclipped, cfg.gain_ranges)
    n_sim = min(N_SIM, len(J_L))
    m, stable, reward = score_batch(cfg, rcfg, _slice_specs(specs, slice(n_sim)), J_L[:n_sim], gains[:n_sim])
    return {
        "per_gain_clip": per_gain.tolist(),
        "any_clip": any_clip,
        "pooled_clip": float(np.mean(per_gain)),
        "action_mean": unclipped.mean(axis=0).tolist(),
        "action_std": unclipped.std(axis=0).tolist(),
        "policy_std_mean": float(std.mean()),
        "gain_p10": np.quantile(gains, 0.10, axis=0).tolist(),
        "gain_p50": np.quantile(gains, 0.50, axis=0).tolist(),
        "gain_p90": np.quantile(gains, 0.90, axis=0).tolist(),
        "mean_reward": float(reward.mean()),
        "failures": failure_fractions(m, _slice_specs(specs, slice(n_sim)), stable),
        "gains": gains,
        "unclipped": unclipped,
    }


def load_init_policy(train_cfg, cfg, variant, seed):
    tcfg = dict(train_cfg)
    tcfg["n_envs"] = 2
    tcfg["tensorboard_log"] = None
    return make_ppo(tcfg, cfg, reward_variant=variant, seed=seed)


def load_final_policy(variant, seed):
    from stable_baselines3 import PPO

    path = M4_DIR / variant / f"seed{seed}" / "final.zip"
    if not path.exists():
        raise FileNotFoundError(path)
    return PPO.load(str(path), device="cpu")


def plot_std(by_var, path: Path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    colors = {"pass_fail": "C0", "graded": "C1"}
    for variant, series in by_var.items():
        for t, y in series:
            ax.plot(t, y, color=colors[variant], alpha=0.3, lw=1)
        grid, med = median_across_seeds(series)
        ax.plot(grid, med, color=colors[variant], lw=2, label=variant.replace("_", "/"))
    ax.axvline(FIRST_T, color="k", ls=":", lw=0.8)
    ax.set_xlabel("episodes")
    ax.set_ylabel("policy action std (mean over gains)")
    ax.set_title("M4 250k: train/std")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_clip_over_training(std_by_var, snap, path: Path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), sharey=True)
    colors = {"pass_fail": "C0", "graded": "C1"}
    markers = {"pass_fail": "o", "graded": "s"}
    for i, name in enumerate(GAIN_NAMES):
        ax = axes[i]
        for variant, series in std_by_var.items():
            grid, med = median_across_seeds(series)
            ax.plot(grid, [gaussian_bound_clip_prob(s) for s in med],
                    color=colors[variant], lw=2, label=variant.replace("_", "/") + " (σ, mean 0)")
            first = np.median([s["first"]["per_gain_clip"][i] for s in snap[variant]])
            last = np.median([s["last"]["per_gain_clip"][i] for s in snap[variant]])
            ax.scatter([0, 250_000], [first, last], color=colors[variant], marker=markers[variant], zorder=3)
        ax.axhline(CLIP_TRIGGER, color="k", ls="--", lw=0.8)
        ax.axvline(FIRST_T, color="k", ls=":", lw=0.8)
        ax.set_title(name)
        ax.set_xlabel("episodes")
        if i == 0:
            ax.set_ylabel("fraction clipped at ±1")
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle("M4 250k: action-bound clip (curve assumes mean 0; dots are empirical init/final)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_failures(snap, path: Path):
    import matplotlib.pyplot as plt

    labels = list(FAIL_KEYS)
    x = np.arange(len(labels))
    width = 0.18
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    colors = {("pass_fail", "first"): "#9ecae1", ("pass_fail", "last"): "#3182bd",
              ("graded", "first"): "#fdae6b", ("graded", "last"): "#e6550d"}
    offset = -1.5
    for variant in ("pass_fail", "graded"):
        for window in ("first", "last"):
            vals = [np.median([s[window]["failures"][k] for s in snap[variant]]) for k in labels]
            ax.bar(x + offset * width, vals, width, color=colors[(variant, window)],
                   label=f"{variant.replace('_', '/')} {window} 50k")
            offset += 1
    ax.set_xticks(x)
    ax.set_xticklabels(["unstable", "diverged", "unsettled", "rise", "settle", "overshoot", "e_ss"], rotation=20)
    ax.set_ylabel("fraction of training-distribution episodes")
    ax.set_title("M4 250k: failure modes (init vs final; not logged over time)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_reward(snap, path: Path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    labels = ["pass/fail", "graded"]
    first = [np.median([s["first"]["mean_reward"] for s in snap[v]]) for v in ("pass_fail", "graded")]
    last = [np.median([s["last"]["mean_reward"] for s in snap[v]]) for v in ("pass_fail", "graded")]
    x = np.arange(2)
    ax.bar(x - 0.15, first, 0.3, label="first 50k (init policy)", color="#9ecae1")
    ax.bar(x + 0.15, last, 0.3, label="last 50k (final ckpt)", color="#3182bd")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("mean training-distribution reward")
    ax.set_title("M4 250k: mean reward (not logged over time)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gains(snap, cfg, path: Path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.6), sharex=True, sharey=True)
    colors = {"pass_fail": "C0", "graded": "C1"}
    bins = np.linspace(-1.05, 1.05, 43)
    for row, variant in enumerate(("pass_fail", "graded")):
        first = normalized_from_gains(
            np.concatenate([s["first"]["gains"] for s in snap[variant]], axis=0), cfg.gain_ranges)
        last = normalized_from_gains(
            np.concatenate([s["last"]["gains"] for s in snap[variant]], axis=0), cfg.gain_ranges)
        for col, name in enumerate(GAIN_NAMES):
            ax = axes[row, col]
            ax.hist(first[:, col], bins=bins, density=True, alpha=0.45, color=colors[variant], label="first 50k")
            ax.hist(last[:, col], bins=bins, density=True, histtype="step", color="k", lw=1.4, label="last 50k")
            ax.set_xlim(-1.1, 1.1)
            if row == 1:
                ax.set_xlabel(f"{name} (normalized action)")
            if col == 0:
                ax.set_ylabel(variant.replace("_", "/"))
            if row == 0 and col == 2:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle("M4 250k: where gains land, first 50k vs last 50k")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-action", type=int, default=None)
    ap.add_argument("--n-sim", type=int, default=None)
    args = ap.parse_args()
    global N_ACTION, N_SIM
    if args.n_action is not None:
        N_ACTION = args.n_action
    if args.n_sim is not None:
        N_SIM = args.n_sim

    train_cfg = load_train_config(DEFAULT_M4_PATH)
    cfg = load_config()
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    variants = list(train_cfg["variants"])
    seeds = list(train_cfg["seeds"])

    std_by_var = {}
    for variant in variants:
        std_by_var[variant] = [load_tb_scalar(variant, seed, "train/std") for seed in seeds]

    snap = {v: [] for v in variants}
    for variant in variants:
        rcfg = replace(load_reward_config(DEFAULT_REWARDS_PATH, spec_cfg), variant=variant)
        for seed in seeds:
            print(f"snapshot {variant} seed {seed}", flush=True)
            specs, J_L, obs = training_batch(cfg, spec_cfg, N_ACTION, seed)
            init = load_init_policy(train_cfg, cfg, variant, seed)
            first = snapshot(init, cfg, rcfg, specs, J_L, obs)
            del init
            final = load_final_policy(variant, seed)
            last = snapshot(final, cfg, rcfg, specs, J_L, obs)
            del final
            rec = {
                "seed": seed,
                "first": {k: v for k, v in first.items() if k not in ("gains", "unclipped")},
                "last": {k: v for k, v in last.items() if k not in ("gains", "unclipped")},
            }
            rec["first"]["gains"] = first["gains"]
            rec["last"]["gains"] = last["gains"]
            snap[variant].append(rec)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_std(std_by_var, FIG_DIR / "m4_diag_std.png")
    plot_clip_over_training(std_by_var, snap, FIG_DIR / "m4_diag_clip.png")
    plot_failures(snap, FIG_DIR / "m4_diag_failures.png")
    plot_reward(snap, FIG_DIR / "m4_diag_reward.png")
    plot_gains(snap, cfg, FIG_DIR / "m4_diag_gains.png")

    first_any = []
    per_gain_first = []
    for variant in variants:
        for s in snap[variant]:
            first_any.append(s["first"]["any_clip"])
            per_gain_first.append(s["first"]["per_gain_clip"])
    median_any = float(np.median(first_any))
    median_per_gain = np.median(per_gain_first, axis=0).tolist()
    triggered = median_any > CLIP_TRIGGER

    out = {
        "n_action": N_ACTION,
        "n_sim": N_SIM,
        "first_50k_proxy": "untrained PPO, same config and seed; TB std stays near 1 through 50k",
        "last_50k_proxy": "final.zip checkpoint",
        "clip_trigger_metric": "median across seeds and variants of P(any gain at ±1) in the first-50k proxy",
        "median_any_clip_first_50k": median_any,
        "median_per_gain_clip_first_50k": dict(zip(GAIN_NAMES, median_per_gain)),
        "log_std_init_triggered": triggered,
        "log_std_init": -1.0 if triggered else "SB3 default (0)",
        "std_first_50k": {
            v: float(np.median([np.interp(FIRST_T, t, y) for t, y in std_by_var[v]]))
            for v in variants
        },
        "std_last": {
            v: float(np.median([y[-1] for t, y in std_by_var[v]]))
            for v in variants
        },
        "per_seed": {
            v: [
                {k: val for k, val in s.items() if k not in ("first", "last")}
                | {
                    "first": {kk: vv for kk, vv in s["first"].items() if kk != "gains"},
                    "last": {kk: vv for kk, vv in s["last"].items() if kk != "gains"},
                }
                for s in snap[v]
            ]
            for v in variants
        },
        "figures": [
            "figures/m4_diag_std.png",
            "figures/m4_diag_clip.png",
            "figures/m4_diag_failures.png",
            "figures/m4_diag_reward.png",
            "figures/m4_diag_gains.png",
        ],
    }
    dest = M4_DIR / "diagnostics.yaml"
    dest.write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"any-clip first 50k median {median_any:.3f}; per-gain {median_per_gain}")
    print(f"exploration rule triggered: {triggered}")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
