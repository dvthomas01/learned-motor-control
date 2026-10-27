"""M4: train pass/fail and graded PPO, paired seeds 0-4. Validation only. No test splits."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import yaml

from gaingen.config import load_config
from gaingen.controller import gains_from_normalized
from gaingen.env import normalize_context, score_gains
from gaingen.rewards import load_reward_config
from gaingen.runmeta import git_commit
from gaingen.specs import Specs, load_spec_config
from gaingen.train import DEFAULT_M4_PATH, load_train_config, make_ppo

ROOT = Path(__file__).resolve().parents[1]
VAL_NPZ = ROOT / "experiments" / "splits" / "validation.npz"
VAL_TAGS = ROOT / "experiments" / "results" / "oracle_tags" / "validation.csv"


def load_validation(cfg, spec_cfg):
    data = np.load(VAL_NPZ)
    rows = sorted(
        csv.DictReader(l for l in VAL_TAGS.open() if not l.startswith("#")),
        key=lambda r: int(r["case"]),
    )
    n = len(data["J_L"])
    if len(rows) != n:
        raise RuntimeError(f"validation tags {len(rows)} != split {n}")
    specs = Specs(**{k: np.asarray(data[k]) for k in ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")})
    J_L = np.asarray(data["J_L"])
    obs = normalize_context(specs, J_L, spec_cfg, cfg)
    feasible = np.array([str(r["passed"]) == "True" for r in rows])
    if not np.any(feasible):
        raise RuntimeError("validation split has no oracle-feasible cases")
    return specs, J_L, obs, feasible


def evaluate_policy(model, cfg, rcfg, specs, J_L, obs):
    actions, _ = model.policy.predict(obs, deterministic=True)
    gains = gains_from_normalized(np.asarray(actions, dtype=np.float64), cfg.gain_ranges)
    _, _, _, _, _, passed, _ = score_gains(cfg, rcfg, specs, J_L, gains)
    return np.asarray(passed, dtype=bool)


def _make_validation_callback(every, cfg, rcfg, specs, J_L, obs, feasible, out_dir, commit):
    from stable_baselines3.common.callbacks import BaseCallback

    class ValidationCallback(BaseCallback):
        """Validation success every eval_every timesteps. Selection uses feasible-only."""

        def __init__(self):
            super().__init__()
            self._last_block = 0
            self._last_eval_t = None
            self.best_feasible = -1.0
            self.best_all = float("nan")
            self.eval_path = out_dir / "eval.csv"
            self.best_path = out_dir / "best"
            self.eval_path.write_text(
                f"# commit {commit}\n"
                "timestep,success_all,success_feasible,n_pass_all,n_pass_feasible,n,n_feasible\n"
            )

        def _on_step(self) -> bool:
            block = self.num_timesteps // every
            if block <= self._last_block:
                return True
            self._last_block = block
            self.eval_now(self.num_timesteps)
            return True

        def eval_now(self, t: int) -> None:
            if self._last_eval_t == int(t):
                return
            self._last_eval_t = int(t)
            passed = evaluate_policy(self.model, cfg, rcfg, specs, J_L, obs)
            n_all = int(passed.sum())
            n_feas = int(passed[feasible].sum())
            success_all = n_all / len(passed)
            success_feasible = n_feas / int(feasible.sum())
            row = {
                "timestep": int(t),
                "success_all": success_all,
                "success_feasible": success_feasible,
                "n_pass_all": n_all,
                "n_pass_feasible": n_feas,
                "n": len(passed),
                "n_feasible": int(feasible.sum()),
            }
            with self.eval_path.open("a", newline="") as fh:
                csv.DictWriter(fh, fieldnames=list(row)).writerow(row)
            self.logger.record("val/success_all", success_all)
            self.logger.record("val/success_feasible", success_feasible)
            if success_feasible > self.best_feasible:
                self.best_feasible = success_feasible
                self.best_all = success_all
                self.model.save(str(self.best_path))
            print(
                f"  t={t} val all {success_all:.3f} feasible {success_feasible:.3f} "
                f"(best feas {self.best_feasible:.3f})",
                flush=True,
            )

    return ValidationCallback()


def train_one(train_cfg, variant: str, seed: int, cfg, spec_cfg, specs, J_L, obs, feasible, commit: str):
    from dataclasses import replace

    from gaingen.env import DEFAULT_REWARDS_PATH

    rcfg = replace(load_reward_config(DEFAULT_REWARDS_PATH, spec_cfg), variant=variant)
    out_dir = ROOT / train_cfg["out_dir"] / variant / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.yaml").write_text(yaml.safe_dump({
        "commit": commit, "variant": variant, "seed": seed,
        "total_timesteps": train_cfg["total_timesteps"],
        "n_envs": train_cfg["n_envs"], "n_steps": train_cfg["n_steps"],
    }, sort_keys=False))
    model = make_ppo(train_cfg, cfg, reward_variant=variant, seed=seed)
    cb = _make_validation_callback(
        int(train_cfg["eval_every"]), cfg, rcfg, specs, J_L, obs, feasible, out_dir, commit)
    t0 = time.perf_counter()
    model.learn(
        total_timesteps=int(train_cfg["total_timesteps"]),
        callback=cb,
        tb_log_name=f"m4_{variant}_seed{seed}",
        progress_bar=False,
    )
    cb.eval_now(model.num_timesteps)
    model.save(str(out_dir / "final"))
    elapsed = time.perf_counter() - t0
    summary = {
        "commit": commit, "variant": variant, "seed": seed,
        "best_success_all": cb.best_all,
        "best_success_feasible": cb.best_feasible,
        "seconds": elapsed, "timesteps": int(model.num_timesteps),
    }
    (out_dir / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    print(f"{variant} seed {seed}: best feasible {cb.best_feasible:.3f} in {elapsed/60:.1f} min", flush=True)
    return summary


def plot_curves(train_cfg, commit: str) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    colors = {"pass_fail": "C0", "graded": "C1"}
    for variant in train_cfg["variants"]:
        series = []
        for seed in train_cfg["seeds"]:
            path = ROOT / train_cfg["out_dir"] / variant / f"seed{seed}" / "eval.csv"
            if not path.exists():
                continue
            rows = list(csv.DictReader(l for l in path.open() if not l.startswith("#")))
            if not rows:
                continue
            t = np.array([int(r["timestep"]) for r in rows])
            y = np.array([float(r["success_feasible"]) for r in rows])
            series.append((t, y))
            ax.plot(t, y, color=colors[variant], alpha=0.35, lw=1)
        if not series:
            continue
        t0 = series[0][0]
        mean = np.mean([np.interp(t0, t, y) for t, y in series], axis=0)
        ax.plot(t0, mean, color=colors[variant], lw=2, label=variant.replace("_", "/"))
    ax.set_xlabel("episodes")
    ax.set_ylabel("validation success (oracle-feasible)")
    ax.set_title("M4 learning curves")
    ax.legend(frameon=False)
    fig.tight_layout()
    out = ROOT / "figures" / "m4_learning_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=DEFAULT_M4_PATH)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    args = ap.parse_args()
    commit = git_commit(allow_dirty=args.allow_dirty, cwd=ROOT)
    train_cfg = load_train_config(args.config)
    variants = args.variants or list(train_cfg["variants"])
    seeds = args.seeds or list(train_cfg["seeds"])
    cfg = load_config()
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    specs, J_L, obs, feasible = load_validation(cfg, spec_cfg)
    print(f"commit {commit}; validation {feasible.sum()}/{len(feasible)} oracle-feasible", flush=True)
    summaries = []
    t0 = time.perf_counter()
    for variant in variants:
        for seed in seeds:
            summaries.append(
                train_one(train_cfg, variant, seed, cfg, spec_cfg, specs, J_L, obs, feasible, commit))
    fig = plot_curves(train_cfg, commit)
    elapsed = time.perf_counter() - t0
    by_var = {}
    for variant in variants:
        feas = [s["best_success_feasible"] for s in summaries if s["variant"] == variant]
        alls = [s["best_success_all"] for s in summaries if s["variant"] == variant]
        by_var[variant] = {
            "best_success_feasible": feas,
            "median_feasible": float(np.median(feas)),
            "best_success_all": alls,
            "median_all": float(np.median(alls)),
        }
    winner = max(by_var, key=lambda v: by_var[v]["median_feasible"])
    out = {
        "commit": commit,
        "elapsed_s": elapsed,
        "headline_winner": winner,
        "variants": by_var,
        "runs": summaries,
        "learning_curves": str(fig.relative_to(ROOT)),
    }
    dest = ROOT / train_cfg["out_dir"] / "summary.yaml"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"\nheadline winner: {winner} (median feasible {by_var[winner]['median_feasible']:.3f})")
    print(f"wall {elapsed/3600:.2f} h -> {fig.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
