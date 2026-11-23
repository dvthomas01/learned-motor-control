"""M4: train pass/fail and graded PPO, paired seeds 0-4. Validation only. No test splits."""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import yaml

from gaingen.config import load_config
from gaingen.controller import gains_from_normalized
from gaingen.diagnostics import failure_fractions, should_stop_seed
from gaingen.env import normalize_context, score_gains
from gaingen.reporting import b2_envelope_mask, load_b2_envelope, subset_success
from gaingen.rewards import VARIANTS, load_reward_config
from gaingen.runmeta import git_commit
from gaingen.specs import Specs, load_spec_config
from gaingen.train import DEFAULT_M4_PATH, load_train_config, make_ppo

ROOT = Path(__file__).resolve().parents[1]


def _val_paths():
    splits = Path(os.environ.get("GAINGEN_SPLITS_DIR", ROOT / "experiments" / "splits"))
    tags = Path(os.environ.get("GAINGEN_ORACLE_TAGS_DIR", ROOT / "experiments" / "results" / "oracle_tags"))
    return splits / "validation.npz", tags / "validation.csv"


def load_validation(cfg, spec_cfg):
    val_npz, val_tags = _val_paths()
    data = np.load(val_npz)
    rows = sorted(
        csv.DictReader(l for l in val_tags.open() if not l.startswith("#")),
        key=lambda r: int(r["case"]),
    )
    n = len(data["J_L"])
    if len(rows) != n:
        raise RuntimeError(f"validation tags {len(rows)} != split {n}")
    specs = Specs(**{k: np.asarray(data[k]) for k in ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")})
    J_L = np.asarray(data["J_L"])
    tau = np.asarray(data["tau_ext"], dtype=float) if "tau_ext" in data.files else None
    obs = normalize_context(specs, J_L, spec_cfg, cfg, tau_ext_hat=tau)
    feasible = np.array([str(r["passed"]) == "True" for r in rows])
    if not np.any(feasible):
        raise RuntimeError("validation split has no oracle-feasible cases")
    return specs, J_L, obs, feasible, tau


def evaluate_policy(model, cfg, rcfg, specs, J_L, obs, tau_ext=None):
    actions, _ = model.policy.predict(obs, deterministic=True)
    gains = gains_from_normalized(np.asarray(actions, dtype=np.float64), cfg.gain_ranges)
    m, _, stable, _, _, passed, _ = score_gains(cfg, rcfg, specs, J_L, gains, tau_ext=tau_ext)
    return np.asarray(passed, dtype=bool), m, np.asarray(stable, dtype=bool)


def _make_validation_callback(every, cfg, rcfg, specs, J_L, obs, feasible, out_dir, commit, min_t, patience, tau_ext=None, envelope=None):
    from stable_baselines3.common.callbacks import BaseCallback

    class ValidationCallback(BaseCallback):
        """Validation success every eval_every timesteps. Selection uses feasible-only."""

        def __init__(self):
            super().__init__()
            self._last_block = 0
            self._last_eval_t = None
            self.best_feasible = -1.0
            self.best_all = float("nan")
            self.best_envelope = float("nan")
            self.best_n_envelope = 0
            self.last_high_t = 0
            self.eval_path = out_dir / "eval.csv"
            self.best_path = out_dir / "best"
            self.eval_path.write_text(
                f"# commit {commit}\n"
                "timestep,success_all,success_feasible,n_pass_all,n_pass_feasible,"
                "n,n_feasible,success_envelope,n_pass_envelope,n_envelope,"
                "unstable,diverged,unsettled,"
                "fail_rise,fail_settle,fail_overshoot,fail_ess\n"
            )

        def _on_step(self) -> bool:
            block = self.num_timesteps // every
            if block <= self._last_block:
                return True
            self._last_block = block
            self.eval_now(self.num_timesteps)
            if should_stop_seed(self.num_timesteps, self.last_high_t, min_t, patience):
                print(
                    f"  early stop at t={self.num_timesteps} "
                    f"(last high {self.last_high_t}, patience {patience})",
                    flush=True,
                )
                return False
            return True

        def eval_now(self, t: int) -> None:
            if self._last_eval_t == int(t):
                return
            self._last_eval_t = int(t)
            passed, m, stable = evaluate_policy(self.model, cfg, rcfg, specs, J_L, obs, tau_ext)
            n_all = int(passed.sum())
            n_feas = int(passed[feasible].sum())
            success_all = n_all / len(passed)
            success_feasible = n_feas / int(feasible.sum())
            fr = failure_fractions(m, specs, stable)
            env = subset_success(passed, envelope)
            row = {
                "timestep": int(t),
                "success_all": success_all,
                "success_feasible": success_feasible,
                "n_pass_all": n_all,
                "n_pass_feasible": n_feas,
                "n": len(passed),
                "n_feasible": int(feasible.sum()),
                "success_envelope": env["rate"],
                "n_pass_envelope": env["n_pass"],
                "n_envelope": env["n"],
                **fr,
            }
            with self.eval_path.open("a", newline="") as fh:
                csv.DictWriter(fh, fieldnames=list(row)).writerow(row)
            self.logger.record("val/success_all", success_all)
            self.logger.record("val/success_feasible", success_feasible)
            if success_feasible > self.best_feasible:
                self.best_feasible = success_feasible
                self.best_all = success_all
                self.best_envelope = env["rate"]
                self.best_n_envelope = env["n"]
                self.last_high_t = int(t)
                self.model.save(str(self.best_path))
            print(
                f"  t={t} val all {success_all:.3f} feasible {success_feasible:.3f} "
                f"(best feas {self.best_feasible:.3f})",
                flush=True,
            )

    return ValidationCallback()


def train_one(train_cfg, variant: str, seed: int, cfg, spec_cfg, specs, J_L, obs, feasible, commit: str, tau_ext=None):
    from dataclasses import replace

    from gaingen.env import DEFAULT_REWARDS_PATH

    spec_variant = variant if variant in VARIANTS else train_cfg.get("spec_variant", "pass_fail")
    rcfg = replace(load_reward_config(DEFAULT_REWARDS_PATH, spec_cfg), variant=spec_variant)
    out_dir = ROOT / train_cfg["out_dir"] / variant / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.yaml").write_text(yaml.safe_dump({
        "commit": commit, "variant": variant, "seed": seed,
        "total_timesteps": train_cfg["total_timesteps"],
        "n_envs": train_cfg["n_envs"], "n_steps": train_cfg["n_steps"],
        "reward": train_cfg.get("reward", "spec"),
        "hand_shaped": train_cfg.get("hand_shaped"),
        "hand_shaped_fixed": train_cfg.get("hand_shaped_fixed"),
    }, sort_keys=False))
    model = make_ppo(
        train_cfg, cfg,
        reward_variant=spec_variant if train_cfg.get("reward", "spec") == "spec" else None,
        seed=seed,
        spec_cfg=spec_cfg,
    )
    envelope = b2_envelope_mask(
        specs.T_r_max, specs.T_s_max, specs.OS_max, load_b2_envelope(),
    )
    cb = _make_validation_callback(
        int(train_cfg["eval_every"]), cfg, rcfg, specs, J_L, obs, feasible, out_dir, commit,
        min_t=int(train_cfg.get("min_timesteps", 0)),
        patience=int(train_cfg.get("early_stop_patience", 10**18)),
        tau_ext=tau_ext,
        envelope=envelope,
    )
    t0 = time.perf_counter()
    model.learn(
        total_timesteps=int(train_cfg["total_timesteps"]),
        callback=cb,
        tb_log_name=f"{train_cfg.get('tb_prefix', 'm4')}_{variant}_seed{seed}",
        progress_bar=False,
    )
    cb.eval_now(model.num_timesteps)
    model.save(str(out_dir / "final"))
    elapsed = time.perf_counter() - t0
    summary = {
        "commit": commit, "variant": variant, "seed": seed,
        "best_success_all": cb.best_all,
        "best_success_feasible": cb.best_feasible,
        "best_success_envelope": cb.best_envelope,
        "n_envelope": cb.best_n_envelope,
        "seconds": elapsed, "timesteps": int(model.num_timesteps),
    }
    (out_dir / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    print(f"{variant} seed {seed}: best feasible {cb.best_feasible:.3f} in {elapsed/60:.1f} min", flush=True)
    return summary


def load_completed_seed(seed_dir: Path) -> dict | None:
    """Summary of a finished seed, or None if the seed has no completion marker.

    A run killed between saving final.zip and writing summary.yaml is still complete.
    Its summary is rebuilt from eval.csv, in memory only. Wall time is not recoverable.
    Raises if summary.yaml is invalid, final.zip does not load, or its records are missing.
    The folder is kept in each case.
    """
    summary_path = seed_dir / "summary.yaml"
    if summary_path.exists():
        summary = yaml.safe_load(summary_path.read_text())
        if not isinstance(summary, dict):
            raise RuntimeError(f"{summary_path} is not a valid summary; folder kept, check it by hand")
        return summary
    final = seed_dir / "final.zip"
    if not final.exists():
        return None
    from stable_baselines3 import PPO

    try:
        PPO.load(str(final), device="cpu")
    except Exception as err:
        raise RuntimeError(f"{final} exists but does not load; folder kept, check it by hand") from err
    meta = yaml.safe_load((seed_dir / "meta.yaml").read_text())
    lines = (seed_dir / "eval.csv").read_text().splitlines()
    rows = list(csv.DictReader(l for l in lines if not l.startswith("#")))
    best = max(rows, key=lambda r: float(r["success_feasible"]))  # ties keep the earliest, as in training
    return {
        "commit": meta["commit"], "variant": meta["variant"], "seed": meta["seed"],
        "best_success_all": float(best["success_all"]),
        "best_success_feasible": float(best["success_feasible"]),
        "best_success_envelope": float(best["success_envelope"]),
        "n_envelope": int(best["n_envelope"]),
        "seconds": None, "timesteps": int(rows[-1]["timestep"]),
    }


def plot_curves(train_cfg, commit: str) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    colors = {"pass_fail": "C0", "graded": "C1"}
    for i, variant in enumerate(train_cfg["variants"]):
        color = colors.get(variant, f"C{i}")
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
            ax.plot(t, y, color=color, alpha=0.35, lw=1)
        if not series:
            continue
        t0 = series[0][0]
        mean = np.mean([np.interp(t0, t, y) for t, y in series], axis=0)
        ax.plot(t0, mean, color=color, lw=2, label=variant.replace("_", "/"))
    ax.set_xlabel("episodes")
    ax.set_ylabel("validation success (oracle-feasible)")
    ax.set_title(f"{Path(train_cfg['out_dir']).name} learning curves")
    ax.legend(frameon=False)
    fig.tight_layout()
    out = ROOT / "figures" / f"{Path(train_cfg['out_dir']).name}_learning_curves.png"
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
    ap.add_argument("--specs", type=Path, default=ROOT / "configs" / "specs.yaml")
    args = ap.parse_args()
    commit = git_commit(allow_dirty=args.allow_dirty, cwd=ROOT)
    train_cfg = load_train_config(args.config)
    variants = args.variants or list(train_cfg["variants"])
    seeds = args.seeds or list(train_cfg["seeds"])
    cfg = load_config()
    spec_cfg = load_spec_config(args.specs, cfg)
    specs, J_L, obs, feasible, tau = load_validation(cfg, spec_cfg)
    print(f"commit {commit}; validation {feasible.sum()}/{len(feasible)} oracle-feasible", flush=True)
    summaries = []
    t0 = time.perf_counter()
    for variant in variants:
        for seed in seeds:
            seed_dir = ROOT / train_cfg["out_dir"] / variant / f"seed{seed}"
            existing = load_completed_seed(seed_dir)
            if existing is not None:
                print(f"skip complete {variant} seed {seed} (t={existing.get('timesteps')})", flush=True)
                summaries.append(existing)
                continue
            if seed_dir.exists():
                print(f"incomplete {variant} seed {seed}; restarting from scratch", flush=True)
                import shutil
                shutil.rmtree(seed_dir)
            summaries.append(
                train_one(train_cfg, variant, seed, cfg, spec_cfg, specs, J_L, obs, feasible, commit, tau))
    fig = plot_curves(train_cfg, commit)
    elapsed = time.perf_counter() - t0
    by_var = {}
    for variant in variants:
        rows = [s for s in summaries if s["variant"] == variant]
        feas = [s["best_success_feasible"] for s in rows]
        alls = [s["best_success_all"] for s in rows]
        env = [s.get("best_success_envelope", float("nan")) for s in rows]
        by_var[variant] = {
            "best_success_feasible": feas,
            "median_feasible": float(np.median(feas)),
            "best_success_all": alls,
            "median_all": float(np.median(alls)),
            "best_success_envelope": env,
            "median_envelope": float(np.nanmedian(env)),
            "n_envelope": int(rows[0].get("n_envelope", 0)) if rows else 0,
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
