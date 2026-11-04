"""B3: tune up to 6 hand-shaped weight settings on seed 0 at 1M, then 5 seeds × 3M."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from gaingen.config import load_config
from gaingen.runmeta import git_commit
from gaingen.specs import load_spec_config
from gaingen.train import load_train_config

import train_m4

DEFAULT_B3 = ROOT / "configs" / "train_b3.yaml"


def with_weights(train_cfg: dict, setting: dict, *, tune: bool) -> dict:
    t = dict(train_cfg)
    t["hand_shaped"] = {k: float(setting[k]) for k in ("w_iae", "w_os", "w_ts")}
    t["variants"] = [setting["name"]]
    t["tb_prefix"] = "b3"
    if tune:
        t["out_dir"] = train_cfg["tune_out_dir"]
        t["total_timesteps"] = int(train_cfg["tune_timesteps"])
        t["min_timesteps"] = int(train_cfg["tune_timesteps"])
        t["early_stop_patience"] = 10**18
        t["seeds"] = [0]
    else:
        t["out_dir"] = train_cfg["out_dir"]
        t["seeds"] = list(train_cfg["seeds"])
    return t


def run_loop(tcfg, cfg, spec_cfg, specs, J_L, obs, feasible, commit: str, tau_ext=None):
    summaries = []
    for variant in tcfg["variants"]:
        for seed in tcfg["seeds"]:
            seed_dir = ROOT / tcfg["out_dir"] / variant / f"seed{seed}"
            summary_path = seed_dir / "summary.yaml"
            if summary_path.exists():
                existing = yaml.safe_load(summary_path.read_text())
                print(f"skip complete {variant} seed {seed} (t={existing.get('timesteps')})", flush=True)
                summaries.append(existing)
                continue
            if seed_dir.exists():
                import shutil
                print(f"incomplete {variant} seed {seed}; restarting from scratch", flush=True)
                shutil.rmtree(seed_dir)
            summaries.append(
                train_m4.train_one(
                    tcfg, variant, seed, cfg, spec_cfg, specs, J_L, obs, feasible, commit, tau_ext,
                )
            )
    return summaries


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=DEFAULT_B3)
    ap.add_argument("--specs", type=Path, default=ROOT / "configs" / "specs.yaml")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--tune-only", action="store_true")
    ap.add_argument("--full-only", action="store_true")
    args = ap.parse_args()
    commit = git_commit(allow_dirty=args.allow_dirty, cwd=ROOT)
    train_cfg = load_train_config(args.config)
    cfg = load_config()
    spec_cfg = load_spec_config(args.specs, cfg)
    specs, J_L, obs, feasible, tau = train_m4.load_validation(cfg, spec_cfg)
    print(f"commit {commit}; B3 validation {feasible.sum()}/{len(feasible)} oracle-feasible", flush=True)
    t0 = time.perf_counter()
    grid = list(train_cfg["weight_grid"])
    if len(grid) > 6:
        raise ValueError("B3 tuning budget is at most 6 weight settings")

    if not args.full_only:
        tune_rows = []
        for setting in grid:
            tcfg = with_weights(train_cfg, setting, tune=True)
            print(f"\n=== tune {setting['name']} {tcfg['hand_shaped']} seed 0, 1M ===", flush=True)
            summaries = run_loop(tcfg, cfg, spec_cfg, specs, J_L, obs, feasible, commit, tau)
            s = summaries[0]
            tune_rows.append({
                "name": setting["name"], **tcfg["hand_shaped"],
                "best_success_feasible": s["best_success_feasible"],
                "best_success_all": s["best_success_all"],
                "best_success_envelope": s.get("best_success_envelope"),
                "n_envelope": s.get("n_envelope"),
                "timesteps": s["timesteps"],
            })
        winner_row = max(tune_rows, key=lambda r: r["best_success_feasible"])
        tune_path = ROOT / train_cfg["tune_out_dir"] / "summary.yaml"
        tune_path.parent.mkdir(parents=True, exist_ok=True)
        tune_path.write_text(yaml.safe_dump({
            "commit": commit, "winner": winner_row["name"], "settings": tune_rows,
        }, sort_keys=False))
        print(f"\nB3 tuning winner: {winner_row['name']} feas {winner_row['best_success_feasible']:.3f}", flush=True)
        winner_name = winner_row["name"]
    else:
        winner_name = yaml.safe_load((ROOT / train_cfg["tune_out_dir"] / "summary.yaml").read_text())["winner"]

    if args.tune_only:
        print(f"tune-only wall {(time.perf_counter()-t0)/3600:.2f} h")
        return

    setting = next(s for s in grid if s["name"] == winner_name)
    tcfg = with_weights(train_cfg, setting, tune=False)
    print(f"\n=== full B3 {setting['name']} seeds {tcfg['seeds']} 3M ===", flush=True)
    summaries = run_loop(tcfg, cfg, spec_cfg, specs, J_L, obs, feasible, commit, tau)
    feas = [s["best_success_feasible"] for s in summaries]
    alls = [s["best_success_all"] for s in summaries]
    envs = [s.get("best_success_envelope") for s in summaries]
    fig = train_m4.plot_curves(tcfg, commit)
    out = {
        "commit": commit,
        "elapsed_s": time.perf_counter() - t0,
        "weights": {k: setting[k] for k in ("name", "w_iae", "w_os", "w_ts")},
        "best_success_feasible": feas,
        "median_feasible": float(np.median(feas)),
        "best_success_all": alls,
        "median_all": float(np.median(alls)),
        "best_success_envelope": envs,
        "median_envelope": float(np.median(envs)),
        "n_envelope": summaries[0].get("n_envelope") if summaries else None,
        "runs": summaries,
        "learning_curves": str(fig.relative_to(ROOT)),
    }
    dest = ROOT / tcfg["out_dir"] / "summary.yaml"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"B3 median feasible {out['median_feasible']:.3f} wall {out['elapsed_s']/3600:.2f} h")


if __name__ == "__main__":
    main()
