"""Train B5 MLPs. Full 20k labels, 5 seeds; 1k and 5k subsets, seed 0 only."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from gaingen.baselines.amortized import GainMLP, predict_actions
from gaingen.config import load_config
from gaingen.controller import gains_from_normalized
from gaingen.env import DEFAULT_REWARDS_PATH, normalize_context, score_gains
from gaingen.rewards import load_reward_config
from gaingen.runmeta import git_commit
from gaingen.specs import Specs, load_spec_config
from gaingen.train import load_train_config

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_B5 = ROOT / "configs" / "train_b5.yaml"
VAL_NPZ = ROOT / "experiments" / "splits" / "validation.npz"
VAL_TAGS = ROOT / "experiments" / "results" / "oracle_tags" / "validation.csv"


def load_labels(path: Path, spec_cfg, cfg, n: int | None = None):
    rows = list(csv.DictReader(l for l in path.open() if not l.startswith("#")))
    if n is not None:
        rows = rows[:n]
    specs = Specs(**{k: np.array([float(r[k]) for r in rows]) for k in ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")})
    J_L = np.array([float(r["J_L"]) for r in rows])
    obs = normalize_context(specs, J_L, spec_cfg, cfg)
    actions = np.column_stack([
        np.array([float(r[k]) for r in rows]) for k in ("a_K_p", "a_K_i", "a_K_d")
    ]).astype(np.float32)
    return obs, actions, rows


def load_validation(cfg, spec_cfg):
    data = np.load(VAL_NPZ)
    rows = sorted(
        csv.DictReader(l for l in VAL_TAGS.open() if not l.startswith("#")),
        key=lambda r: int(r["case"]),
    )
    specs = Specs(**{k: np.asarray(data[k]) for k in ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")})
    J_L = np.asarray(data["J_L"])
    obs = normalize_context(specs, J_L, spec_cfg, cfg)
    feasible = np.array([str(r["passed"]) == "True" for r in rows])
    return specs, J_L, obs, feasible


def evaluate(model, cfg, rcfg, specs, J_L, obs, feasible):
    actions = predict_actions(model, obs)
    gains = gains_from_normalized(actions, cfg.gain_ranges)
    _, _, _, _, _, passed, _ = score_gains(cfg, rcfg, specs, J_L, gains)
    passed = np.asarray(passed, dtype=bool)
    return float(passed.mean()), float(passed[feasible].mean())


def train_one(obs, actions, val, cfg, rcfg, b5, seed: int, out_dir: Path, n_labels: int, commit: str):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GainMLP(b5["net_arch"])
    opt = torch.optim.Adam(model.parameters(), lr=float(b5["learning_rate"]))
    ds = TensorDataset(torch.as_tensor(obs), torch.as_tensor(actions))
    loader = DataLoader(ds, batch_size=int(b5["batch_size"]), shuffle=True)
    specs, J_L, vobs, feasible = val
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_path = out_dir / "eval.csv"
    eval_path.write_text("# commit {}\nepoch,mse,success_all,success_feasible\n".format(commit))
    best_feas, best_all, best_state = -1.0, float("nan"), None
    t0 = time.perf_counter()
    for epoch in range(1, int(b5["epochs"]) + 1):
        model.train()
        total, n = 0.0, 0
        for xb, yb in loader:
            pred = model(xb)
            loss = nn.functional.mse_loss(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(xb)
            n += len(xb)
        mse = total / max(n, 1)
        if epoch % int(b5["eval_every_epochs"]) == 0:
            s_all, s_feas = evaluate(model, cfg, rcfg, specs, J_L, vobs, feasible)
            with eval_path.open("a") as fh:
                fh.write(f"{epoch},{mse},{s_all},{s_feas}\n")
            if s_feas > best_feas:
                best_feas, best_all = s_feas, s_all
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  n={n_labels} seed {seed} epoch {epoch} mse {mse:.4f} feas {s_feas:.3f} (best {best_feas:.3f})", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), out_dir / "best.pt")
    summary = {
        "commit": commit, "n_labels": n_labels, "seed": seed,
        "best_success_feasible": best_feas, "best_success_all": best_all,
        "seconds": time.perf_counter() - t0, "epochs": int(b5["epochs"]),
    }
    (out_dir / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=DEFAULT_B5)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    commit = git_commit(allow_dirty=args.allow_dirty, cwd=ROOT)
    b5 = load_train_config(args.config)
    cfg = load_config()
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(DEFAULT_REWARDS_PATH, spec_cfg)
    labels = ROOT / b5["labels_path"]
    if not labels.exists():
        raise FileNotFoundError(f"run make_b5_labels.py first: {labels}")
    obs_full, act_full, _ = load_labels(labels, spec_cfg, cfg)
    val = load_validation(cfg, spec_cfg)
    print(f"commit {commit}; {len(obs_full)} labels", flush=True)
    runs = []
    t0 = time.perf_counter()
    for n in b5["subset_sizes"]:
        seeds = list(b5["full_seeds"]) if int(n) == int(b5["n_labels"]) else [int(b5["subset_seed"])]
        for seed in seeds:
            out_dir = ROOT / b5["out_dir"] / f"n{n}" / f"seed{seed}"
            if (out_dir / "summary.yaml").exists():
                runs.append(yaml.safe_load((out_dir / "summary.yaml").read_text()))
                print(f"skip n={n} seed {seed}", flush=True)
                continue
            print(f"\n=== B5 n={n} seed {seed} ===", flush=True)
            runs.append(train_one(obs_full[:n], act_full[:n], val, cfg, rcfg, b5, seed, out_dir, n, commit))
    dest = ROOT / b5["out_dir"] / "summary.yaml"
    by = {}
    for n in b5["subset_sizes"]:
        recs = [r for r in runs if int(r["n_labels"]) == int(n)]
        feas = [r["best_success_feasible"] for r in recs]
        by[int(n)] = {
            "seeds": [r["seed"] for r in recs],
            "best_success_feasible": feas,
            "median_feasible": float(np.median(feas)),
            "best_success_all": [r["best_success_all"] for r in recs],
        }
    dest.write_text(yaml.safe_dump({
        "commit": commit, "elapsed_s": time.perf_counter() - t0, "by_n": by, "runs": runs,
    }, sort_keys=False))
    print(yaml.safe_dump(by, sort_keys=False))


if __name__ == "__main__":
    main()
