"""B6 ideal-plant ablation and the declared second tuning round. Validation only.

Ablation uses the first-round winner (alpha 4, margin 1.5, c = 1). The plant
starts rigid: friction, backlash, current lag, voltage limit, and saturation
off, viscous terms off, and a stiff damped shaft. Each row turns one of those
back on. Load torque is the validation tau_ext; every other row uses zero.

The second round is alpha = 4, margin in {1.5, 2, 3}, c in {1, 0.5, 0.25},
scored on oracle-feasible validation. A tie keeps the earliest row, which is
the first-round winner. Does not read a test split.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from gaingen.baselines.pole_placement import (
    load_pole_placement_extension,
    pole_placement_gains,
)
from gaingen.config import load_config
from gaingen.env import DEFAULT_REWARDS_PATH, score_gains
from gaingen.reporting import b2_envelope_mask, load_b2_envelope, subset_success
from gaingen.rewards import load_reward_config
from gaingen.runmeta import git_commit
from gaingen.specs import Specs, load_spec_config

ROOT = Path(__file__).resolve().parents[1]
# Compliance frequency (rad/s) at the heaviest training load, so every lighter
# load is stiffer. The fast damped pole needs more RK4 substeps than the
# 10 kHz default; 40 keeps that shaft from diverging.
RIGID_RAD_S = 2000.0
RIGID_ZETA = 0.7
ABLATION_SUBSTEPS = 40


def _validation(splits: Path, tags: Path):
    data = np.load(splits / "validation.npz")
    rows = sorted(
        csv.DictReader(l for l in (tags / "validation.csv").open() if not l.startswith("#")),
        key=lambda r: int(r["case"]),
    )
    if len(rows) != len(data["J_L"]):
        raise RuntimeError(f"validation tags {len(rows)} != split {len(data['J_L'])}")
    specs = Specs(**{k: np.asarray(data[k], dtype=float) for k in ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")})
    J_L = np.asarray(data["J_L"], dtype=float)
    tau = np.asarray(data["tau_ext"], dtype=float) if "tau_ext" in data.files else None
    feasible = np.array([str(r["passed"]) == "True" for r in rows])
    if not np.any(feasible):
        raise RuntimeError("validation split has no oracle-feasible cases")
    return specs, J_L, tau, feasible


def _rigid_plant(plant, J_heavy: float):
    J_ref = plant.J_m * plant.N**2
    J_eq = J_ref * J_heavy / (J_ref + J_heavy)
    k_s = RIGID_RAD_S**2 * J_eq
    c_s = 2.0 * RIGID_ZETA * RIGID_RAD_S * J_eq
    return replace(
        plant,
        friction=False, backlash=False, current_lag=False, voltage_limit=False,
        saturation=False, compliance=True, b_m=0.0, b_L=0.0, tau_c=0.0,
        k_s=k_s, c_s=c_s,
    )


def _score_row(name: str, passed: np.ndarray, feasible: np.ndarray, envelope: np.ndarray) -> dict:
    feas = subset_success(passed, feasible)
    env = subset_success(passed, envelope)
    row = {
        "plant": name,
        "success_feasible": feas["rate"],
        "n_pass_feasible": feas["n_pass"],
        "n_feasible": feas["n"],
        "success_all": float(np.mean(passed)),
        "n_pass_all": int(np.sum(passed)),
        "success_envelope": env["rate"],
        "n_pass_envelope": env["n_pass"],
        "n_envelope": env["n"],
    }
    print(
        f"{name:16} feasible {feas['n_pass']}/{feas['n']} ({feas['rate']:.3f})  "
        f"envelope {env['n_pass']}/{env['n']}",
        flush=True,
    )
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--specs", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--tags", type=Path, required=True)
    ap.add_argument("--first-round", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    spec_cfg = load_spec_config(args.specs, cfg)
    rcfg = load_reward_config(DEFAULT_REWARDS_PATH, spec_cfg)
    specs, J_L, tau, feasible = _validation(args.splits, args.tags)
    envelope = b2_envelope_mask(specs.T_r_max, specs.T_s_max, specs.OS_max, load_b2_envelope())
    first = yaml.safe_load(args.first_round.read_text())
    alpha0, margin0 = float(first["alpha"]), float(first["margin"])
    gains0, _ = pole_placement_gains(
        J_L, specs.T_r_max, specs.T_s_max, specs.OS_max, cfg, alpha0, margin0, os_factor=1.0,
    )

    base = cfg.plant
    rigid = _rigid_plant(base, cfg.load.J_L_train_max)
    ablate_cfg = replace(cfg, sim=replace(cfg.sim, substeps=ABLATION_SUBSTEPS))
    plants = {
        "ideal": rigid,
        "compliance": replace(rigid, k_s=base.k_s, c_s=base.c_s),
        "friction": replace(rigid, friction=True, b_m=base.b_m, b_L=base.b_L, tau_c=base.tau_c),
        "backlash": replace(rigid, backlash=True),
        "lag": replace(rigid, current_lag=True),
        "voltage_limit": replace(rigid, voltage_limit=True),
        "saturation": replace(rigid, saturation=True),
        "load_torque": rigid,
    }
    ablation = []
    for name, plant in plants.items():
        torques = tau if name == "load_torque" else np.zeros(len(J_L))
        trial = replace(ablate_cfg, plant=plant)
        _, _, _, _, _, passed, _ = score_gains(trial, rcfg, specs, J_L, gains0, tau_ext=torques)
        ablation.append(_score_row(name, np.asarray(passed, dtype=bool), feasible, envelope))

    ext = load_pole_placement_extension()
    settings = []
    for margin in ext.margins:
        for c in ext.os_factors:
            gains, clipped = pole_placement_gains(
                J_L, specs.T_r_max, specs.T_s_max, specs.OS_max, cfg,
                ext.alpha, margin, os_factor=c,
            )
            _, _, _, _, _, passed, _ = score_gains(cfg, rcfg, specs, J_L, gains, tau_ext=tau)
            passed = np.asarray(passed, dtype=bool)
            feas = subset_success(passed, feasible)
            env = subset_success(passed, envelope)
            row = {
                "alpha": ext.alpha,
                "margin": margin,
                "os_factor": c,
                "success_feasible": feas["rate"],
                "n_pass_feasible": feas["n_pass"],
                "n_feasible": feas["n"],
                "success_all": float(passed.mean()),
                "n_pass_all": int(passed.sum()),
                "n": int(len(passed)),
                "success_envelope": env["rate"],
                "n_pass_envelope": env["n_pass"],
                "n_envelope": env["n"],
                "clip_any": float(clipped.any(axis=1).mean()),
                "clip_K_p": float(clipped[:, 0].mean()),
                "clip_K_i": float(clipped[:, 1].mean()),
                "clip_K_d": float(clipped[:, 2].mean()),
            }
            settings.append(row)
            print(
                f"alpha {ext.alpha:g} margin {margin:g} c {c:g}  "
                f"feasible {feas['n_pass']}/{feas['n']} ({feas['rate']:.3f})  "
                f"envelope {env['n_pass']}/{env['n']}  clip {row['clip_any']:.3f}",
                flush=True,
            )
    # max() keeps the first maximum. The first row is the first-round winner.
    best = max(settings, key=lambda s: s["success_feasible"])
    adopted = "first_grid" if best is settings[0] else "extension"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    commit = git_commit(allow_dirty=args.allow_dirty, cwd=ROOT)
    (args.out_dir / "b6_ablation.yaml").write_text(yaml.safe_dump({
        "commit": commit,
        "setting": {"alpha": alpha0, "margin": margin0, "os_factor": 1.0},
        "rigid_rad_s": RIGID_RAD_S,
        "rigid_at": "J_L_train_max",
        "substeps": ABLATION_SUBSTEPS,
        "rows": ablation,
    }, sort_keys=False))
    final = {
        "commit": commit,
        "split": "validation",
        "comparison_tags": "large-budget",
        "tie_break": "earliest margin, then earliest os_factor; this keeps the first round on a tie",
        "adopted_from": adopted,
        "alpha": best["alpha"],
        "margin": best["margin"],
        "os_factor": best["os_factor"],
        "uses_tau_ext_hat": False,
        "settings": settings,
    }
    (args.out_dir / "b6_final.yaml").write_text(yaml.safe_dump(final, sort_keys=False))
    print(
        f"adopted {adopted}: alpha {best['alpha']:g} margin {best['margin']:g} "
        f"c {best['os_factor']:g}",
        flush=True,
    )


if __name__ == "__main__":
    main()
