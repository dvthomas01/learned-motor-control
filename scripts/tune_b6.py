"""Score the declared B6 grid on oracle-feasible validation cases. Validation only.

Nine settings: alpha in {2, 4, 8} and margin in {1.0, 1.2, 1.5}. The winner is
the highest feasible-validation success. A tie keeps the earliest setting,
alpha first, then margin. Does not read a test split.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import yaml

from gaingen.baselines.pole_placement import load_pole_placement_config, pole_placement_gains
from gaingen.config import load_config
from gaingen.env import DEFAULT_REWARDS_PATH, score_gains
from gaingen.reporting import b2_envelope_mask, load_b2_envelope, subset_success
from gaingen.rewards import load_reward_config
from gaingen.runmeta import git_commit
from gaingen.specs import Specs, load_spec_config

ROOT = Path(__file__).resolve().parents[1]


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--specs", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--tags", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    spec_cfg = load_spec_config(args.specs, cfg)
    rcfg = load_reward_config(DEFAULT_REWARDS_PATH, spec_cfg)
    formula = load_pole_placement_config()
    specs, J_L, tau, feasible = _validation(args.splits, args.tags)
    envelope = b2_envelope_mask(specs.T_r_max, specs.T_s_max, specs.OS_max, load_b2_envelope())
    settings = []
    for alpha in formula.alphas:
        for margin in formula.margins:
            gains, clipped = pole_placement_gains(
                J_L, specs.T_r_max, specs.T_s_max, specs.OS_max, cfg, alpha, margin, formula,
            )
            _, _, _, _, _, passed, _ = score_gains(cfg, rcfg, specs, J_L, gains, tau_ext=tau)
            passed = np.asarray(passed, dtype=bool)
            env = subset_success(passed, envelope)
            feas = subset_success(passed, feasible)
            settings.append({
                "alpha": alpha,
                "margin": margin,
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
            })
            print(
                f"alpha {alpha:g} margin {margin:g}  feasible {feas['n_pass']}/{feas['n']} "
                f"({feas['rate']:.3f})  envelope {env['n_pass']}/{env['n']}  "
                f"clip {clipped.any(axis=1).mean():.3f}",
                flush=True,
            )
    best = max(settings, key=lambda s: s["success_feasible"])
    # max() keeps the first maximum, and settings are in alpha-then-margin order.
    out = {
        "commit": git_commit(allow_dirty=args.allow_dirty, cwd=ROOT),
        "split": "validation",
        "tie_break": "earliest alpha, then earliest margin",
        "uses_tau_ext_hat": False,
        "n_feasible": int(feasible.sum()),
        "n_envelope": int(envelope.sum()),
        "alpha": best["alpha"],
        "margin": best["margin"],
        "settings": settings,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"chose alpha {best['alpha']:g} margin {best['margin']:g} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
