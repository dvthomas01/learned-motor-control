"""Integral-action diagnostic on M4 3M best checkpoints. Validation only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from stable_baselines3 import PPO

from gaingen.checkpoints import load_manifest, verify_and_path
from gaingen.config import load_config
from gaingen.controller import gains_from_normalized
from gaingen.diagnostics import load_band
from gaingen.env import DEFAULT_REWARDS_PATH, normalize_context, score_gains
from gaingen.rewards import load_reward_config
from gaingen.specs import Specs, load_spec_config

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments" / "results" / "m4_3m" / "MANIFEST.csv"
VAL_NPZ = ROOT / "experiments" / "splits" / "validation.npz"
VAL_TAGS = ROOT / "experiments" / "results" / "oracle_tags" / "validation.csv"
OUT = ROOT / "experiments" / "results" / "m4_3m" / "ki_diagnostic.yaml"
KI_ATOL = 1e-9


def load_validation(cfg, spec_cfg):
    import csv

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


def success(passed: np.ndarray, feasible: np.ndarray) -> dict:
    return {
        "success_all": float(passed.mean()),
        "n_pass_all": int(passed.sum()),
        "success_feasible": float(passed[feasible].mean()),
        "n_pass_feasible": int(passed[feasible].sum()),
    }


def by_band(passed: np.ndarray, J_L: np.ndarray, bands: np.ndarray, feasible: np.ndarray) -> dict:
    out = {}
    for name in ("light", "medium", "heavy"):
        m = bands == name
        out[name] = {
            "n": int(m.sum()),
            "n_feasible": int((m & feasible).sum()),
            "success_all": float(passed[m].mean()) if m.any() else float("nan"),
            "success_feasible": float(passed[m & feasible].mean()) if (m & feasible).any() else float("nan"),
        }
    return out


def main() -> None:
    cfg = load_config()
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(DEFAULT_REWARDS_PATH, spec_cfg)
    specs, J_L, obs, feasible = load_validation(cfg, spec_cfg)
    ki_floor = float(cfg.gain_ranges.low[1])
    bands = load_band(J_L, cfg.load.J_L_train_min, cfg.load.J_L_train_max)
    rows = [r for r in load_manifest(MANIFEST) if r["kind"] == "best"]
    by_var: dict[str, list] = {"pass_fail": [], "graded": []}
    for row in rows:
        path = verify_and_path(row, ROOT)
        model = PPO.load(str(path), device="cpu")
        actions, _ = model.policy.predict(obs, deterministic=True)
        gains = gains_from_normalized(np.asarray(actions, dtype=np.float64), cfg.gain_ranges)
        ki = gains[:, 1]
        at_floor = ki <= ki_floor * (1.0 + KI_ATOL)
        _, _, _, _, _, passed, _ = score_gains(cfg, rcfg, specs, J_L, gains)
        passed = np.asarray(passed, dtype=bool)
        gains_off = gains.copy()
        gains_off[:, 1] = ki_floor
        _, _, _, _, _, passed_off, _ = score_gains(cfg, rcfg, specs, J_L, gains_off)
        passed_off = np.asarray(passed_off, dtype=bool)
        rec = {
            "seed": int(row["seed"]),
            "ki_p10": float(np.quantile(ki, 0.10)),
            "ki_p50": float(np.quantile(ki, 0.50)),
            "ki_p90": float(np.quantile(ki, 0.90)),
            "ki_min": float(ki.min()),
            "ki_max": float(ki.max()),
            "frac_at_floor": float(at_floor.mean()),
            "n_at_floor": int(at_floor.sum()),
            "as_trained": {**success(passed, feasible), "by_band": by_band(passed, J_L, bands, feasible)},
            "ki_forced_floor": {
                **success(passed_off, feasible),
                "by_band": by_band(passed_off, J_L, bands, feasible),
                "passes_kept": int((passed & passed_off).sum()),
                "n_original_pass": int(passed.sum()),
                "frac_passes_kept": float((passed & passed_off).sum() / max(int(passed.sum()), 1)),
            },
        }
        by_var[row["variant"]].append(rec)
        print(
            f"{row['variant']} seed {row['seed']}: Ki floor frac {rec['frac_at_floor']:.3f} "
            f"feas {rec['as_trained']['success_feasible']:.3f} -> "
            f"{rec['ki_forced_floor']['success_feasible']:.3f} "
            f"(kept {rec['ki_forced_floor']['frac_passes_kept']:.3f})",
            flush=True,
        )

    summary = {"ki_floor": ki_floor, "ki_floor_unit": "A/(rad·s)", "variants": {}}
    for variant, recs in by_var.items():
        kept = [r["ki_forced_floor"]["frac_passes_kept"] for r in recs]
        summary["variants"][variant] = {
            "median_frac_at_floor": float(np.median([r["frac_at_floor"] for r in recs])),
            "median_ki_p50": float(np.median([r["ki_p50"] for r in recs])),
            "median_feas_as_trained": float(np.median([r["as_trained"]["success_feasible"] for r in recs])),
            "median_feas_ki_floor": float(np.median([r["ki_forced_floor"]["success_feasible"] for r in recs])),
            "median_frac_passes_kept": float(np.median(kept)),
            "seeds": recs,
        }
    OUT.write_text(yaml.safe_dump(summary, sort_keys=False))
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
