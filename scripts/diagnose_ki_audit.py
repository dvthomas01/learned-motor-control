"""K_i distribution and floor-forced validation success, both configs.

Best checkpoints of both envelope variants, plus the tagged oracle gains.
Does not retrain. Does not touch test splits.

    python scripts/diagnose_ki_audit.py --config both
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import yaml
from stable_baselines3 import PPO

from gaingen.config import load_config
from gaingen.controller import gains_from_normalized
from gaingen.diagnostics import load_band
from gaingen.env import DEFAULT_REWARDS_PATH, score_gains
from gaingen.rewards import load_reward_config
from gaingen.specs import load_spec_config

ROOT = Path(__file__).resolve().parents[1]
KI_ATOL = 1e-9


def _audit():
    import importlib.util
    import sys
    name = "audit_oracle_misses"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "audit_oracle_misses.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def success(passed: np.ndarray, feasible: np.ndarray) -> dict:
    return {
        "success_all": float(passed.mean()),
        "n_pass_all": int(passed.sum()),
        "success_feasible": float(passed[feasible].mean()) if feasible.any() else float("nan"),
        "n_pass_feasible": int(passed[feasible].sum()),
        "n_feasible": int(feasible.sum()),
    }


def by_band(passed: np.ndarray, bands: np.ndarray, feasible: np.ndarray) -> dict:
    out = {}
    for name in ("light", "medium", "heavy"):
        m = bands == name
        out[name] = {
            "n": int(m.sum()),
            "n_feasible": int((m & feasible).sum()),
            "success_all": float(passed[m].mean()) if m.any() else float("nan"),
            "success_feasible": float(passed[m & feasible].mean()) if (m & feasible).any() else float("nan"),
            "delta_feas_needs_pair": None,
        }
    return out


def ki_record(ki: np.ndarray, passed: np.ndarray, passed_off: np.ndarray, feasible: np.ndarray,
              bands: np.ndarray, ki_floor: float) -> dict:
    at_floor = ki <= ki_floor * (1.0 + KI_ATOL)
    as_tr = success(passed, feasible)
    off = success(passed_off, feasible)
    bands_tr = by_band(passed, bands, feasible)
    bands_off = by_band(passed_off, bands, feasible)
    delta = {}
    for name in ("light", "medium", "heavy"):
        delta[name] = {
            "as_trained": bands_tr[name],
            "ki_forced_floor": bands_off[name],
            "delta_success_feasible": (
                bands_off[name]["success_feasible"] - bands_tr[name]["success_feasible"]
            ),
            "delta_success_all": bands_off[name]["success_all"] - bands_tr[name]["success_all"],
        }
    return {
        "ki_p10": float(np.quantile(ki, 0.10)),
        "ki_p50": float(np.quantile(ki, 0.50)),
        "ki_p90": float(np.quantile(ki, 0.90)),
        "ki_min": float(ki.min()),
        "ki_max": float(ki.max()),
        "frac_at_floor": float(at_floor.mean()),
        "n_at_floor": int(at_floor.sum()),
        "as_trained": {**as_tr, "by_band": bands_tr},
        "ki_forced_floor": {
            **off,
            "by_band": bands_off,
            "passes_kept": int((passed & passed_off).sum()),
            "n_original_pass": int(passed.sum()),
            "frac_passes_kept": float((passed & passed_off).sum() / max(int(passed.sum()), 1)),
        },
        "delta_success_feasible": off["success_feasible"] - as_tr["success_feasible"],
        "delta_success_all": off["success_all"] - as_tr["success_all"],
        "delta_by_band": delta,
    }


def run_study(study) -> dict:
    cfg = load_config(study.plant)
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(DEFAULT_REWARDS_PATH, spec_cfg)
    mod = _audit()
    specs, J_L, obs, feasible, rows = mod._load_split(study, cfg, spec_cfg)
    ki_floor = float(cfg.gain_ranges.low[1])
    bands = load_band(J_L, cfg.load.J_L_train_min, cfg.load.J_L_train_max)
    by_var: dict[str, list] = {"pass_fail": [], "graded": []}
    for variant, seed, path in mod._best_checkpoints(study):
        model = PPO.load(str(path), device="cpu")
        actions, _ = model.policy.predict(obs, deterministic=True)
        gains = gains_from_normalized(np.asarray(actions, dtype=np.float64), cfg.gain_ranges)
        del model
        ki = gains[:, 1]
        _, _, _, _, _, passed, _ = score_gains(cfg, rcfg, specs, J_L, gains)
        passed = np.asarray(passed, dtype=bool)
        gains_off = gains.copy()
        gains_off[:, 1] = ki_floor
        _, _, _, _, _, passed_off, _ = score_gains(cfg, rcfg, specs, J_L, gains_off)
        passed_off = np.asarray(passed_off, dtype=bool)
        rec = {"seed": seed, **ki_record(ki, passed, passed_off, feasible, bands, ki_floor)}
        by_var[variant].append(rec)
        print(
            f"{study.name} {variant} seed {seed}: floor frac {rec['frac_at_floor']:.3f} "
            f"feas {rec['as_trained']['success_feasible']:.3f} -> "
            f"{rec['ki_forced_floor']['success_feasible']:.3f}",
            flush=True,
        )

    oracle_gains = np.array([[float(r["K_p"]), float(r["K_i"]), float(r["K_d"])] for r in rows])
    ki_o = oracle_gains[:, 1]
    _, _, _, _, _, passed_o, _ = score_gains(cfg, rcfg, specs, J_L, oracle_gains)
    passed_o = np.asarray(passed_o, dtype=bool)
    gains_off = oracle_gains.copy()
    gains_off[:, 1] = ki_floor
    _, _, _, _, _, passed_off_o, _ = score_gains(cfg, rcfg, specs, J_L, gains_off)
    passed_off_o = np.asarray(passed_off_o, dtype=bool)
    oracle = ki_record(ki_o, passed_o, passed_off_o, feasible, bands, ki_floor)
    print(
        f"{study.name} oracle: floor frac {oracle['frac_at_floor']:.3f} "
        f"feas {oracle['as_trained']['success_feasible']:.3f} -> "
        f"{oracle['ki_forced_floor']['success_feasible']:.3f}",
        flush=True,
    )

    summary = {
        "config": study.name,
        "ki_floor": ki_floor,
        "ki_floor_unit": "A/(rad·s)",
        "n_feasible": int(feasible.sum()),
        "oracle": oracle,
        "variants": {},
    }
    for variant, recs in by_var.items():
        summary["variants"][variant] = {
            "median_frac_at_floor": float(np.median([r["frac_at_floor"] for r in recs])),
            "median_ki_p50": float(np.median([r["ki_p50"] for r in recs])),
            "median_feas_as_trained": float(np.median([r["as_trained"]["success_feasible"] for r in recs])),
            "median_feas_ki_floor": float(np.median([r["ki_forced_floor"]["success_feasible"] for r in recs])),
            "median_frac_passes_kept": float(np.median([r["ki_forced_floor"]["frac_passes_kept"] for r in recs])),
            "seeds": recs,
        }
    study.out.mkdir(parents=True, exist_ok=True)
    dest = study.out / "ki_diagnostic.yaml"
    dest.write_text(yaml.safe_dump(summary, sort_keys=False))
    print(f"wrote {dest.relative_to(ROOT)}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=("current", "sumitomo", "both"), default="both")
    args = ap.parse_args()
    os.environ["NUMBA_NUM_THREADS"] = "1"
    mod = _audit()
    names = ("current", "sumitomo") if args.config == "both" else (args.config,)
    for name in names:
        study = mod.STUDIES[name]
        os.environ["GAINGEN_PLANT_CONFIG"] = str(study.plant)
        run_study(study)


if __name__ == "__main__":
    main()
