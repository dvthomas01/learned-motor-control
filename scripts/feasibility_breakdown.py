"""Classify remaining oracle-infeasible validation cases and draw a load × T_r map.

Uses the tagged oracle gains (after the large-budget retag). Ablations flip
feature flags on a config copy only; plant.yaml / plant_sumitomo_ecy.yaml are
not written.

    python scripts/feasibility_breakdown.py
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from gaingen.config import load_config
from gaingen.env import DEFAULT_REWARDS_PATH, score_gains
from gaingen.rewards import load_reward_config, violations
from gaingen.specs import load_spec_config

ROOT = Path(__file__).resolve().parents[1]
REASONS = (
    "current_saturation",
    "voltage_limit",
    "backlash_or_ess",
    "linear_instability",
    "rise_settle_overshoot_unreachable",
)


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


def _primary(flags: dict) -> str:
    if flags["linear_instability"]:
        return "linear_instability"
    for key in REASONS:
        if key == "linear_instability":
            continue
        if flags[key]:
            return key
    return "unclassified"


def classify_study(study) -> dict:
    cfg = load_config(study.plant)
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(DEFAULT_REWARDS_PATH, spec_cfg)
    mod = _audit()
    specs, J_L, _, feasible, rows = mod._load_split(study, cfg, spec_cfg)
    gains = np.array([[float(r["K_p"]), float(r["K_i"]), float(r["K_d"])] for r in rows])
    inf = np.flatnonzero(~feasible)
    if len(inf) == 0:
        return {"config": study.name, "n_infeasible": 0, "counts": {k: 0 for k in REASONS}}

    g = gains[inf]
    s = type(specs)(**{k: getattr(specs, k)[inf] for k in vars(specs)})
    J = J_L[inf]
    m, rad, stable, _, _, passed, _ = score_gains(cfg, rcfg, s, J, g)
    passed = np.asarray(passed, dtype=bool)
    stable = np.asarray(stable, dtype=bool)

    cfg_sat = replace(cfg, plant=replace(cfg.plant, saturation=False, i_max=cfg.plant.i_max))
    _, _, _, _, _, pass_sat, _ = score_gains(cfg_sat, rcfg, s, J, g)
    pass_sat = np.asarray(pass_sat, dtype=bool)

    cfg_v = replace(cfg, plant=replace(cfg.plant, voltage_limit=False))
    _, _, _, _, _, pass_v, _ = score_gains(cfg_v, rcfg, s, J, g)
    pass_v = np.asarray(pass_v, dtype=bool)

    cfg_b = replace(cfg, plant=replace(cfg.plant, backlash=False))
    _, _, _, _, _, pass_b, _ = score_gains(cfg_b, rcfg, s, J, g)
    pass_b = np.asarray(pass_b, dtype=bool)

    v = np.full((len(inf), 4), np.nan)
    ok = ~(np.asarray(m.diverged) | np.asarray(m.unsettled))
    if np.any(ok):
        v[ok] = violations(
            type(m)(**{k: np.asarray(getattr(m, k))[ok] for k in vars(m)}),
            type(s)(**{k: getattr(s, k)[ok] for k in vars(s)}),
            rcfg,
        )
    fail_ess = ok & np.isfinite(v[:, 3]) & (v[:, 3] > 0)
    fail_rso = ok & np.isfinite(v[:, :3]).all(axis=1) & (v[:, :3] > 0).any(axis=1)

    records = []
    counts = {k: 0 for k in (*REASONS, "unclassified")}
    for i, case in enumerate(inf):
        flags = {
            "current_saturation": (not passed[i]) and bool(pass_sat[i]),
            "voltage_limit": bool(cfg.plant.voltage_limit) and (not passed[i]) and bool(pass_v[i]) and not bool(pass_sat[i]),
            "backlash_or_ess": (
                (bool(cfg.plant.backlash) and (not passed[i]) and bool(pass_b[i]) and not bool(pass_sat[i]) and not bool(pass_v[i]))
                or bool(fail_ess[i])
            ),
            "linear_instability": not bool(stable[i]),
            "rise_settle_overshoot_unreachable": bool(fail_rso[i]) or bool(m.unsettled[i]) or bool(m.never_rose[i]),
        }
        # User order for the label; instability still recorded in flags.
        primary = _primary(flags)
        if primary == "unclassified" and flags["linear_instability"]:
            primary = "linear_instability"
        counts[primary] = counts.get(primary, 0) + 1
        records.append({
            "case": int(case),
            "J_L": float(J[i]),
            "T_r_max": float(s.T_r_max[i]),
            "primary": primary,
            "stable": bool(stable[i]),
            "sat_frac": float(m.sat_frac[i]),
            "unsettled": bool(m.unsettled[i]),
            "never_rose": bool(m.never_rose[i]),
            "e_ss": float(m.e_ss[i]),
            "flags": flags,
        })

    study.out.mkdir(parents=True, exist_ok=True)
    import csv
    with (study.out / "infeasible_reasons.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["case", "J_L", "T_r_max", "primary", "stable", "sat_frac", "unsettled", "never_rose", "e_ss"])
        w.writeheader()
        for r in records:
            w.writerow({k: r[k] for k in w.fieldnames})

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.scatter(J_L[feasible], specs.T_r_max[feasible], s=10, c="C0", alpha=0.65, label=f"feasible ({int(feasible.sum())})")
    colors = {
        "current_saturation": "C3",
        "voltage_limit": "C1",
        "backlash_or_ess": "C4",
        "linear_instability": "C2",
        "rise_settle_overshoot_unreachable": "0.35",
        "unclassified": "k",
    }
    for reason in (*REASONS, "unclassified"):
        idx = [r["case"] for r in records if r["primary"] == reason]
        if not idx:
            continue
        ax.scatter(
            J_L[idx], specs.T_r_max[idx], s=14, c=colors[reason], alpha=0.85,
            label=f"{reason} ({len(idx)})",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("J_L (kg·m²)")
    ax.set_ylabel("T_r_max (s)")
    ax.set_title(f"{study.name} validation: oracle_feasible")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig_path = ROOT / "figures" / f"oracle_feasible_val_{study.name}.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    n_inf = len(inf)
    summary = {
        "config": study.name,
        "n_infeasible": n_inf,
        "n_oracle_gains_now_pass": int(passed.sum()),
        "counts": counts,
        "fractions": {k: (counts[k] / n_inf if n_inf else 0.0) for k in counts},
        "map": str(fig_path.relative_to(ROOT)),
        "csv": str((study.out / "infeasible_reasons.csv").relative_to(ROOT)),
        "features": {
            "current_lag": bool(cfg.plant.current_lag),
            "voltage_limit": bool(cfg.plant.voltage_limit),
            "backlash": bool(cfg.plant.backlash),
        },
    }
    (study.out / "feasibility_breakdown.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    print(yaml.safe_dump(summary, sort_keys=False), flush=True)
    return summary


def spec_ranges_side_by_side() -> dict:
    raw = yaml.safe_load((ROOT / "experiments" / "results" / "sumitomo" / "derived_ranges.yaml").read_text())
    side = {
        "current": raw["current"]["spec_ranges"],
        "sumitomo": raw["sumitomo"]["spec_ranges"],
        "gain_ranges": {
            "current": raw["current"]["gain_ranges"],
            "sumitomo": raw["sumitomo"]["gain_ranges"],
        },
        "compliance_zeta_at_J_L_max": {
            "current": raw["current"]["compliance"]["max"]["zeta"],
            "sumitomo": raw["sumitomo"]["compliance"]["max"]["zeta"],
        },
        "lowest_resonance_rad_s": {
            "current": raw["current"]["lowest_resonance"],
            "sumitomo": raw["sumitomo"]["lowest_resonance"],
        },
    }
    dest = ROOT / "experiments" / "results" / "sumitomo" / "oracle_audit" / "spec_ranges_side_by_side.yaml"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(side, sort_keys=False))
    return side


def main() -> None:
    os.environ["NUMBA_NUM_THREADS"] = "1"
    os.environ["MPLCONFIGDIR"] = str(ROOT / ".mplconfig")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(exist_ok=True)
    mod = _audit()
    side = spec_ranges_side_by_side()
    print("spec ranges:\n" + yaml.safe_dump(side, sort_keys=False), flush=True)
    for name in ("current", "sumitomo"):
        study = mod.STUDIES[name]
        os.environ["GAINGEN_PLANT_CONFIG"] = str(study.plant)
        classify_study(study)


if __name__ == "__main__":
    main()
