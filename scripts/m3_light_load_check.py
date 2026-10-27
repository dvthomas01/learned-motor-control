"""M3 light-load check: can the oracle meet e_ss <= 1% (and the rest of the spec) at the
lightest, nominal, and heaviest training loads across the amplitude range?

Two specs: "loose" (the loosest corner of the spec ranges, so e_ss is the binding
requirement) and "reference" (the B2 reference spec from configs/baselines.yaml). Writes
experiments/results/m3_light_load.csv and prints a summary.

    python scripts/m3_light_load_check.py [--seed 0]
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

from gaingen.baselines.oracle import load_oracle_config, tune
from gaingen.config import load_config
from gaingen.metrics import metrics_from_response
from gaingen.rewards import load_reward_config, passes
from gaingen.sim import simulate_step
from gaingen.specs import Specs, friction_deadband, load_spec_config
from gaingen.stability import closed_loop_radii, is_stable

ROOT = Path(__file__).resolve().parents[1]
AMPLITUDES = (0.2, 0.4, 0.57, 0.8, 1.6)  # rad, spans the A range and includes the reference A
BOUND_HIT = 0.99                   # |action| above this counts as at a gain bound


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "results" / "m3_light_load.csv")
    args = ap.parse_args()

    cfg = load_config()
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    ocfg = load_oracle_config()
    R = spec_cfg.ranges
    ref = yaml.safe_load((ROOT / "configs" / "baselines.yaml").read_text())["gain_table"]["reference_spec"]
    spec_sets = {
        "loose": (R.T_r_max_hi, R.T_s_max_hi, R.OS_max_hi),
        "reference": (ref["T_r_max"], ref["T_s_max"], ref["OS_max"]),
    }
    loads = {"min": cfg.load.J_L_train_min, "nominal": cfg.load.J_L_nominal, "max": cfg.load.J_L_train_max}
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()

    rng = np.random.default_rng(args.seed)
    rows = []
    t0 = time.perf_counter()
    for spec_name, (T_r, T_s, OS) in spec_sets.items():
        for load_name, J_L in loads.items():
            for A in AMPLITUDES:
                s = Specs(T_r_max=np.array([T_r]), T_s_max=np.array([T_s]), OS_max=np.array([OS]),
                          A=np.array([A]), e_ss_max=np.array([spec_cfg.e_ss_fraction * A]))
                res = tune(s, np.array([J_L]), cfg, spec_cfg, rcfg, ocfg.m_cap, ocfg.budget, rng)
                m = res.metrics
                K_p, K_i, K_d = res.gains
                db = friction_deadband(cfg, K_p)
                J = np.array([J_L])
                radius = float(closed_loop_radii(cfg, J, res.gains[None])[0])
                g0 = np.array([[K_p, 0.0, K_d]])
                m0 = metrics_from_response(simulate_step(g0, J, np.array([A]), cfg), np.array([A]), cfg)
                rad0 = float(closed_loop_radii(cfg, J, g0)[0])
                rows.append({
                    "spec": spec_name, "T_r_max": T_r, "T_s_max": T_s, "OS_max": OS,
                    "load": load_name, "J_L": J_L, "A": A,
                    "passed": res.passed, "objective": res.objective,
                    "t_r": m.t_r[0], "t_s": m.t_s[0], "overshoot": m.overshoot[0],
                    "e_ss_over_A": m.e_ss[0] / A, "unsettled": bool(m.unsettled[0]), "diverged": bool(m.diverged[0]),
                    "sat_frac": m.sat_frac[0],
                    "K_p": K_p, "K_i": K_i, "K_d": K_d,
                    "a_Kp": res.action[0], "a_Ki": res.action[1], "a_Kd": res.action[2],
                    "bound_hit": "".join(n for n, a in zip("PID", res.action) if abs(a) > BOUND_HIT),
                    "deadband_rad": db, "deadband_over_e_ss_max": db / (spec_cfg.e_ss_fraction * A),
                    "restart_objectives": ";".join(f"{o:.3f}" for o in res.restart_objectives),
                    "n_evals": res.n_evals,
                    "radius": radius, "stable": bool(is_stable(np.array([radius]), cfg)[0]),
                    "Ki0_e_ss_over_A": float(m0.e_ss[0] / A),
                    "Ki0_e_ss_ok": bool(m0.e_ss[0] <= spec_cfg.e_ss_fraction * A),
                    "Ki0_spec_pass": bool(passes(m0, s, rcfg)[0]),
                    "Ki0_radius": rad0, "Ki0_stable": bool(is_stable(np.array([rad0]), cfg)[0]),
                    "Ki0_passed": bool(passes(m0, s, rcfg, stable=is_stable(np.array([rad0]), cfg))[0]),
                })
    elapsed = time.perf_counter() - t0

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        f.write(f"# commit {commit}, seed {args.seed}, budget {ocfg.budget}\n")
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{len(rows)} cases in {elapsed:.1f} s -> {out.resolve().relative_to(ROOT)}")
    for name, spec in spec_sets.items():
        print(f"\n{name} spec (T_r, T_s, OS) = {spec}")
        print(f"{'load':>8} {'A':>5} {'pass':>5} {'obj':>6} {'t_r':>6} {'t_s':>6} {'OS':>6} {'ess/A%':>7} "
              f"{'K_p':>9} {'K_i':>9} {'K_d':>9} {'bound':>5} {'db/ess':>7}")
        for r in rows:
            if r["spec"] != name:
                continue
            print(f"{r['load']:>8} {r['A']:>5} {str(r['passed']):>5} {r['objective']:6.3f} {r['t_r']:6.3f} "
                  f"{r['t_s']:6.3f} {r['overshoot']:6.3f} {100 * r['e_ss_over_A']:7.3f} {r['K_p']:9.3g} "
                  f"{r['K_i']:9.3g} {r['K_d']:9.3g} {r['bound_hit']:>5} {r['deadband_over_e_ss_max']:7.2f}")
    n_pass = sum(r["passed"] for r in rows)
    n_ess_ki0 = sum(r["Ki0_e_ss_ok"] for r in rows)
    n_spec_ki0 = sum(r["Ki0_spec_pass"] for r in rows)
    n_pass_ki0 = sum(r["Ki0_passed"] for r in rows)
    print(f"\npassed {n_pass}/{len(rows)}; K_i=0: e_ss<=1% {n_ess_ki0}/{len(rows)}, "
          f"spec-only pass {n_spec_ki0}/{len(rows)}, official pass {n_pass_ki0}/{len(rows)}")


if __name__ == "__main__":
    main()
