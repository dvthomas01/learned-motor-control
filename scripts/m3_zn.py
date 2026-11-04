"""M3 B1 Ziegler-Nichols: ultimate gain and period at the nominal load, two ways, and the ZN gains.

Frequency response (primary) and P-only simulation sweep (cross-check), both on the
linear plant (saturation and Coulomb friction off). Then checks the ZN gains against
the policy's gain ranges and runs them on the full nonlinear plant at the min,
nominal, and max training loads (sanity only; B1 is scored in M6).
Writes experiments/results/m3_zn.yaml.

    python scripts/m3_zn.py
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import yaml

from gaingen.baselines.zn import linear_zn_config, load_zn_config, sweep_ultimate, ultimate_from_frequency, zn_gains
from gaingen.config import load_config
from gaingen.metrics import metrics_from_response
from gaingen.sim import simulate_step

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "results" / "m3_zn.yaml")
    args = ap.parse_args()
    cfg = load_config()
    zcfg = load_zn_config()
    lin = linear_zn_config(cfg)
    J = cfg.load.J_L_nominal
    K_f, T_f, crossings = ultimate_from_frequency(lin, J, zcfg.frequency_points)
    K_s, T_s = sweep_ultimate(lin, J, K_f, zcfg)
    gains = zn_gains(K_f, T_f, zcfg)
    lo, hi = cfg.gain_ranges.low, cfg.gain_ranges.high
    inside = (gains >= lo) & (gains <= hi)

    print(f"nominal J_L {J} kg·m², linear plant (saturation and Coulomb friction off)")
    print(f"phase crossovers (omega rad/s, gain margin A/rad): {[(round(w, 2), round(k, 3)) for w, k in crossings]}")
    print(f"frequency response: K_u {K_f:.4f} A/rad, T_u {T_f:.4f} s")
    print(f"P-only sweep:       K_u {K_s:.4f} A/rad, T_u {T_s:.4f} s  "
          f"(diff {100 * (K_s / K_f - 1):+.2f}%, {100 * (T_s / T_f - 1):+.2f}%)")
    print(f"ZN gains (K_p, K_i, K_d): {gains}")
    print(f"ranges low {lo}, high {hi}; inside: {inside}")

    loads = np.array([cfg.load.J_L_train_min, J, cfg.load.J_L_train_max])
    sanity = {}
    for A in (0.2, 0.57, 1.6):
        r = simulate_step(np.tile(gains, (3, 1)), loads, A, cfg)
        m = metrics_from_response(r, A, cfg)
        for k, JL in enumerate(loads):
            sanity[f"J_L={JL:g}, A={A}"] = {
                "t_r": float(m.t_r[k]), "t_s": float(m.t_s[k]), "overshoot": float(m.overshoot[k]),
                "e_ss_over_A": float(m.e_ss[k] / A), "unsettled": bool(m.unsettled[k]),
                "diverged": bool(m.diverged[k]), "sat_frac": float(m.sat_frac[k]),
            }
    print("\nfull nonlinear plant with ZN gains:")
    print(f"{'case':>22} {'t_r':>6} {'t_s':>6} {'OS':>6} {'ess/A%':>7} {'unset':>6} {'div':>5} {'sat':>5}")
    for name, v in sanity.items():
        print(f"{name:>22} {v['t_r']:6.3f} {v['t_s']:6.3f} {v['overshoot']:6.3f} {100 * v['e_ss_over_A']:7.3f} "
              f"{str(v['unsettled']):>6} {str(v['diverged']):>5} {v['sat_frac']:5.2f}")

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump({
        "commit": commit, "J_L_nominal": float(J),
        "frequency_response": {"K_u": K_f, "T_u": T_f, "crossings": [list(c) for c in crossings]},
        "sweep": {"K_u": K_s, "T_u": T_s},
        "gains": {"K_p": float(gains[0]), "K_i": float(gains[1]), "K_d": float(gains[2])},
        "inside_ranges": [bool(x) for x in inside],
        "sanity": sanity,
    }, sort_keys=False))
    print(f"\n-> {out.resolve().relative_to(ROOT)}")


if __name__ == "__main__":
    main()
