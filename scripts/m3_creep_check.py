"""M3 creep diagnostic: for every light-load-check case that passed, when does the
error enter and stay inside the e_ss band (e_ss_fraction of A)?

If most cases only get there late in the horizon, success depends on slow creep
through the tanh friction, which true stiction might not allow. Each case is also
rerun with K_i = 0 to separate integral action from friction creep.

Reads experiments/results/m3_light_load.csv (gains from the oracle), writes
experiments/results/m3_creep_check.csv.

    python scripts/m3_creep_check.py
"""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path

import numpy as np

from gaingen.config import load_config
from gaingen.sim import simulate_step
from gaingen.specs import load_spec_config

ROOT = Path(__file__).resolve().parents[1]
LATE_WINDOW = 0.3  # s before the horizon; entering the band later than this counts as "late"


def band_entry_time(t: np.ndarray, y: np.ndarray, A: float, frac: float) -> float:
    """Time (s) after which |y - A| <= frac * |A| for good; inf if outside at the end."""
    outside = np.abs(y - A) > frac * abs(A)
    if outside[-1]:
        return np.inf
    idx = np.flatnonzero(outside)
    return 0.0 if len(idx) == 0 else float(t[idx[-1] + 1])


def main() -> None:
    cfg = load_config()
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    src = ROOT / "experiments" / "results" / "m3_light_load.csv"
    with src.open() as f:
        rows = [r for r in csv.DictReader(line for line in f if not line.startswith("#")) if r["passed"] == "True"]

    gains = np.array([[float(r["K_p"]), float(r["K_i"]), float(r["K_d"])] for r in rows])
    J_L = np.array([float(r["J_L"]) for r in rows])
    A = np.array([float(r["A"]) for r in rows])
    no_i = gains.copy()
    no_i[:, 1] = 0.0
    resp = simulate_step(np.vstack([gains, no_i]), np.concatenate([J_L, J_L]), np.concatenate([A, A]), cfg)
    n = len(rows)
    frac = spec_cfg.e_ss_fraction
    horizon = cfg.sim.horizon_s

    out_rows = []
    for k, r in enumerate(rows):
        t_in = band_entry_time(resp.t, resp.y[k], A[k], frac)
        t_in0 = band_entry_time(resp.t, resp.y[n + k], A[k], frac)
        out_rows.append({
            "spec": r["spec"], "load": r["load"], "A": A[k], "K_i": gains[k, 1],
            "e_ss_over_A": float(r["e_ss_over_A"]), "deadband_over_e_ss_max": float(r["deadband_over_e_ss_max"]),
            "t_s": float(r["t_s"]), "t_in_band": t_in, "t_in_band_Ki0": t_in0,
            "late": t_in > horizon - LATE_WINDOW,
        })

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    out = ROOT / "experiments" / "results" / "m3_creep_check.csv"
    with out.open("w", newline="") as f:
        f.write(f"# commit {commit}, band {frac} of A, late = after {horizon - LATE_WINDOW} s\n")
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    print(f"{n} passing cases -> {out.relative_to(ROOT)}")
    print(f"{'spec':>9} {'load':>8} {'A':>5} {'K_i':>8} {'ess/A%':>7} {'db/ess':>7} {'t_s':>6} {'t_1%':>6} {'t_1% Ki=0':>9}")
    for o in out_rows:
        print(f"{o['spec']:>9} {o['load']:>8} {o['A']:>5} {o['K_i']:8.3g} {100 * o['e_ss_over_A']:7.3f} "
              f"{o['deadband_over_e_ss_max']:7.2f} {o['t_s']:6.3f} {o['t_in_band']:6.3f} {o['t_in_band_Ki0']:9.3f}")
    late = sum(o["late"] for o in out_rows)
    print(f"late (enter 1% band after {horizon - LATE_WINDOW:.1f} s): {late}/{n}")


if __name__ == "__main__":
    main()
