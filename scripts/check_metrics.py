"""Sanity check: metrics on simulated step responses at min, nominal, and max load.

Gains come from the same rigid-body rule that sets the gain ranges (config.py),
at one bandwidth for all loads. Writes figures/m1_metrics_check.png.

    python scripts/check_metrics.py [bandwidth_rad_s]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gaingen.config import load_config
from gaingen.metrics import RISE_HIGH, RISE_LOW, SETTLING_BAND, STEADY_STATE_WINDOW, metrics_from_response
from gaingen.sim import simulate_step

AMPLITUDE = 0.5  # rad
OUT = Path(__file__).resolve().parents[1] / "figures" / "m1_metrics_check.png"


def rule_gains(J_L: np.ndarray, w: float, cfg) -> np.ndarray:
    """(K_p, K_i, K_d) from the rigid-body rule in config.derive_gain_ranges."""
    rule, p = cfg.gain_rule, cfg.plant
    J = J_L + p.J_m_reflected
    kp = J * w**2 / p.torque_per_amp
    kd = 2.0 * rule.damping_ratio * J * w / p.torque_per_amp
    ki = kp * w / rule.integral_ratio
    return np.column_stack([kp, ki, kd])


def main(w: float) -> None:
    cfg = load_config()
    labels = ("min", "nominal", "max")
    J_L = np.array([cfg.load.J_L_train_min, cfg.load.J_L_nominal, cfg.load.J_L_train_max])
    gains = rule_gains(J_L, w, cfg)
    resp = simulate_step(gains, J_L, AMPLITUDE, cfg)
    m = metrics_from_response(resp, AMPLITUDE, cfg)

    print(f"bandwidth {w} rad/s, A = {AMPLITUDE} rad")
    print(f"{'load':>8} {'J_L':>6} {'K_p':>8} {'K_i':>9} {'K_d':>7} {'t_r ms':>7} {'t_s ms':>7} "
          f"{'OS %':>6} {'e_ss %A':>8} {'flags':>14} {'sat %':>6} {'effort':>8} {'i_peak':>6}")
    for b, lab in enumerate(labels):
        flags = ",".join(f for f in ("diverged", "unsettled", "never_rose") if getattr(m, f)[b]) or "-"
        print(f"{lab:>8} {J_L[b]:6g} {gains[b, 0]:8.2f} {gains[b, 1]:9.2f} {gains[b, 2]:7.3f} "
              f"{1e3 * m.t_r[b]:7.1f} {1e3 * m.t_s[b]:7.1f} {100 * m.overshoot[b]:6.2f} "
              f"{100 * m.e_ss[b] / AMPLITUDE:8.3f} {flags:>14} {100 * m.sat_frac[b]:6.2f} "
              f"{m.effort[b]:8.3f} {m.i_peak[b]:6.2f}")

    fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    horizon = resp.t[-1]
    for b, lab in enumerate(labels):
        ax, ax_i = axes[0, b], axes[1, b]
        z = resp.y[b] / AMPLITUDE
        ax.plot(resp.t, z, lw=1.2)
        ax.axhspan(1 - SETTLING_BAND, 1 + SETTLING_BAND, color="g", alpha=0.15, label="±2% band")
        for lvl in (RISE_LOW, RISE_HIGH):
            ax.axhline(lvl, color="0.6", lw=0.8, ls=":")
        ax.axvline(m.t_s[b], color="r", lw=1, ls="--", label=f"t_s = {1e3 * m.t_s[b]:.0f} ms")
        ax.axvspan(horizon * (1 - STEADY_STATE_WINDOW), horizon, color="0.85", alpha=0.5, label="e_ss window")
        ax.set_title(f"J_L {lab} = {J_L[b]:g} kg·m²\n"
                     f"t_r {1e3 * m.t_r[b]:.1f} ms, OS {100 * m.overshoot[b]:.1f}%, e_ss {100 * m.e_ss[b] / AMPLITUDE:.2f}% A")
        ax.set_ylabel("y / A")
        ax.legend(fontsize=7, loc="lower right")
        ax_i.plot(resp.t, resp.i_applied[b], lw=1)
        ax_i.axhline(cfg.plant.i_max, color="k", lw=0.6, ls=":")
        ax_i.axhline(-cfg.plant.i_max, color="k", lw=0.6, ls=":")
        ax_i.set_xlabel("t (s)")
        ax_i.set_ylabel("i applied (A)")
    fig.suptitle(f"M1 metrics check: rigid-rule gains at {w} rad/s bandwidth, full nonlinear plant")
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=120)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 30.0)
