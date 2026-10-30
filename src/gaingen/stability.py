"""Frictionless linear closed-loop spectral radius (the project notes section 5).

The plant is linearized with tanh friction, saturation, and backlash off;
compliance, viscous damping, and eta stay. Combined with the discrete PID
(derivative filter and integrator) at the control rate, using exact ZOH.

Stable means both:
  (a) the PD loop (integrator state removed) has R_PD <= 1 - radius_margin
  (b) the full loop (integrator included) has R_full < 1, with full_radius_tol
      only for eigensolver noise (R_full < 1 + full_radius_tol)

A disconnected integrator pole at 1 when K_i = 0 is not a failure of (b).
One check, used by rewards, the env, the oracle, and every baseline.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from gaingen.baselines.zn import linear_zn_config, pid_closed_loop
from gaingen.config import Config


class ClosedLoopRadii(NamedTuple):
    """Spectral radii of the PD loop and the full PID loop, each shape (batch,)."""

    pd: np.ndarray
    full: np.ndarray


def closed_loop_radii(cfg: Config, J_L: np.ndarray, gains: np.ndarray) -> ClosedLoopRadii:
    """R_PD and R_full of the discrete PID loop.

    J_L: (batch,) kg·m². gains: (batch, 3) physical (K_p, K_i, K_d).
    The PD loop always drops the integrator state. The full loop always keeps it.
    """
    J_L = np.asarray(J_L, dtype=float)
    gains = np.asarray(gains, dtype=float)
    if gains.ndim != 2 or gains.shape != (len(J_L), 3):
        raise ValueError(f"gains must have shape ({len(J_L)}, 3), got {gains.shape}")
    lin = linear_zn_config(cfg)
    pd, full = [], []
    for J, g in zip(J_L, gains):
        M = pid_closed_loop(lin, float(J), g)[0]
        full.append(float(np.max(np.abs(np.linalg.eigvals(M)))))
        n = M.shape[0] - 3
        M_pd = np.delete(np.delete(M, n, axis=0), n, axis=1)
        pd.append(float(np.max(np.abs(np.linalg.eigvals(M_pd)))))
    return ClosedLoopRadii(np.asarray(pd), np.asarray(full))


def is_stable(radii: ClosedLoopRadii, cfg: Config) -> np.ndarray:
    """True where the PD loop meets radius_margin and the full loop is strictly inside the unit circle."""
    pd_ok = np.asarray(radii.pd, dtype=float) <= 1.0 - cfg.stability.radius_margin
    full_ok = np.asarray(radii.full, dtype=float) < 1.0 + cfg.stability.full_radius_tol
    return pd_ok & full_ok
