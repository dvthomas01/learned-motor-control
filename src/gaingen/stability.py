"""Frictionless linear closed-loop spectral radius (the project notes section 5).

The plant is linearized with tanh friction, saturation, and backlash off;
compliance, viscous damping, and eta stay. Combined with the discrete PID
(derivative filter and integrator) at the control rate, using exact ZOH.
When K_i is exactly 0 the integrator state is dropped (a disconnected pole
at 1 is not a failure). Stable means R <= 1 - radius_margin (numerical only).
One function, used by rewards, the env, the oracle, and every baseline.
"""

from __future__ import annotations

import numpy as np

from gaingen.baselines.zn import linear_zn_config, pid_closed_loop_radius
from gaingen.config import Config


def closed_loop_radii(cfg: Config, J_L: np.ndarray, gains: np.ndarray) -> np.ndarray:
    """Spectral radius R of the discrete PID loop, shape (batch,).

    J_L: (batch,) kg·m². gains: (batch, 3) physical (K_p, K_i, K_d).
    K_i == 0 drops the integrator; otherwise it is kept.
    """
    J_L = np.asarray(J_L, dtype=float)
    gains = np.asarray(gains, dtype=float)
    if gains.ndim != 2 or gains.shape != (len(J_L), 3):
        raise ValueError(f"gains must have shape ({len(J_L)}, 3), got {gains.shape}")
    lin = linear_zn_config(cfg)
    return np.array([pid_closed_loop_radius(lin, float(J), g) for J, g in zip(J_L, gains)])


def is_stable(radii: np.ndarray, cfg: Config) -> np.ndarray:
    """True where R <= 1 - radius_margin."""
    return np.asarray(radii, dtype=float) <= 1.0 - cfg.stability.radius_margin
