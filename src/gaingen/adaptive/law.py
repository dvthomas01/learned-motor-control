"""Error-dependent gain law used by the feasibility pilot.

At each decision the gains are

    K_p = K_p0 * exp(alpha * clip(|e| / |A|, 0, 1))
    K_d = K_d0 * exp(beta * clip(|e_dot| * T_r_max / |A|, 0, 1))
    K_i = K_i0

K_p0, K_i0, K_d0 come from the normalized action box. alpha and beta are the
two extra parameters, each mapped from [-1, 1] onto [-slope_limit, slope_limit].
The slope limit is declared in the pilot config before any run.
"""

from __future__ import annotations

import math

import numpy as np

from gaingen.config import Config
from gaingen.controller import gains_from_normalized


def law_gains(
    action: np.ndarray,
    error: float,
    error_rate: float,
    amplitude: float,
    t_r_max: float,
    cfg: Config,
    slope_limit: float,
) -> np.ndarray:
    """Physical gains (3,) from a 5-vector in [-1, 1] and the current error."""
    base = gains_from_normalized(np.asarray(action[:3], dtype=float).reshape(1, 3), cfg.gain_ranges)[0]
    alpha = float(np.clip(action[3], -1.0, 1.0)) * slope_limit
    beta = float(np.clip(action[4], -1.0, 1.0)) * slope_limit
    en = min(abs(error) / max(abs(amplitude), 1e-9), 1.0)
    vn = min(abs(error_rate) * t_r_max / max(abs(amplitude), 1e-9), 1.0)
    kp = float(np.clip(base[0] * math.exp(alpha * en), cfg.gain_ranges.low[0], cfg.gain_ranges.high[0]))
    kd = float(np.clip(base[2] * math.exp(beta * vn), cfg.gain_ranges.low[2], cfg.gain_ranges.high[2]))
    return np.array([kp, base[1], kd], dtype=float)
