"""Training diagnostics: action-bound hits, failure fractions, and early stopping."""

from __future__ import annotations

from math import erfc, sqrt

import numpy as np

from gaingen.metrics import StepMetrics
from gaingen.specs import Specs

GAIN_NAMES = ("Kp", "Ki", "Kd")
FAIL_KEYS = (
    "unstable",
    "diverged",
    "unsettled",
    "fail_rise",
    "fail_settle",
    "fail_overshoot",
    "fail_ess",
)


def action_bound_fractions(actions: np.ndarray, bound: float = 1.0, atol: float = 1e-6) -> tuple[np.ndarray, float]:
    """Fraction of rows at ±bound, per action dim, and the fraction of rows with any dim at a bound.

    actions: (n, 3) normalized actions. bound is the Box half-width (1).
    """
    a = np.asarray(actions, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f"actions must have shape (n, 3), got {a.shape}")
    hit = (a <= -bound + atol) | (a >= bound - atol)
    return hit.mean(axis=0), float(hit.any(axis=1).mean())


def gaussian_bound_clip_prob(std: float, bound: float = 1.0) -> float:
    """P(|N(0, std)| >= bound) for one dimension. std is the Gaussian scale."""
    s = float(std)
    if s <= 0.0:
        return 0.0
    return float(erfc(bound / (s * sqrt(2.0))))


def failure_fractions(m: StepMetrics, specs: Specs, stable: np.ndarray) -> dict[str, float]:
    """Fraction of episodes in each failure bin. Spec misses treat inf as a miss."""
    st = np.asarray(stable, dtype=bool)
    return {
        "unstable": float((~st).mean()),
        "diverged": float(np.asarray(m.diverged).mean()),
        "unsettled": float(np.asarray(m.unsettled).mean()),
        "fail_rise": float(np.asarray(m.t_r > specs.T_r_max).mean()),
        "fail_settle": float(np.asarray(m.t_s > specs.T_s_max).mean()),
        "fail_overshoot": float(np.asarray(m.overshoot > specs.OS_max).mean()),
        "fail_ess": float(np.asarray(m.e_ss > specs.e_ss_max).mean()),
    }


def load_band(J_L: np.ndarray, j_min: float, j_max: float) -> np.ndarray:
    """Assign light / medium / heavy by log-thirds of [j_min, j_max] (kg·m²)."""
    x = np.asarray(J_L, dtype=float)
    t = (np.log(x) - np.log(j_min)) / (np.log(j_max) - np.log(j_min))
    out = np.empty(x.shape, dtype=object)
    out[t < 1.0 / 3.0] = "light"
    out[(t >= 1.0 / 3.0) & (t < 2.0 / 3.0)] = "medium"
    out[t >= 2.0 / 3.0] = "heavy"
    return out


def should_stop_seed(t: int, last_high_t: int, min_t: int, patience: int) -> bool:
    """True when t has reached min_t and there has been no new high for patience steps."""
    if t < min_t:
        return False
    return (t - last_high_t) >= patience
