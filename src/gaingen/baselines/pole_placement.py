"""B6: spec-aware pole placement on a rigid-body model. No training.

J_tot = J_L_hat + J_m N^2 (kg·m², output side). Output torque per amp is
kT = K_t N eta (N·m/A). Viscous friction is not used. A constant load torque
does not move these poles, so tau_ext is not an input.

zeta comes from c * OS_max, with c = 1 on the first grid. omega is margin times the larger of the rise-time and
settling-time demands. The closed loop is (s^2 + 2 zeta omega s + omega^2)(s + alpha omega).
Gains are clipped to the configured ranges.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from gaingen.config import Config

DEFAULT_BASELINES_PATH = Path(__file__).resolve().parents[3] / "configs" / "baselines.yaml"


@dataclass(frozen=True)
class PolePlacementConfig:
    """Formula constants and the declared tuning grid."""

    rise_coeff: float       # dimensionless with omega in rad/s and T_r in s: t_r ≈ rise_coeff / omega
    settle_nepers: float    # zeta * omega * T_s for the 2% band
    alphas: tuple[float, ...]
    margins: tuple[float, ...]


def load_pole_placement_config(path: str | Path = DEFAULT_BASELINES_PATH) -> PolePlacementConfig:
    raw = yaml.safe_load(Path(path).read_text())["pole_placement"]
    alphas = tuple(float(a) for a in raw["alphas"])
    margins = tuple(float(m) for m in raw["margins"])
    rise = float(raw["rise_coeff"])
    settle = float(raw["settle_nepers"])
    if rise <= 0 or settle <= 0:
        raise ValueError("rise_coeff and settle_nepers must be positive")
    if not alphas or not margins or any(a <= 0 for a in alphas) or any(m <= 0 for m in margins):
        raise ValueError("alphas and margins must be non-empty and positive")
    return PolePlacementConfig(rise_coeff=rise, settle_nepers=settle, alphas=alphas, margins=margins)


@dataclass(frozen=True)
class PolePlacementExtension:
    """Second grid: alpha fixed, margin × overshoot-target factor c."""

    alpha: float
    margins: tuple[float, ...]
    os_factors: tuple[float, ...]


def load_pole_placement_extension(path: str | Path = DEFAULT_BASELINES_PATH) -> PolePlacementExtension:
    raw = yaml.safe_load(Path(path).read_text())["pole_placement_extension"]
    margins = tuple(float(m) for m in raw["margins"])
    factors = tuple(float(c) for c in raw["os_factors"])
    alpha = float(raw["alpha"])
    if alpha <= 0 or not margins or not factors:
        raise ValueError("pole_placement_extension needs a positive alpha and both grids")
    if any(m <= 0 for m in margins) or any(c <= 0 for c in factors):
        raise ValueError("extension margins and os_factors must be positive")
    return PolePlacementExtension(alpha=alpha, margins=margins, os_factors=factors)


def pole_placement_gains(
    J_L_hat: np.ndarray,
    T_r_max: np.ndarray,
    T_s_max: np.ndarray,
    OS_max: np.ndarray,
    cfg: Config,
    alpha: float,
    margin: float,
    formula: PolePlacementConfig | None = None,
    os_factor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """PID gains (n, 3) in (K_p, K_i, K_d), and a bool mask (n, 3) of which gains were clipped.

    K_p is A/rad, K_i is A/(rad·s), K_d is A·s/rad. J_L_hat is kg·m².
    T_r_max and T_s_max are s. OS_max is a fraction of the step, in (0, 1).
    os_factor is the overshoot-target factor c: zeta is computed from c * OS_max
    so a value below 1 asks for more damping than the spec's overshoot alone.
    """
    if formula is None:
        formula = load_pole_placement_config()
    J = np.asarray(J_L_hat, dtype=float).reshape(-1)
    T_r = np.asarray(T_r_max, dtype=float).reshape(-1)
    T_s = np.asarray(T_s_max, dtype=float).reshape(-1)
    OS = np.asarray(OS_max, dtype=float).reshape(-1)
    if not (J.shape == T_r.shape == T_s.shape == OS.shape):
        raise ValueError("J_L_hat, T_r_max, T_s_max, and OS_max must have the same length")
    if np.any(J <= 0) or not np.all(np.isfinite(J)):
        raise ValueError("J_L_hat must be finite and positive")
    if np.any(T_r <= 0) or np.any(T_s <= 0) or not np.all(np.isfinite(T_r)) or not np.all(np.isfinite(T_s)):
        raise ValueError("T_r_max and T_s_max must be finite and positive")
    if np.any(OS <= 0) or np.any(OS >= 1):
        raise ValueError("OS_max must be in (0, 1)")
    alpha = float(alpha)
    margin = float(margin)
    os_factor = float(os_factor)
    if alpha <= 0 or margin <= 0 or os_factor <= 0:
        raise ValueError("alpha, margin, and os_factor must be positive")
    OS_zeta = os_factor * OS
    if np.any(OS_zeta <= 0) or np.any(OS_zeta >= 1):
        raise ValueError("os_factor * OS_max must be in (0, 1)")

    log_os = np.log(OS_zeta)
    zeta = -log_os / np.sqrt(np.pi**2 + log_os**2)
    omega = margin * np.maximum(formula.rise_coeff / T_r, formula.settle_nepers / (zeta * T_s))
    J_tot = J + cfg.plant.J_m * cfg.plant.N**2
    kT = cfg.plant.K_t * cfg.plant.N * cfg.plant.eta
    K_p = J_tot * (1.0 + 2.0 * zeta * alpha) * omega**2 / kT
    K_i = J_tot * alpha * omega**3 / kT
    K_d = J_tot * (2.0 * zeta + alpha) * omega / kT
    raw = np.column_stack([K_p, K_i, K_d])
    gains = np.clip(raw, cfg.gain_ranges.low, cfg.gain_ranges.high)
    clipped = gains != raw
    return gains, clipped
