"""Legacy rate-bound rule from the 2026-11-06 pilot (earlier draft brief). Not the Part B certificate.

Kept so the pilot record reruns. The certificate is gaingen.adaptive.certificate; see docs/part_b_certificate.md.
K_i is held at the value already in use. K_p and K_d may move only as far,
in log gain, as the frozen-loop decay margin allows, and the destination
must itself pass Part A's spectral-radius check.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from gaingen.config import Config
from gaingen.controller import validate_gains
from gaingen.plant import energy
from gaingen.stability import closed_loop_radii, is_stable


@dataclass(frozen=True)
class CertificateConfig:
    log_rate_per_neper: float
    energy_tolerance: float


def load_certificate_config(path: str | Path) -> CertificateConfig:
    raw = yaml.safe_load(Path(path).read_text())
    block = raw["rate_bound"]
    return CertificateConfig(
        log_rate_per_neper=float(block["log_rate_per_neper"]),
        energy_tolerance=float(block["energy_tolerance"]),
    )


def storage_energy(
    x: np.ndarray,
    J_L: np.ndarray,
    cfg: Config,
    kp: np.ndarray,
    amplitude: np.ndarray,
) -> np.ndarray:
    """Joules: plant energy plus the controller spring ½ (K_p k_T) e².

    x is (batch, 4): motor angle, motor rate, load angle, load rate.
    K_p is A/rad. k_T = K_t N eta is N·m/A, so K_p k_T is N·m/rad at the output.
    e is the output position error, rad.
    """
    plant = cfg.plant
    mechanical = energy(x, J_L, plant)
    theta_L = np.asarray(x, dtype=float)[:, 2]
    amp = np.asarray(amplitude, dtype=float).reshape(-1)
    error = amp - theta_L
    k_t = plant.K_t * plant.N * plant.eta
    spring = 0.5 * (np.asarray(kp, dtype=float).reshape(-1) * k_t) * error**2
    return mechanical + spring


def project_gains(
    current: np.ndarray,
    proposed: np.ndarray,
    J_L: np.ndarray,
    cfg: Config,
    cert: CertificateConfig,
) -> np.ndarray:
    """Closest gains in log space that satisfy the certificate.

    current and proposed are (3,) or (batch, 3). K_i is left at ``current``.
    A proposal that already satisfies the condition is returned unchanged.
    """
    current = validate_gains(np.asarray(current, dtype=float).reshape(-1, 3))
    proposed = validate_gains(np.asarray(proposed, dtype=float).reshape(-1, 3))
    if len(current) != len(proposed):
        raise ValueError("current and proposed batches differ")
    J_L = np.asarray(J_L, dtype=float).reshape(-1)
    if len(J_L) != len(current):
        raise ValueError("J_L does not align with the gains")
    out = np.empty_like(current)
    radii = closed_loop_radii(cfg, J_L, current)
    stable_now = is_stable(radii, cfg)
    for i in range(len(current)):
        out[i] = _project_one(
            current[i], proposed[i], float(J_L[i]), cfg, cert,
            float(radii.pd[i]), float(radii.full[i]), bool(stable_now[i]),
        )
    return out


def violation_count(gains: np.ndarray, J_L: float, cfg: Config, cert: CertificateConfig) -> int:
    """How many decisions in ``gains`` (n_decisions, 3) leave the certified set.

    The first decision is a violation when it fails the frozen-time check.
    Each later decision is a violation when it is not the projection of the
    previous one.
    """
    rows = np.asarray(gains, dtype=float).reshape(-1, 3)
    J = np.array([J_L])
    count = 0
    radii = closed_loop_radii(cfg, J, rows[0].reshape(1, 3))
    if not bool(is_stable(radii, cfg)[0]):
        count += 1
    for i in range(1, len(rows)):
        if not bool(satisfies(rows[i - 1], rows[i], J, cfg, cert)[0]):
            count += 1
    return count


def satisfies(current: np.ndarray, proposed: np.ndarray, J_L: np.ndarray, cfg: Config, cert: CertificateConfig) -> np.ndarray:
    """True where ``proposed`` already meets the condition relative to ``current``."""
    projected = project_gains(current, proposed, J_L, cfg, cert)
    return np.all(np.isclose(projected, proposed, rtol=0.0, atol=0.0), axis=1)


def _project_one(current, proposed, J_L, cfg, cert, r_pd, r_full, stable_now) -> np.ndarray:
    if not stable_now:
        return current.copy()
    limit = _log_limit(r_pd, r_full, cert.log_rate_per_neper)
    dest = proposed.copy()
    dest[1] = current[1]
    if _inside(current, dest, limit) and _frozen_stable(dest, J_L, cfg):
        # Keep the caller's K_i when it already matched. Otherwise K_i was reset.
        if proposed[1] == current[1]:
            return proposed.copy()
        return dest
    dest[0] = _clip_log(current[0], proposed[0], limit)
    dest[2] = _clip_log(current[2], proposed[2], limit)
    dest = _clip_ranges(dest, cfg)
    if _frozen_stable(dest, J_L, cfg):
        return dest
    lo, hi = 0.0, 1.0
    best = current.copy()
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        trial = _blend_log(current, dest, mid)
        trial = _clip_ranges(trial, cfg)
        trial[1] = current[1]
        if _frozen_stable(trial, J_L, cfg):
            best = trial
            lo = mid
        else:
            hi = mid
    return best


def _log_limit(r_pd: float, r_full: float, per_neper: float) -> float:
    radius = min(1.0, max(r_pd, r_full, 0.0))
    if radius <= 0.0:
        return math.inf
    return per_neper * (-math.log(radius))


def _inside(current: np.ndarray, proposed: np.ndarray, limit: float) -> bool:
    if proposed[1] != current[1]:
        return False
    for index in (0, 2):
        if abs(math.log(proposed[index]) - math.log(current[index])) > limit:
            return False
    return True


def _clip_log(current: float, proposed: float, limit: float) -> float:
    if math.isinf(limit):
        return proposed
    low = math.log(current) - limit
    high = math.log(current) + limit
    return math.exp(min(max(math.log(proposed), low), high))


def _blend_log(current: np.ndarray, dest: np.ndarray, alpha: float) -> np.ndarray:
    out = current.copy()
    for index in (0, 2):
        out[index] = math.exp((1.0 - alpha) * math.log(current[index]) + alpha * math.log(dest[index]))
    return out


def _clip_ranges(gains: np.ndarray, cfg: Config) -> np.ndarray:
    out = gains.copy()
    out[:] = np.minimum(np.maximum(out, cfg.gain_ranges.low), cfg.gain_ranges.high)
    return out


def _frozen_stable(gains: np.ndarray, J_L: float, cfg: Config) -> bool:
    radii = closed_loop_radii(cfg, np.array([J_L]), gains.reshape(1, 3))
    return bool(is_stable(radii, cfg)[0])
