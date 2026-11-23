"""Per-episode plant randomization for Part B (brief 4.3). The policy observes none of it.

Factors multiply the base config value. zeta_s is the compliance-mode damping
ratio at J_L nominal, and c_s is rebuilt from it with the drawn k_s.
Backlash is output-side lost motion in arcmin.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from gaingen.config import (
    ARCMIN_TO_RAD,
    FRICTION_STIFFNESS_LIMIT,
    Config,
    _c_s_from_zeta,
    friction_stiffness,
    substeps_for_stiffness,
)

FIELDS = ("tau_c_factor", "zeta_s", "k_s_factor", "backlash_arcmin", "current_bw_factor")
_LOG_UNIFORM = ("tau_c_factor", "current_bw_factor")


@dataclass(frozen=True)
class RandomizationConfig:
    enabled: bool
    tau_c_factor: tuple[float, float]
    zeta_s: tuple[float, float]
    k_s_factor: tuple[float, float]
    backlash_arcmin: tuple[float, float]
    current_bw_factor: tuple[float, float]


def load_randomization_config(path: str | Path, raw: dict | None = None) -> RandomizationConfig:
    import yaml
    data = raw if raw is not None else yaml.safe_load(Path(path).read_text())
    block = data["randomization"]
    bounds = {}
    for name in FIELDS:
        lo, hi = (float(v) for v in block[name])
        if not 0.0 <= lo <= hi:
            raise ValueError(f"randomization.{name}: need 0 <= low <= high, got {lo}, {hi}")
        if name in _LOG_UNIFORM and lo <= 0.0:
            raise ValueError(f"randomization.{name}: log-uniform bounds must be positive")
        bounds[name] = (lo, hi)
    return RandomizationConfig(enabled=bool(block["enabled"]), **bounds)


def sample_plant_draws(n: int, rcfg: RandomizationConfig, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """n draws per field, in FIELDS order so a seed gives the same draws every time."""
    out = {}
    for name in FIELDS:
        lo, hi = getattr(rcfg, name)
        if name in _LOG_UNIFORM:
            out[name] = np.exp(rng.uniform(np.log(lo), np.log(hi), size=n))
        else:
            out[name] = rng.uniform(lo, hi, size=n)
    return out


def randomized_config(cfg: Config, draw: dict[str, float]) -> Config:
    """Config for one draw. Gain ranges stay the base ranges; substeps rise if friction needs it."""
    p = cfg.plant
    k_s = p.k_s * float(draw["k_s_factor"])
    zeta = float(draw["zeta_s"])
    plant = replace(
        p,
        tau_c=p.tau_c * float(draw["tau_c_factor"]),
        k_s=k_s,
        c_s=_c_s_from_zeta(p.J_m, p.N, k_s, cfg.load.J_L_nominal, zeta),
        lost_motion=float(draw["backlash_arcmin"]) * ARCMIN_TO_RAD,
        current_bw=p.current_bw * float(draw["current_bw_factor"]),
    )
    sim = replace(cfg.sim, substeps=substeps_for_stiffness(plant, cfg.sim))
    if friction_stiffness(plant, sim) >= FRICTION_STIFFNESS_LIMIT:
        raise ValueError("randomized friction is too stiff for the integrator")
    return replace(cfg, plant=plant, sim=sim, zeta_s=zeta)
