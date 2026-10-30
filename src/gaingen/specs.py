"""Step-response specs: ranges derived from the plant, feasibility, and seeded sampling.

A spec is (T_r_max [s], T_s_max [s], OS_max [fraction of A], A [rad]) plus
e_ss_max = e_ss_fraction * A [rad]. Feasibility uses the spec alone and never
looks at the load; whether a spec is reachable at a given load is answered by
the oracle (M3).

Run ``python -m gaingen.specs`` for the derived ranges and the relations behind them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from gaingen.config import Config, _positive, load_config

DEFAULT_SPECS_PATH = Path(__file__).resolve().parents[2] / "configs" / "specs.yaml"


@dataclass(frozen=True)
class SpecRanges:
    T_r_max_lo: float  # s
    T_r_max_hi: float  # s
    T_s_max_lo: float  # s
    T_s_max_hi: float  # s
    OS_max_lo: float   # fraction of A
    OS_max_hi: float
    A_lo: float        # rad
    A_hi: float        # rad


@dataclass(frozen=True)
class SpecConfig:
    ranges: SpecRanges
    e_ss_fraction: float
    settle_to_rise_ratio: float
    rise_coeff: float  # rad, rise time ~ rise_coeff / bandwidth
    A_task_cap: float | None = None  # rad; None leaves A_hi at the derived ceiling


@dataclass(frozen=True)
class Specs:
    """A batch of specs, each field shape (batch,)."""

    T_r_max: np.ndarray   # s
    T_s_max: np.ndarray   # s
    OS_max: np.ndarray    # fraction of A
    A: np.ndarray         # rad
    e_ss_max: np.ndarray  # rad


def round_up_1sf(x: float) -> float:
    """Round a positive number up to one significant figure (0.012 -> 0.02, 0.36 -> 0.4)."""
    scale = 10.0 ** math.floor(math.log10(x))
    return math.ceil(x / scale - 1e-9) * scale


def round_down_2sf(x: float) -> float:
    """Round a positive number down to two significant figures (1.619 -> 1.6, 0.8095 -> 0.80)."""
    scale = 10.0 ** (math.floor(math.log10(x)) - 1)
    return math.floor(x / scale + 1e-9) * scale


def friction_deadband(cfg: Config, K_p: float) -> float:
    """Output error (rad) below which proportional action alone cannot overcome Coulomb friction."""
    return cfg.plant.tau_c / (cfg.plant.K_t * K_p)


def rule_K_p(cfg: Config, J_L: float, bandwidth: float) -> float:
    """K_p (A/rad) from the rigid-body gain rule used for the gain ranges."""
    return (J_L + cfg.plant.J_m_reflected) * bandwidth**2 / cfg.plant.torque_per_amp


def max_acceleration(cfg: Config, J_L: float) -> float:
    """Output acceleration (rad/s²) at full current, rigid body, no friction."""
    return cfg.plant.torque_per_amp * cfg.plant.i_max / (J_L + cfg.plant.J_m_reflected)


def bang_bang_time(cfg: Config, J_L: float, A: float) -> float:
    """Minimum time (s) to move A rad at full current with J_L, rigid body, no friction."""
    return 2.0 * math.sqrt(A / max_acceleration(cfg, J_L))


def _task_cap(raw: dict) -> float | None:
    """amplitude.task_cap in rad. None when the key is absent or null."""
    block = raw.get("amplitude")
    if not isinstance(block, dict) or "task_cap" not in block:
        return None
    value = block["task_cap"]
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"amplitude.task_cap must be a positive number or null, got {value!r}")
    return float(value)


def load_spec_config(path: str | Path, cfg: Config) -> SpecConfig:
    """Read specs.yaml, derive ranges from the plant config, and check consistency.

    amplitude.task_cap (rad), when a positive number, sets
    A_hi = min(derived A_hi, task_cap). Absent or null leaves the derived ceiling.
    A_lo is unchanged. Raises ValueError naming the offending key.
    """
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping at top level")

    task_cap = _task_cap(raw)
    coeff = _positive(raw, "rise_time", "coeff")
    horizon_fraction = _positive(raw, "settling", "horizon_fraction")
    os_floor = _positive(raw, "overshoot", "floor")
    os_upper = _positive(raw, "overshoot", "upper")
    e_ss_fraction = _positive(raw, "steady_state", "e_ss_fraction")
    ratio = _positive(raw, "feasibility", "settle_to_rise_ratio")

    rule = cfg.gain_rule
    T_r_lo = round_up_1sf(coeff / rule.bandwidth_max)
    T_r_hi = round_up_1sf(coeff / rule.bandwidth_min)
    T_s_lo = ratio * T_r_lo
    T_s_hi = horizon_fraction * cfg.sim.horizon_s
    K_p_stiff = rule_K_p(cfg, cfg.load.J_L_nominal, rule.bandwidth_max)
    A_lo = round_up_1sf(friction_deadband(cfg, K_p_stiff) / e_ss_fraction)
    derived_A_hi = round_down_2sf(max_acceleration(cfg, cfg.load.J_L_train_max) * T_r_hi**2 / 4.0)
    A_hi = derived_A_hi if task_cap is None else min(derived_A_hi, task_cap)

    if not os_floor < os_upper < 1.0:
        raise ValueError(f"overshoot: need 0 < floor < upper < 1, got {os_floor}, {os_upper}")
    if ratio * T_r_hi > T_s_hi:
        raise ValueError(
            f"settling upper bound {T_s_hi:.3g} s (horizon_fraction * horizon) is below "
            f"settle_to_rise_ratio * T_r_max upper = {ratio * T_r_hi:.3g} s; lengthen the horizon "
            "or the slowest rise-time specs have no feasible T_s_max"
        )
    if not A_lo < A_hi:
        bound = "task cap" if task_cap is not None and A_hi == task_cap else "saturation-derived upper bound"
        raise ValueError(
            f"amplitude: friction-derived lower bound {A_lo:.3g} rad is not below the "
            f"{bound} {A_hi:.3g} rad"
        )

    ranges = SpecRanges(
        T_r_max_lo=T_r_lo, T_r_max_hi=T_r_hi,
        T_s_max_lo=T_s_lo, T_s_max_hi=T_s_hi,
        OS_max_lo=os_floor, OS_max_hi=os_upper,
        A_lo=A_lo, A_hi=A_hi,
    )
    return SpecConfig(
        ranges=ranges,
        e_ss_fraction=e_ss_fraction,
        settle_to_rise_ratio=ratio,
        rise_coeff=coeff,
        A_task_cap=task_cap,
    )


def is_feasible(specs: Specs, spec_cfg: SpecConfig) -> np.ndarray:
    """Spec-only check: T_s_max >= settle_to_rise_ratio * T_r_max. Never looks at the load."""
    return specs.T_s_max >= spec_cfg.settle_to_rise_ratio * specs.T_r_max


def sample_specs(n: int, spec_cfg: SpecConfig, rng: np.random.Generator) -> Specs:
    """Draw n feasible specs.

    T_r_max log-uniform over its range; T_s_max log-uniform on
    [max(T_s_max lower, ratio * T_r_max), T_s_max upper]; OS_max uniform and A
    log-uniform, independently. Every draw is feasible, so nothing is rejected and
    T_r_max keeps its full log-uniform marginal.
    """
    r = spec_cfg.ranges
    T_r = _log_uniform(rng, r.T_r_max_lo, r.T_r_max_hi, n)
    T_s_lo = np.maximum(r.T_s_max_lo, spec_cfg.settle_to_rise_ratio * T_r)
    T_s = _log_uniform(rng, T_s_lo, r.T_s_max_hi, n)
    OS = rng.uniform(r.OS_max_lo, r.OS_max_hi, n)
    A = _log_uniform(rng, r.A_lo, r.A_hi, n)
    return Specs(T_r_max=T_r, T_s_max=T_s, OS_max=OS, A=A, e_ss_max=spec_cfg.e_ss_fraction * A)


def _log_uniform(rng: np.random.Generator, lo, hi, n: int) -> np.ndarray:
    return np.exp(rng.uniform(np.log(lo), np.log(hi), n))


def summarize(spec_cfg: SpecConfig, cfg: Config) -> str:
    """Human-readable printout of the derived ranges and the relations behind them."""
    r, rule = spec_cfg.ranges, cfg.gain_rule
    K_p = rule_K_p(cfg, cfg.load.J_L_nominal, rule.bandwidth_max)
    t_move = bang_bang_time(cfg, cfg.load.J_L_train_max, r.A_hi)
    return "\n".join([
        "Spec ranges:",
        f"  T_r_max in [{r.T_r_max_lo:g}, {r.T_r_max_hi:g}] s   (derived from bandwidth {rule.bandwidth_min:g} to {rule.bandwidth_max:g} rad/s)",
        f"  T_s_max in [{r.T_s_max_lo:g}, {r.T_s_max_hi:g}] s   (lower = ratio * T_r_max lower; upper from horizon {cfg.sim.horizon_s:g} s)",
        f"  OS_max  in [{r.OS_max_lo:g}, {r.OS_max_hi:g}]       (chosen)",
        f"  A       in [{r.A_lo:g}, {r.A_hi:g}] rad"
        + ("" if spec_cfg.A_task_cap is None else f" (task cap {spec_cfg.A_task_cap:g} rad)")
        + f" (lower: deadband {friction_deadband(cfg, K_p):.2e} rad at "
        f"K_p {K_p:.0f} A/rad; upper: saturated move at J_L max takes {t_move:.3f} s)",
        f"  feasibility: T_s_max >= {spec_cfg.settle_to_rise_ratio:g} T_r_max; e_ss_max = {spec_cfg.e_ss_fraction:g} A",
    ])


if __name__ == "__main__":
    plant_cfg = load_config()
    print(summarize(load_spec_config(DEFAULT_SPECS_PATH, plant_cfg), plant_cfg))
