"""Load and validate the plant/controller/sim config, and derive gain ranges.

All values are SI. Inertias and angles are output-side unless named motor side.
Run ``python -m gaingen.config [path]`` for a sanity printout of the derived
quantities.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# RK4 is stable for a linear decay rate lam when dt * lam < ~2.8. The tanh
# friction slope acts like a viscous term tau_c / omega_eps on J_m, so we keep
# dt * lam well inside that limit.
FRICTION_STIFFNESS_LIMIT = 1.0
# Share of rated output torque when features.load_torque is on and
# load_torque.fraction_max is absent. The only place this default is set.
DEFAULT_LOAD_TORQUE_FRACTION_MAX = 0.3

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "plant.yaml"
PLANT_CONFIG_ENV = "GAINGEN_PLANT_CONFIG"
ARCMIN_TO_RAD = math.pi / (180.0 * 60.0)


@dataclass(frozen=True)
class PlantParams:
    """Actuator parameters. J_L is not here: it varies per environment."""

    J_m: float        # kg·m², motor side
    K_t: float        # N·m/A
    b_m: float        # N·m·s/rad, motor side
    i_max: float      # A
    N: float          # motor turns per output turn
    eta: float        # efficiency on motor driving torque
    tau_c: float      # N·m, motor side
    omega_eps: float  # rad/s, motor side
    k_s: float        # N·m/rad, output side
    c_s: float        # N·m·s/rad, output side
    b_L: float        # N·m·s/rad, output side
    friction: bool
    compliance: bool
    saturation: bool
    current_lag: bool = False
    voltage_limit: bool = False
    backlash: bool = False
    current_bw: float = 0.0     # rad/s, -3 dB of the current loop; used when current_lag
    V_bus: float = 0.0          # V, DC bus; used when voltage_limit
    K_e: float = 0.0            # V·s/rad, back-EMF; used when voltage_limit
    lost_motion: float = 0.0    # rad, output-side peak-to-peak dead zone; used when backlash

    @property
    def J_m_reflected(self) -> float:
        """Rotor inertia seen at the output, kg·m²."""
        return self.J_m * self.N**2

    @property
    def torque_per_amp(self) -> float:
        """Output torque per amp of current, N·m/A."""
        return self.K_t * self.N * self.eta


@dataclass(frozen=True)
class LoadTorqueParams:
    """Held-load bound. Active only when features.load_torque is true."""

    I_rated: float       # A, motor continuous current
    fraction_max: float  # of rated output torque


@dataclass(frozen=True)
class LoadRange:
    J_L_train_min: float  # kg·m²
    J_L_train_max: float  # kg·m²
    J_L_nominal: float    # kg·m²


@dataclass(frozen=True)
class SensorParams:
    quantization: bool
    encoder_counts_per_rev: int
    noise: bool
    noise_std: float  # rad

    @property
    def resolution(self) -> float:
        """Encoder step size, rad."""
        return 2.0 * math.pi / self.encoder_counts_per_rev


@dataclass(frozen=True)
class SimParams:
    control_rate_hz: float
    substeps: int
    horizon_s: float

    @property
    def dt_control(self) -> float:
        """Control period, s."""
        return 1.0 / self.control_rate_hz

    @property
    def dt_sub(self) -> float:
        """RK4 integration step, s."""
        return self.dt_control / self.substeps

    @property
    def n_steps(self) -> int:
        """Number of control periods in the horizon."""
        return int(round(self.horizon_s * self.control_rate_hz))


FEEDBACK_OUTPUT = "output"
FEEDBACK_MOTOR = "motor"
FEEDBACK_MODES = (FEEDBACK_OUTPUT, FEEDBACK_MOTOR)


@dataclass(frozen=True)
class ControllerParams:
    N_d: float  # derivative filter coefficient
    feedback: str = FEEDBACK_OUTPUT  # "output" = theta_L; "motor" = theta_m / N (study flag)


@dataclass(frozen=True)
class GainRangeRule:
    bandwidth_min: float   # rad/s
    bandwidth_max: float   # rad/s
    damping_ratio: float
    integral_ratio: float
    off_ratio: float


@dataclass(frozen=True)
class GainRanges:
    """Physical gain bounds, ordered (K_p [A/rad], K_i [A/(rad·s)], K_d [A·s/rad])."""

    low: np.ndarray
    high: np.ndarray


@dataclass(frozen=True)
class StabilityParams:
    radius_margin: float  # PD loop: stable iff R_PD <= 1 - margin
    full_radius_tol: float  # full loop: R_full < 1 + tol (eigensolver only)


@dataclass(frozen=True)
class Config:
    plant: PlantParams
    load: LoadRange
    sensor: SensorParams
    sim: SimParams
    controller: ControllerParams
    gain_rule: GainRangeRule
    gain_ranges: GainRanges
    stability: StabilityParams
    load_torque: LoadTorqueParams | None = None   # None = feature off
    zeta_s: float | None = None                   # dimensionless; None = c_s taken from yaml


def _c_s_from_zeta(J_m: float, N: float, k_s: float, J_L_nominal: float, zeta_s: float) -> float:
    """Output-side damping (N·m·s/rad) so the compliance-mode zeta at J_L_nominal equals zeta_s.

    J_eff (kg·m²) is the reduced inertia compliance_mode already uses:
    J_m_reflected * J_L_nominal / (J_m_reflected + J_L_nominal).
    """
    J_m_reflected = J_m * N**2
    J_eff = J_m_reflected * J_L_nominal / (J_m_reflected + J_L_nominal)
    return 2.0 * zeta_s * math.sqrt(k_s * J_eff)


def compliance_mode(plant: PlantParams, J_L: float) -> tuple[float, float]:
    """Natural frequency (rad/s) and damping ratio of the compliance mode.

    Two inertias (reflected rotor and load) joined by k_s and c_s. Bearing
    drag b_m, b_L and Coulomb friction are ignored.
    """
    J_eq = plant.J_m_reflected * J_L / (plant.J_m_reflected + J_L)
    omega_n = math.sqrt(plant.k_s / J_eq)
    zeta = plant.c_s / (2.0 * math.sqrt(plant.k_s * J_eq))
    return omega_n, zeta


def rated_output_torque(cfg: Config) -> float:
    """Rated output torque, N·m: K_t * I_rated * N * eta.

    Raises ValueError when load_torque is off.
    """
    if cfg.load_torque is None:
        raise ValueError("load_torque is off; rated output torque is not defined")
    plant = cfg.plant
    return plant.K_t * cfg.load_torque.I_rated * plant.N * plant.eta


def damping_report(cfg: Config) -> dict[str, Any]:
    """Shaft damping and compliance-mode zeta at the training-load ends.

    ``c_s`` is N·m·s/rad. ``min``, ``nominal``, and ``max`` each hold ``J_L``
    (kg·m²) and ``zeta`` (dimensionless), from compliance_mode.
    """
    report: dict[str, Any] = {"c_s": cfg.plant.c_s}
    for label, J_L in (
        ("min", cfg.load.J_L_train_min),
        ("nominal", cfg.load.J_L_nominal),
        ("max", cfg.load.J_L_train_max),
    ):
        _, zeta = compliance_mode(cfg.plant, J_L)
        report[label] = {"J_L": J_L, "zeta": zeta}
    return report


def derive_gain_ranges(plant: PlantParams, load: LoadRange, rule: GainRangeRule) -> GainRanges:
    """Gain bounds from the rigid-body model over the training load range.

    For inertia J and bandwidth w: K_p = J w^2 / k_a, K_d = 2 zeta J w / k_a,
    K_i = K_p w / integral_ratio. K_d and K_i lower bounds are off_ratio times
    their smallest nominal value ("term off"). Bounds round outward to decades.
    """
    k_a = plant.torque_per_amp
    J_lo = load.J_L_train_min + plant.J_m_reflected
    J_hi = load.J_L_train_max + plant.J_m_reflected
    w_lo, w_hi = rule.bandwidth_min, rule.bandwidth_max

    def nominal(J: float, w: float) -> tuple[float, float, float]:
        kp = J * w**2 / k_a
        return kp, kp * w / rule.integral_ratio, 2.0 * rule.damping_ratio * J * w / k_a

    kp_lo, ki_lo, kd_lo = nominal(J_lo, w_lo)
    kp_hi, ki_hi, kd_hi = nominal(J_hi, w_hi)
    low = np.array([kp_lo, rule.off_ratio * ki_lo, rule.off_ratio * kd_lo])
    high = np.array([kp_hi, ki_hi, kd_hi])
    return GainRanges(
        low=10.0 ** np.floor(np.log10(low)),
        high=10.0 ** np.ceil(np.log10(high)),
    )


def default_config_path() -> Path:
    """plant.yaml, or GAINGEN_PLANT_CONFIG when set (second-config studies)."""
    override = os.environ.get(PLANT_CONFIG_ENV)
    return Path(override) if override else DEFAULT_CONFIG_PATH


def load_config(path: str | Path | None = None) -> Config:
    """Read a YAML config, validate it, and derive gain ranges.

    Raises ValueError with the offending key on any missing or invalid value.
    Missing optional feature keys default off so plant.yaml can stay unchanged.
    """
    path = default_config_path() if path is None else Path(path)
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping at top level")

    current_lag = _optional_bool(raw, "features", "current_lag", False)
    voltage_limit = _optional_bool(raw, "features", "voltage_limit", False)
    backlash = _optional_bool(raw, "features", "backlash", False)
    current_bw = (
        2.0 * math.pi * _positive(raw, "current_loop", "bandwidth_hz")
        if current_lag or _has_key(raw, "current_loop", "bandwidth_hz") else 0.0
    )
    V_bus = _optional_positive(raw, "voltage", "V_bus", 0.0)
    K_e = _optional_positive(raw, "voltage", "K_e", 0.0)
    lost_motion = (
        _non_negative(raw, "gearbox", "lost_motion_arcmin") * ARCMIN_TO_RAD
        if backlash or _has_key(raw, "gearbox", "lost_motion_arcmin") else 0.0
    )
    if current_lag and current_bw <= 0:
        raise ValueError("features.current_lag is on: current_loop.bandwidth_hz must be positive")
    if voltage_limit and not (V_bus > 0 and K_e > 0):
        raise ValueError("features.voltage_limit is on: voltage.V_bus and voltage.K_e must be positive")

    plant = PlantParams(
        J_m=_positive(raw, "motor", "J_m"),
        K_t=_positive(raw, "motor", "K_t"),
        b_m=_non_negative(raw, "motor", "b_m"),
        i_max=_positive(raw, "motor", "i_max"),
        N=_positive(raw, "gearbox", "N"),
        eta=_positive(raw, "gearbox", "eta"),
        tau_c=_non_negative(raw, "gearbox", "tau_c"),
        omega_eps=_positive(raw, "gearbox", "omega_eps"),
        k_s=_positive(raw, "compliance", "k_s"),
        c_s=_resolved_c_s(raw),
        b_L=_non_negative(raw, "load", "b_L"),
        friction=_bool(raw, "features", "friction"),
        compliance=_bool(raw, "features", "compliance"),
        saturation=_bool(raw, "features", "saturation"),
        current_lag=current_lag,
        voltage_limit=voltage_limit,
        backlash=backlash,
        current_bw=current_bw,
        V_bus=V_bus,
        K_e=K_e,
        lost_motion=lost_motion,
    )
    load = LoadRange(
        J_L_train_min=_positive(raw, "load", "J_L_train_min"),
        J_L_train_max=_positive(raw, "load", "J_L_train_max"),
        J_L_nominal=_positive(raw, "load", "J_L_nominal"),
    )
    sensor = SensorParams(
        quantization=_bool(raw, "sensor", "quantization"),
        encoder_counts_per_rev=int(_positive(raw, "sensor", "encoder_counts_per_rev")),
        noise=_bool(raw, "sensor", "noise"),
        noise_std=_non_negative(raw, "sensor", "noise_std"),
    )
    sim = SimParams(
        control_rate_hz=_positive(raw, "sim", "control_rate_hz"),
        substeps=int(_positive(raw, "sim", "substeps")),
        horizon_s=_positive(raw, "sim", "horizon_s"),
    )
    ctrl_block = raw.get("controller") if isinstance(raw.get("controller"), dict) else {}
    feedback = ctrl_block.get("feedback", FEEDBACK_OUTPUT)
    if feedback not in FEEDBACK_MODES:
        raise ValueError(f"controller.feedback must be one of {FEEDBACK_MODES}, got {feedback!r}")
    controller = ControllerParams(N_d=_positive(raw, "controller", "N_d"), feedback=feedback)
    rule = GainRangeRule(
        bandwidth_min=_positive(raw, "gain_ranges", "bandwidth_min"),
        bandwidth_max=_positive(raw, "gain_ranges", "bandwidth_max"),
        damping_ratio=_positive(raw, "gain_ranges", "damping_ratio"),
        integral_ratio=_positive(raw, "gain_ranges", "integral_ratio"),
        off_ratio=_positive(raw, "gain_ranges", "off_ratio"),
    )

    margin = _positive(raw, "stability", "radius_margin")
    if not 0 < margin < 1:
        raise ValueError(f"stability.radius_margin must be in (0, 1), got {margin}")
    full_tol = _positive(raw, "stability", "full_radius_tol")
    if not 0 < full_tol < 1:
        raise ValueError(f"stability.full_radius_tol must be in (0, 1), got {full_tol}")
    stability = StabilityParams(radius_margin=margin, full_radius_tol=full_tol)
    load_torque = _load_torque(raw)
    zeta_s = _positive_if_present(raw, "compliance", "zeta_s")

    _check_consistency(plant, load, sim, rule)
    return Config(
        plant=plant,
        load=load,
        sensor=sensor,
        sim=sim,
        controller=controller,
        gain_rule=rule,
        gain_ranges=derive_gain_ranges(plant, load, rule),
        stability=stability,
        load_torque=load_torque,
        zeta_s=zeta_s,
    )


def _resolved_c_s(raw: dict) -> float:
    """yaml c_s (N·m·s/rad), or the zeta_s formula when compliance.zeta_s is set."""
    c_s = _non_negative(raw, "compliance", "c_s")
    zeta_s = _positive_if_present(raw, "compliance", "zeta_s")
    if zeta_s is None:
        return c_s
    return _c_s_from_zeta(
        _positive(raw, "motor", "J_m"),
        _positive(raw, "gearbox", "N"),
        _positive(raw, "compliance", "k_s"),
        _positive(raw, "load", "J_L_nominal"),
        zeta_s,
    )


def _load_torque(raw: dict) -> LoadTorqueParams | None:
    """None when features.load_torque is absent or false."""
    if not _optional_bool(raw, "features", "load_torque", False):
        return None
    if _has_key(raw, "load_torque", "fraction_max"):
        fraction_max = _positive(raw, "load_torque", "fraction_max")
    else:
        fraction_max = DEFAULT_LOAD_TORQUE_FRACTION_MAX
    return LoadTorqueParams(I_rated=_positive(raw, "motor", "I_rated"), fraction_max=fraction_max)


def friction_stiffness(plant: PlantParams, sim: SimParams) -> float:
    """dt * (tau_c / omega_eps) / J_m, the RK4 step size relative to the friction slope."""
    return sim.dt_sub * (plant.tau_c / plant.omega_eps) / plant.J_m


def friction_slope_output(plant: PlantParams) -> float:
    """Near-zero tanh slope reflected to the output, N·m·s/rad: N² tau_c / omega_eps."""
    return plant.N**2 * plant.tau_c / plant.omega_eps


def substeps_for_stiffness(plant: PlantParams, sim: SimParams) -> int:
    """Smallest substep count at or above sim.substeps with friction stiffness strictly below the limit."""
    need = sim.dt_control * (plant.tau_c / plant.omega_eps) / plant.J_m / FRICTION_STIFFNESS_LIMIT
    return max(sim.substeps, math.floor(need) + 1)


def variant_config(
    cfg: Config,
    omega_eps_factor: float = 1.0,
    c_s_factor: float = 1.0,
    feedback: str | None = None,
) -> Config:
    """Study-only plant/controller variant. Does not write plant.yaml. Stiffness stays below the limit."""
    if omega_eps_factor <= 0 or c_s_factor <= 0:
        raise ValueError("variant factors must be positive")
    plant = replace(cfg.plant, omega_eps=cfg.plant.omega_eps * omega_eps_factor, c_s=cfg.plant.c_s * c_s_factor)
    sub = substeps_for_stiffness(plant, cfg.sim)
    sim = replace(cfg.sim, substeps=sub)
    stiffness = friction_stiffness(plant, sim)
    if stiffness >= FRICTION_STIFFNESS_LIMIT:
        raise ValueError(f"variant stiffness {stiffness:.3g} is not below {FRICTION_STIFFNESS_LIMIT}")
    ctrl = cfg.controller if feedback is None else replace(cfg.controller, feedback=feedback)
    if ctrl.feedback not in FEEDBACK_MODES:
        raise ValueError(f"controller.feedback must be one of {FEEDBACK_MODES}, got {ctrl.feedback!r}")
    return replace(cfg, plant=plant, sim=sim, controller=ctrl)


def _check_consistency(plant: PlantParams, load: LoadRange, sim: SimParams, rule: GainRangeRule) -> None:
    if plant.eta > 1.0:
        raise ValueError(f"gearbox.eta must be in (0, 1], got {plant.eta}")
    if not load.J_L_train_min < load.J_L_nominal < load.J_L_train_max:
        raise ValueError(
            "load: need J_L_train_min < J_L_nominal < J_L_train_max, got "
            f"{load.J_L_train_min}, {load.J_L_nominal}, {load.J_L_train_max}"
        )
    if rule.bandwidth_min >= rule.bandwidth_max:
        raise ValueError("gain_ranges: bandwidth_min must be below bandwidth_max")

    stiffness = friction_stiffness(plant, sim)
    if stiffness >= FRICTION_STIFFNESS_LIMIT:
        raise ValueError(
            f"dt_sub * (tau_c / omega_eps) / J_m = {stiffness:.3g} must be below "
            f"{FRICTION_STIFFNESS_LIMIT}; raise omega_eps or substeps, or RK4 may go unstable"
        )

    omega_res, _ = compliance_mode(plant, load.J_L_train_max)
    if rule.bandwidth_max >= omega_res:
        raise ValueError(
            f"gain_ranges.bandwidth_max = {rule.bandwidth_max} rad/s must be below the lowest "
            f"compliance resonance ({omega_res:.1f} rad/s at J_L_train_max)"
        )


def _has_key(raw: dict, section: str, key: str) -> bool:
    block = raw.get(section)
    return isinstance(block, dict) and key in block


def _optional_bool(raw: dict, section: str, key: str, default: bool) -> bool:
    if not _has_key(raw, section, key):
        return default
    return _bool(raw, section, key)


def _optional_positive(raw: dict, section: str, key: str, default: float) -> float:
    if not _has_key(raw, section, key):
        return default
    return _positive(raw, section, key)


def _positive_if_present(raw: dict, section: str, key: str) -> float | None:
    """Positive value, or None when the key is absent."""
    if not _has_key(raw, section, key):
        return None
    return _positive(raw, section, key)


def _get(raw: dict, section: str, key: str) -> Any:
    block = raw.get(section)
    if not isinstance(block, dict) or key not in block:
        raise ValueError(f"config is missing {section}.{key}")
    return block[key]


def _number(raw: dict, section: str, key: str) -> float:
    value = _get(raw, section, key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{section}.{key} must be a finite number, got {value!r}")
    return float(value)


def _positive(raw: dict, section: str, key: str) -> float:
    value = _number(raw, section, key)
    if value <= 0:
        raise ValueError(f"{section}.{key} must be positive, got {value}")
    return value


def _non_negative(raw: dict, section: str, key: str) -> float:
    value = _number(raw, section, key)
    if value < 0:
        raise ValueError(f"{section}.{key} must be non-negative, got {value}")
    return value


def _bool(raw: dict, section: str, key: str) -> bool:
    value = _get(raw, section, key)
    if not isinstance(value, bool):
        raise ValueError(f"{section}.{key} must be true or false, got {value!r}")
    return value


def summarize(cfg: Config) -> str:
    """Human-readable sanity printout of derived quantities."""
    lines = ["Compliance mode (two-inertia approximation):"]
    if cfg.zeta_s is not None:
        lines.append(
            f"  c_s = {cfg.plant.c_s:.6g} N·m·s/rad from zeta_s = {cfg.zeta_s:g} at J_L nominal"
        )
    if cfg.load_torque is not None:
        lines.append(
            f"Rated output torque = {rated_output_torque(cfg):.6g} N·m "
            f"(I_rated {cfg.load_torque.I_rated:g} A, fraction_max {cfg.load_torque.fraction_max:g})"
        )
    for label, J_L in (
        ("min", cfg.load.J_L_train_min),
        ("nominal", cfg.load.J_L_nominal),
        ("max", cfg.load.J_L_train_max),
    ):
        w, z = compliance_mode(cfg.plant, J_L)
        lines.append(f"  J_L {label:>7} = {J_L:<6g} kg·m²: w_n = {w:6.1f} rad/s ({w / (2 * math.pi):5.1f} Hz), zeta = {z:.3f}")
    lines.append(f"Friction stiffness dt*(tau_c/omega_eps)/J_m = {friction_stiffness(cfg.plant, cfg.sim):.3f} (limit {FRICTION_STIFFNESS_LIMIT})")
    lines.append("Gain ranges (from training load range):")
    for name, unit, lo, hi in zip(("K_p", "K_i", "K_d"), ("A/rad", "A/(rad·s)", "A·s/rad"), cfg.gain_ranges.low, cfg.gain_ranges.high):
        lines.append(f"  {name} in [{lo:g}, {hi:g}] {unit}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(summarize(load_config(sys.argv[1] if len(sys.argv) > 1 else None)))
