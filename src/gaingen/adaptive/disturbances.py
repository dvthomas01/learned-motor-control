"""Disturbance events for Part B. Each kind is off unless a config flag enables it.

Torque is N·m on the output side. Inertia is kg·m² on the output side.
Times are seconds. Magnitudes are fractions of the rated output torque, or a
multiplicative factor on the load inertia.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gaingen.config import Config, rated_output_torque


TORQUE_STEP = "torque_step"
PAYLOAD = "payload"
IMPACT = "impact"
KINDS = (TORQUE_STEP, PAYLOAD, IMPACT)
DURING_MOVE = "during_move"
HOLDING = "holding"


@dataclass(frozen=True)
class DisturbanceConfig:
    """Sampling bounds. Flags default off so a Part A run draws nothing."""

    enabled: bool
    torque_step: bool
    payload: bool
    impact: bool
    torque_fraction_max: float   # of rated output torque
    inertia_factor_min: float
    inertia_factor_max: float
    impact_fraction_max: float
    impact_duration_min_s: float
    impact_duration_max_s: float
    decision_period: int
    hold_peak_fraction: float    # of |A|, after a holding event
    during_move_start_s: float = 0.05    # s, earliest during-move event
    holding_end_margin_s: float = 0.6    # s, latest holding event is horizon minus this
    no_event_probability: float = 0.2    # per episode


@dataclass(frozen=True)
class DisturbanceEvent:
    """One event on one episode. t_d is seconds from the step command."""

    kind: str
    t_d: float
    timing: str
    delta_tau: float          # N·m, added and held, torque_step only
    inertia_factor: float     # payload only
    pulse_tau: float          # N·m, impact only
    pulse_duration_s: float   # s, impact only


def load_disturbance_config(path: str, raw: dict | None = None) -> DisturbanceConfig:
    import yaml
    from pathlib import Path
    data = raw if raw is not None else yaml.safe_load(Path(path).read_text())
    block = data["disturbances"]
    return DisturbanceConfig(
        enabled=bool(block["enabled"]),
        torque_step=bool(block["torque_step"]),
        payload=bool(block["payload"]),
        impact=bool(block["impact"]),
        torque_fraction_max=float(block["torque_fraction_max"]),
        inertia_factor_min=float(block["inertia_factor_min"]),
        inertia_factor_max=float(block["inertia_factor_max"]),
        impact_fraction_max=float(block["impact_fraction_max"]),
        impact_duration_min_s=float(block["impact_duration_min_s"]),
        impact_duration_max_s=float(block["impact_duration_max_s"]),
        decision_period=int(block["decision_period"]),
        hold_peak_fraction=float(block["hold_peak_fraction"]),
        during_move_start_s=float(block["during_move_start_s"]),
        holding_end_margin_s=float(block["holding_end_margin_s"]),
        no_event_probability=float(block["no_event_probability"]),
    )


def sample_episode_event(
    spec_T_s_max: float,
    horizon_s: float,
    cfg: Config,
    dcfg: DisturbanceConfig,
    rng: np.random.Generator,
) -> DisturbanceEvent | None:
    """At most one event per episode. None when events are off or the no-event draw hits."""
    if not dcfg.enabled or not (dcfg.torque_step or dcfg.payload or dcfg.impact):
        return None
    if rng.uniform() < dcfg.no_event_probability:
        return None
    return sample_event(spec_T_s_max, horizon_s, cfg, dcfg, rng)


def sample_event(
    spec_T_s_max: float,
    horizon_s: float,
    cfg: Config,
    dcfg: DisturbanceConfig,
    rng: np.random.Generator,
    kind: str | None = None,
    timing: str | None = None,
) -> DisturbanceEvent:
    """Draw one event. ``kind`` and ``timing`` may be fixed by the caller."""
    enabled = [name for name, flag in (
        (TORQUE_STEP, dcfg.torque_step), (PAYLOAD, dcfg.payload), (IMPACT, dcfg.impact)
    ) if flag]
    if kind is None:
        if not enabled:
            raise ValueError("no disturbance kind is enabled")
        kind = str(rng.choice(np.array(enabled)))
    if kind not in KINDS:
        raise ValueError(f"unknown disturbance kind {kind!r}")
    if timing is None:
        timing = str(rng.choice(np.array([DURING_MOVE, HOLDING])))
    if timing not in (DURING_MOVE, HOLDING):
        raise ValueError(f"unknown timing {timing!r}")
    t_lo, t_hi = _window(timing, float(spec_T_s_max), float(horizon_s), dcfg)
    t_d = float(rng.uniform(t_lo, t_hi))
    rated = rated_output_torque(cfg)
    delta = 0.0
    factor = 1.0
    pulse = 0.0
    duration = 0.0
    if kind == TORQUE_STEP:
        fraction = float(rng.uniform(-dcfg.torque_fraction_max, dcfg.torque_fraction_max))
        delta = fraction * rated
    elif kind == PAYLOAD:
        log_lo, log_hi = np.log(dcfg.inertia_factor_min), np.log(dcfg.inertia_factor_max)
        factor = float(np.exp(rng.uniform(log_lo, log_hi)))
    else:
        fraction = float(rng.uniform(-dcfg.impact_fraction_max, dcfg.impact_fraction_max))
        pulse = fraction * rated
        duration = float(rng.uniform(dcfg.impact_duration_min_s, dcfg.impact_duration_max_s))
    return DisturbanceEvent(kind, t_d, timing, delta, factor, pulse, duration)


def _window(
    timing: str, t_s_max: float, horizon_s: float, dcfg: DisturbanceConfig
) -> tuple[float, float]:
    """Event-time bounds in s.

    During the move: [during_move_start_s, T_s_max]. When T_s_max is below the
    start, the window collapses to T_s_max. Holding: [T_s_max, horizon - margin].
    """
    if timing == DURING_MOVE:
        hi = min(t_s_max, horizon_s)
        if hi <= 0.0:
            raise ValueError("during-move window is empty")
        return min(dcfg.during_move_start_s, hi), hi
    lo = min(t_s_max, horizon_s)
    hi = horizon_s - dcfg.holding_end_margin_s
    if hi < lo:
        raise ValueError(f"holding window is empty: T_s_max {lo} s, latest event {hi} s")
    return lo, hi


def apply_event(
    event: DisturbanceEvent | None,
    t: np.ndarray,
    J_L: float,
    tau_ext: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample inertia (kg·m²) and torque (N·m) for one episode.

    The event is active on samples with t >= t_d, and the plant integration
    that follows that sample sees it. An impact additionally ends after its
    duration. Torque steps add to the torque that was already there. A None
    event gives constant profiles.
    """
    t = np.asarray(t, dtype=np.float64)
    n = len(t)
    inertia = np.full(n, float(J_L), dtype=np.float64)
    torque = np.full(n, float(tau_ext), dtype=np.float64)
    if event is None:
        return inertia, torque
    active = t >= event.t_d
    if event.kind == TORQUE_STEP:
        torque[active] += event.delta_tau
    elif event.kind == PAYLOAD:
        inertia[active] = float(J_L) * event.inertia_factor
    elif event.kind == IMPACT:
        pulse = active & (t < event.t_d + event.pulse_duration_s)
        torque[pulse] += event.pulse_tau
    else:
        raise ValueError(f"unknown disturbance kind {event.kind!r}")
    return inertia, torque
