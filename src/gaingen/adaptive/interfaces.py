"""Frozen Part B interfaces (lead-owned). Workers code against these names.

Everything that already exists is re-exported from where it lives, unchanged.
Only what is missing is defined here, as typed stubs that raise
NotImplementedError. The owning worker implements each stub at the location
named in its docstring with the same signature, and the lead switches the
name here to a re-export at merge. A change to any signature here goes
through the lead. ``tests/part_b/test_interfaces.py`` freezes them.

Units: SI throughout. Angles in rad (output side), torque in N·m (output
side), current in A, inertia in kg·m², time in s. Gains are physical
(K_p in A/rad, K_i in A/(rad·s), K_d in A·s/rad), ordered (K_p, K_i, K_d).

Gain schedule format. ``simulate_schedule`` takes one gain row per control
sample, shape (batch, n, 3) with n = sim.n_steps + 1. Decisions are held for
``decision_period`` control samples (default 20, 50 Hz at 1 kHz control);
``expand_decisions(decisions, n, decision_period)`` turns (batch, n_dec, 3)
decisions into that per-sample schedule. A constant schedule is bit-identical
to Part A's ``simulate_step``.

Response. ``simulate_schedule`` returns ``(StepResponse, controller_state)``.
StepResponse holds t (n,), y and y_meas (batch, n) rad, i_cmd and i_applied
(batch, n) A, and x_final. The applied gains trace is the schedule passed in
(the simulator never alters gains; projection happens before it). Energy
terms are not in the response: pass ``states_out`` to record the plant state
and evaluate the certificate's storage function on it.

Disturbances. ``DisturbanceEvent`` carries kind ("torque_step", "payload",
"impact"), t_d (s from the step), timing ("during_move", "holding"),
delta_tau (N·m), inertia_factor (dimensionless), pulse_tau (N·m), and
pulse_duration_s (s). ``apply_event`` turns an event into the (n,) inertia
and torque profiles ``simulate_schedule`` takes as J_profile and tau_profile.

Plant randomization. ``RandomizationConfig`` holds the training ranges;
``sample_plant_draws`` returns per-episode draws as a dict of (n,) arrays,
and ``randomized_config(cfg, draw)`` returns the plant Config for one draw.

Pass rule (section 5.1). ``episode_outcome`` applies it per row, with
divergence and unsettled checked first; ``disturbance_pass`` returns only the
pass bits. The certificate is not part of the pass.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import numpy as np

from gaingen.adaptive.certificate import CertificateConfig
from gaingen.adaptive.criteria import disturbance_pass
from gaingen.adaptive.disturbances import (
    DisturbanceConfig,
    DisturbanceEvent,
    apply_event,
    sample_episode_event,
    sample_event,
)
from gaingen.adaptive.feedforward import feedforward_current
from gaingen.adaptive.metrics import (
    DetectorConfig,
    EpisodeOutcome,
    energy_growth,
    episode_outcome,
    intervention_stats,
    limit_cycle,
    peak_deviation,
    recovery_time,
    segment_stability,
)
from gaingen.adaptive.randomization import (
    RandomizationConfig,
    randomized_config,
    sample_plant_draws,
)
from gaingen.adaptive.schedule import decision_count, expand_decisions
from gaingen.adaptive.sim import constant_schedule, simulate_schedule
from gaingen.config import Config
from gaingen.sim import StepResponse

T = TypeVar("T")

__all__ = [
    "CertificateConfig",
    "CertificateContext",
    "Config",
    "DetectorConfig",
    "DisturbanceConfig",
    "DisturbanceEvent",
    "EpisodeOutcome",
    "RandomizationConfig",
    "StepResponse",
    "apply_event",
    "certificate_ok",
    "constant_schedule",
    "count_simulated_episodes",
    "decision_count",
    "decision_time_s",
    "disturbance_pass",
    "energy_growth",
    "episode_outcome",
    "expand_decisions",
    "feedforward_current",
    "intervention_stats",
    "limit_cycle",
    "peak_deviation",
    "plot_gain_trajectories",
    "project",
    "randomized_config",
    "recovery_time",
    "sample_episode_event",
    "sample_event",
    "sample_plant_draws",
    "segment_stability",
    "simulate_schedule",
]


# --- Certificate (cert worker, section 6) -----------------------------------


@dataclass(frozen=True)
class CertificateContext:
    """What a certificate decision is evaluated against.

    plant: the nominal plant Config the certificate model is built on.
    J_L_hat: (batch,) load-inertia estimate, kg·m².
    certificate: the ``certificate`` block of configs/part_b/adaptive.yaml.
    decision_period: control samples per decision (dimensionless).
    """

    plant: Config
    J_L_hat: np.ndarray
    certificate: CertificateConfig
    decision_period: int


def certificate_ok(
    gains_prev: np.ndarray,
    gains_next: np.ndarray,
    state: np.ndarray | None,
    cfg: CertificateContext,
) -> np.ndarray:
    """Whether the change gains_prev -> gains_next is certified, per row.

    gains_prev, gains_next: (batch, 3) physical gains. state: (batch, s)
    deviation from the regulation equilibrium, or None for a certificate that
    does not use the state. Returns (batch,) bool. With gains_next equal to
    gains_prev it must accept exactly what Part A's frozen check accepts.

    Implemented by the cert worker as gaingen.adaptive.certificate.certificate_ok.
    """
    raise NotImplementedError("cert worker: implement in gaingen.adaptive.certificate")


def project(
    gains_prev: np.ndarray,
    gains_proposed: np.ndarray,
    state: np.ndarray | None,
    cfg: CertificateContext,
) -> tuple[np.ndarray, np.ndarray]:
    """Closest certified gains to gains_proposed, in natural-log gain space.

    Shapes as in ``certificate_ok``. Returns ((batch, 3) projected physical
    gains, (batch,) bool marking the rows the projection changed). A proposal
    that is already certified comes back unchanged.

    Implemented by the cert worker as gaingen.adaptive.projection.project.
    """
    raise NotImplementedError("cert worker: implement in gaingen.adaptive.projection")


# --- Cost and practicality metrics (metrics worker, section 5.4) ------------


def decision_time_s(
    decide: Callable[[np.ndarray], np.ndarray],
    observation: np.ndarray,
    repeats: int,
) -> float:
    """Median wall time of one decision at batch 1 on CPU, in seconds.

    decide: maps a (1, obs_dim) observation to (1, 3) gains, policy plus
    projection. repeats: timed calls after one warm-up call.

    Implemented by the metrics worker in gaingen.adaptive.metrics.
    """
    raise NotImplementedError("metrics worker: implement in gaingen.adaptive.metrics")


def count_simulated_episodes(run: Callable[[], T]) -> tuple[T, int]:
    """Run ``run()`` and count the episodes it simulates.

    Counts batch rows passed to gaingen.sim.simulate_step and
    gaingen.adaptive.sim.simulate_schedule, including tuning and oracle calls.
    Returns (run's result, episode count).

    Implemented by the metrics worker in gaingen.adaptive.metrics.
    """
    raise NotImplementedError("metrics worker: implement in gaingen.adaptive.metrics")


def plot_gain_trajectories(
    t: np.ndarray,
    schedules: dict[str, np.ndarray],
    path: Path,
) -> Path:
    """Plot K_p, K_i, K_d against time for one case, one line per method.

    t: (n,) s. schedules: method name -> (n, 3) physical gains. Writes the
    figure to path and returns it.

    Implemented by the metrics worker in gaingen.adaptive.metrics.
    """
    raise NotImplementedError("metrics worker: implement in gaingen.adaptive.metrics")
