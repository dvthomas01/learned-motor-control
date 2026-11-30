"""Closed-loop rollouts for one disturbance event.

Fixed gains use one call. The error law steps one decision at a time so the
measured error and rate can set the next gains, and so the projection can
refuse a step. Controller state is carried across decisions.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from gaingen.adaptive.certificate import CertificateConfig, project_gains
from gaingen.controller import gains_from_normalized
from gaingen.stability import closed_loop_radii, is_stable
from gaingen.adaptive.disturbances import DisturbanceEvent, apply_event
from gaingen.adaptive.law import law_gains
from gaingen.adaptive.schedule import decision_count
from gaingen.adaptive.sim import constant_schedule, simulate_schedule
from gaingen.config import Config
from gaingen.sim import StepResponse


def rollout_fixed(
    gains: np.ndarray,
    J_L: float,
    amplitude: float,
    tau_ext: float,
    event: DisturbanceEvent | None,
    cfg: Config,
    i_ff: float = 0.0,
) -> StepResponse:
    """i_ff: feedforward current, A, from the initial torque estimate."""
    n = cfg.sim.n_steps + 1
    t = np.arange(n) * cfg.sim.dt_control
    inertia, torque = apply_event(event, t, J_L, tau_ext)
    schedule = constant_schedule(np.asarray(gains, dtype=float).reshape(1, 3), n)
    resp, _ = simulate_schedule(
        schedule, np.array([J_L]), amplitude, cfg,
        tau_profile=torque.reshape(1, n), J_profile=inertia.reshape(1, n),
        i_ff=np.array([i_ff]),
    )
    return resp


def rollout_law(
    action: np.ndarray,
    J_L: float,
    amplitude: float,
    t_r_max: float,
    tau_ext: float,
    event: DisturbanceEvent | None,
    cfg: Config,
    decision_period: int,
    slope_limit: float,
    project: bool,
    cert: CertificateConfig | None,
    i_ff: float = 0.0,
) -> tuple[StepResponse, np.ndarray, int]:
    """Returns the response, the gains used at each decision, and how many were changed by the projection.

    i_ff: feedforward current, A, from the initial torque estimate.
    """
    n = cfg.sim.n_steps + 1
    dt = cfg.sim.dt_control
    t = np.arange(n) * dt
    inertia, torque = apply_event(event, t, J_L, tau_ext)
    n_dec = decision_count(n - 1, decision_period)
    used = np.zeros((n_dec, 3), dtype=float)
    intervened = 0
    state = np.zeros((1, 4))
    ctrl = np.zeros((1, 4))
    y = np.zeros((1, n))
    y_meas = np.zeros((1, n))
    i_cmd = np.zeros((1, n))
    i_applied = np.zeros((1, n))
    fresh = True
    cursor = 0
    current = None
    integrations_left = n - 1
    for d in range(n_dec):
        steps = min(decision_period, integrations_left)
        terminal = steps == integrations_left
        length = steps if not terminal else steps + 1
        theta = float(state[0, 2])
        rate = float(state[0, 3])
        proposed = law_gains(action, amplitude - theta, rate, amplitude, t_r_max, cfg, slope_limit)
        if project:
            before = proposed.copy()
            if current is None:
                proposed = _project_initial(proposed, J_L, cfg, cert)
            else:
                proposed = project_gains(current, proposed, np.array([J_L]), cfg, cert)[0]
            if not np.array_equal(before, proposed):
                intervened += 1
        current = proposed.copy()
        used[d] = proposed
        chunk_horizon = steps * dt
        chunk_cfg = replace(cfg, sim=replace(cfg.sim, horizon_s=chunk_horizon))
        schedule = constant_schedule(proposed.reshape(1, 3), length)
        consistent = inertia[0] if cursor == 0 else inertia[cursor - 1]
        resp, ctrl = simulate_schedule(
            schedule, np.array([J_L]), amplitude, chunk_cfg,
            tau_profile=torque[cursor:cursor + length].reshape(1, length),
            J_profile=inertia[cursor:cursor + length].reshape(1, length),
            initial_state=state,
            J_consistent=np.array([consistent]),
            controller_state=ctrl,
            fresh=fresh,
            integrate_last=not terminal,
            i_ff=np.array([i_ff]),
            previous_gains=None if d == 0 else used[d - 1].reshape(1, 3),
        )
        y[0, cursor:cursor + length] = resp.y[0]
        y_meas[0, cursor:cursor + length] = resp.y_meas[0]
        i_cmd[0, cursor:cursor + length] = resp.i_cmd[0]
        i_applied[0, cursor:cursor + length] = resp.i_applied[0]
        state = resp.x_final.copy()
        cursor += steps
        integrations_left -= steps
        fresh = False
    if cursor < n - 1:
        raise RuntimeError("the law rollout did not cover the horizon")
    response = StepResponse(
        t=t, y=y, y_meas=y_meas, i_cmd=i_cmd, i_applied=i_applied, x_final=state,
    )
    return response, used, intervened


def _project_initial(proposed: np.ndarray, J_L: float, cfg: Config, cert: CertificateConfig) -> np.ndarray:
    """First gain of an episode. A frozen-stable proposal is kept.

    Otherwise the proposal is pulled, in log gain, toward the center of the
    normalized box, which is the same projection used between decisions.
    """
    J = np.array([J_L])
    radii = closed_loop_radii(cfg, J, proposed.reshape(1, 3))
    if bool(is_stable(radii, cfg)[0]):
        return proposed
    center = gains_from_normalized(np.array([[0.0, -0.5, 0.0]]), cfg.gain_ranges)[0]
    return project_gains(center, proposed, J, cfg, cert)[0]
