"""Pass rule for a step response that contains one disturbance event.

During the move, Part A's envelope is applied to the whole response.
While holding, Part A's envelope is applied to the record up to the event.
After the event the peak deviation, the return into the settling band, and
the final steady-state error are checked separately. The caller supplies the
stability flag: Part A's spectral-radius check for fixed gains, the Part B
certificate for adaptive gains.
"""

from __future__ import annotations

import numpy as np

from gaingen.metrics import SETTLING_BAND, compute_metrics
from gaingen.rewards import RewardConfig, passes
from gaingen.sim import StepResponse
from gaingen.specs import Specs

from gaingen.adaptive.disturbances import DURING_MOVE, HOLDING, DisturbanceConfig, DisturbanceEvent


def disturbance_pass(
    resp: StepResponse,
    specs: Specs,
    event: DisturbanceEvent,
    reward_cfg: RewardConfig,
    dcfg: DisturbanceConfig,
    stable: np.ndarray,
    i_max: float,
) -> np.ndarray:
    """Boolean pass flags, shape (batch,). ``event`` is shared by the batch."""
    if event.timing == DURING_MOVE:
        metrics = compute_metrics(resp.t, resp.y, specs.A, resp.i_cmd, resp.i_applied, i_max)
        return passes(metrics, specs, reward_cfg, stable=stable)
    if event.timing != HOLDING:
        raise ValueError(f"unknown timing {event.timing!r}")
    return _holding_pass(resp, specs, event, reward_cfg, dcfg, stable, i_max)


def _holding_pass(resp, specs, event, reward_cfg, dcfg, stable, i_max) -> np.ndarray:
    t = resp.t
    k_event = int(np.searchsorted(t, event.t_d, side="left"))
    k_event = min(k_event, len(t) - 1)
    pre_t = t[: k_event + 1]
    pre = compute_metrics(
        pre_t, resp.y[:, : k_event + 1], specs.A,
        resp.i_cmd[:, : k_event + 1], resp.i_applied[:, : k_event + 1], i_max,
    )
    pre_ok = passes(pre, specs, reward_cfg, stable=stable)
    amp = np.asarray(specs.A, dtype=float).reshape(-1)
    post = resp.y[:, k_event:]
    deviation = np.max(np.abs(post - amp[:, None]), axis=1) / np.abs(amp)
    peak_ok = deviation <= dcfg.hold_peak_fraction
    z = resp.y / amp[:, None]
    outside = np.abs(z - 1.0) > SETTLING_BAND
    deadline = event.t_d + specs.T_s_max
    late = outside & (t[None, :] > deadline)
    recovered = ~np.any(late, axis=1)
    tail = t >= t[-1] - 0.1 * (t[-1] - t[0]) - 1e-12
    e_ss = np.mean(np.abs(resp.y[:, tail] - amp[:, None]), axis=1)
    e_ok = e_ss <= specs.e_ss_max
    finite = np.all(np.isfinite(resp.y), axis=1)
    return pre_ok & peak_ok & recovered & e_ok & finite & np.asarray(stable, dtype=bool)
