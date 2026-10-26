"""Step-response metrics, batched. Every method (learned and baseline) is scored here.

Definitions follow the project notes section 5 and are computed on z = y / A, so the
sign of the step does not matter:
- t_r (s): first crossing of 10% to first crossing of 90%, both linearly
  interpolated between samples. If either level is never reached, t_r = horizon
  and never_rose is set.
- t_s (s): last exit from the ±2% band, linearly interpolated. If the response
  is outside the band at the horizon, t_s = horizon and unsettled is set.
- overshoot (fraction of A): max(z) - 1, floored at 0.
- e_ss (rad): mean |y - A| over the final 10% of the horizon.
- diverged: any non-finite sample or |y| > 10 |A|. For diverged rows t_r, t_s,
  overshoot, and e_ss are inf, and unsettled and never_rose are False. The
  flags, not the values, are the source of truth: rewards must check diverged
  and unsettled before computing any violation.

Logging-only metrics (never used in any reward). Current sample k is held over
[t[k], t[k+1]), so the last sample is never applied and is excluded. For
diverged rows only the periods before the first diverged sample count.
- sat_frac: fraction of applied periods with |i_cmd| > i_max.
- effort (A²·s): sum of i_applied² dt over applied periods.
- i_peak (A): max |i_applied| over applied periods.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gaingen.config import Config
from gaingen.sim import StepResponse

RISE_LOW = 0.1
RISE_HIGH = 0.9
SETTLING_BAND = 0.02
STEADY_STATE_WINDOW = 0.1  # fraction of the horizon
DIVERGENCE_FACTOR = 10.0


@dataclass(frozen=True)
class StepMetrics:
    """Per-environment metrics, each of shape (batch,)."""

    t_r: np.ndarray         # s
    t_s: np.ndarray         # s
    overshoot: np.ndarray   # fraction of A
    e_ss: np.ndarray        # rad
    diverged: np.ndarray    # bool
    unsettled: np.ndarray   # bool
    never_rose: np.ndarray  # bool, logging and failure analysis only
    sat_frac: np.ndarray    # fraction of applied control periods
    effort: np.ndarray      # A²·s
    i_peak: np.ndarray      # A


def compute_metrics(
    t: np.ndarray,
    y: np.ndarray,
    amplitude: float | np.ndarray,
    i_cmd: np.ndarray,
    i_applied: np.ndarray,
    i_max: float,
) -> StepMetrics:
    """Metrics for a batch of step responses.

    t: (n,) s, strictly increasing. y, i_cmd, i_applied: (batch, n) in rad and A.
    amplitude: step size in rad, scalar or (batch,), nonzero. i_max: current
    limit in A, np.inf when saturation is off.
    """
    t, y, amp, i_cmd, i_applied = _validate(t, y, amplitude, i_cmd, i_applied, i_max)
    n = len(t)
    horizon = t[-1]

    # Diverged rows can hold inf/nan; their values are overwritten below.
    with np.errstate(all="ignore"):
        z = y / amp[:, None]
        bad = ~np.isfinite(z) | (np.abs(z) > DIVERGENCE_FACTOR)
        diverged = bad.any(axis=1)
        k_div = np.where(diverged, np.argmax(bad, axis=1), n)

        t10, reached10 = _first_crossing(t, z, RISE_LOW)
        t90, reached90 = _first_crossing(t, z, RISE_HIGH)
        never_rose = ~(reached10 & reached90)
        t_r = np.where(never_rose, horizon, t90 - t10)

        t_s, unsettled = _settling_time(t, z)
        overshoot = np.maximum(0.0, z.max(axis=1) - 1.0)

        span = horizon - t[0]
        tail = t >= horizon - STEADY_STATE_WINDOW * span - 1e-9 * span
        e_ss = np.mean(np.abs(y[:, tail] - amp[:, None]), axis=1)

        sat_frac, effort, i_peak = _current_metrics(t, i_cmd, i_applied, i_max, np.minimum(k_div, n - 1))

    for arr in (t_r, t_s, overshoot, e_ss):
        arr[diverged] = np.inf
    never_rose &= ~diverged
    unsettled &= ~diverged

    return StepMetrics(
        t_r=t_r, t_s=t_s, overshoot=overshoot, e_ss=e_ss,
        diverged=diverged, unsettled=unsettled, never_rose=never_rose,
        sat_frac=sat_frac, effort=effort, i_peak=i_peak,
    )


def metrics_from_response(resp: StepResponse, amplitude: float | np.ndarray, cfg: Config) -> StepMetrics:
    """compute_metrics on simulator output, with the current limit taken from cfg."""
    i_max = cfg.plant.i_max if cfg.plant.saturation else np.inf
    return compute_metrics(resp.t, resp.y, amplitude, resp.i_cmd, resp.i_applied, i_max)


def _first_crossing(t: np.ndarray, z: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Interpolated time of the first sample with z >= level, and whether it exists."""
    above = z >= level
    reached = above.any(axis=1)
    k = np.argmax(above, axis=1)
    rows = np.arange(len(z))
    k0 = np.maximum(k - 1, 0)
    z0, z1 = z[rows, k0], z[rows, k]
    frac = np.where(k > 0, (level - z0) / (z1 - z0), 0.0)
    return t[k0] + frac * (t[k] - t[k0]), reached


def _settling_time(t: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interpolated last exit from the band, and the unsettled flag."""
    n = z.shape[1]
    outside = np.abs(z - 1.0) > SETTLING_BAND
    unsettled = outside[:, -1].copy()
    ever_outside = outside.any(axis=1)
    j = n - 1 - np.argmax(outside[:, ::-1], axis=1)
    j1 = np.minimum(j + 1, n - 1)
    rows = np.arange(len(z))
    zj, zj1 = z[rows, j], z[rows, j1]
    edge = np.where(zj > 1.0, 1.0 + SETTLING_BAND, 1.0 - SETTLING_BAND)
    frac = np.where(j1 > j, (zj - edge) / (zj - zj1), 0.0)
    t_exit = t[j] + frac * (t[j1] - t[j])
    t_s = np.where(unsettled, t[-1], np.where(ever_outside, t_exit, t[0]))
    return t_s, unsettled


def _current_metrics(
    t: np.ndarray, i_cmd: np.ndarray, i_applied: np.ndarray, i_max: float, n_applied: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """sat_frac, effort, i_peak over the first n_applied control periods of each row."""
    dt = np.diff(t)
    applied = np.arange(len(dt))[None, :] < n_applied[:, None]
    cmd, cur = i_cmd[:, :-1], i_applied[:, :-1]
    saturated = np.where(applied, np.abs(cmd) > i_max, False)
    sat_frac = saturated.sum(axis=1) / np.maximum(n_applied, 1)
    effort = np.where(applied, cur**2 * dt, 0.0).sum(axis=1)
    i_peak = np.where(applied, np.abs(cur), 0.0).max(axis=1)
    return sat_frac, effort, i_peak


def _validate(t, y, amplitude, i_cmd, i_applied, i_max):
    t = np.asarray(t, dtype=np.float64)
    if t.ndim != 1 or len(t) < 2 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("t must be a finite, strictly increasing 1-D array with at least 2 samples")
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != len(t):
        raise ValueError(f"y must have shape (batch, {len(t)}), got {y.shape}")
    i_cmd = np.asarray(i_cmd, dtype=np.float64)
    i_applied = np.asarray(i_applied, dtype=np.float64)
    if i_cmd.shape != y.shape or i_applied.shape != y.shape:
        raise ValueError(f"i_cmd and i_applied must have shape {y.shape}")
    amp = np.asarray(amplitude, dtype=np.float64)
    if amp.ndim > 1 or (amp.ndim == 1 and amp.shape != (len(y),)):
        raise ValueError(f"amplitude must be a scalar or shape ({len(y)},), got {amp.shape}")
    amp = np.broadcast_to(amp, (len(y),)).copy()
    if not np.all(np.isfinite(amp)) or np.any(amp == 0):
        raise ValueError("amplitude must be finite and nonzero")
    if not i_max > 0:
        raise ValueError(f"i_max must be positive (np.inf for no limit), got {i_max}")
    return t, y, amp, i_cmd, i_applied
