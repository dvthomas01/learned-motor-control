"""Part B episode metrics and the section 5.1 pass rule.

Angles are rad, times s, current A. Deviations are fractions of |A|. The
certificate is not part of the pass; it is a separate safety metric.
"""

from __future__ import annotations

import functools
import inspect
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Sequence, TypeVar

import numpy as np

from gaingen.config import Config
from gaingen.metrics import SETTLING_BAND, StepMetrics, _settling_time, compute_metrics
from gaingen.rewards import RewardConfig, violations
from gaingen.sim import StepResponse
from gaingen.specs import Specs
from gaingen.stability import closed_loop_radii, is_stable

from gaingen.adaptive.disturbances import DURING_MOVE, HOLDING, DisturbanceConfig, DisturbanceEvent


@dataclass(frozen=True)
class DetectorConfig:
    limit_cycle_window_s: float      # s, tail window examined
    limit_cycle_min_crossings: int   # crossings of the window mean
    limit_cycle_sustain_ratio: float  # late-half over early-half amplitude
    energy_tolerance: float          # relative rise allowed on a quiet run
    energy_floor: float              # J, scale below which growth is measured absolutely


def load_detector_config(path: str | Path, raw: dict | None = None) -> DetectorConfig:
    import yaml
    data = raw if raw is not None else yaml.safe_load(Path(path).read_text())
    block = data["detectors"]
    return DetectorConfig(
        limit_cycle_window_s=float(block["limit_cycle_window_s"]),
        limit_cycle_min_crossings=int(block["limit_cycle_min_crossings"]),
        limit_cycle_sustain_ratio=float(block["limit_cycle_sustain_ratio"]),
        energy_tolerance=float(block["energy_tolerance"]),
        energy_floor=float(block["energy_floor"]),
    )


def _event_index(t: np.ndarray, t_d: float) -> int:
    """First sample with t >= t_d, the sample from which the event is active."""
    return min(int(np.searchsorted(t, t_d, side="left")), len(t) - 1)


def peak_deviation(t: np.ndarray, y: np.ndarray, amplitude: np.ndarray, t_d: np.ndarray) -> np.ndarray:
    """max |y - A| / |A| from the event on, per row. NaN where t_d is NaN (no event)."""
    amp = np.broadcast_to(np.asarray(amplitude, dtype=float), (len(y),))
    t_d = np.broadcast_to(np.asarray(t_d, dtype=float), (len(y),))
    out = np.full(len(y), np.nan)
    with np.errstate(all="ignore"):
        for row in np.flatnonzero(np.isfinite(t_d)):
            k = _event_index(t, t_d[row])
            out[row] = np.max(np.abs(y[row, k:] - amp[row])) / abs(amp[row])
    return out


def recovery_time(t: np.ndarray, y: np.ndarray, amplitude: np.ndarray, t_d: np.ndarray) -> np.ndarray:
    """Time from the event to the last exit from the ±2% band, s.

    Interpolated the same way as Part A's settling time. Never leaving the band
    gives the gap to the first sample at or after t_d. Inf if the response ends
    outside the band. NaN where t_d is NaN.
    """
    amp = np.broadcast_to(np.asarray(amplitude, dtype=float), (len(y),))
    t_d = np.broadcast_to(np.asarray(t_d, dtype=float), (len(y),))
    out = np.full(len(y), np.nan)
    with np.errstate(all="ignore"):
        for row in np.flatnonzero(np.isfinite(t_d)):
            k = _event_index(t, t_d[row])
            z = (y[row, k:] / amp[row])[None, :]
            t_exit, unsettled = _settling_time(t[k:], z)
            out[row] = np.inf if unsettled[0] or not np.all(np.isfinite(z)) else t_exit[0] - t_d[row]
    return out


def limit_cycle(t: np.ndarray, y: np.ndarray, amplitude: np.ndarray, dcfg: DetectorConfig) -> np.ndarray:
    """True where the last window holds a sustained oscillation above the ±2% band.

    Amplitude is half the peak-to-peak range. The oscillation must cross its
    window mean at least min_crossings times, the late half must exceed the band,
    and the late-half amplitude must be at least sustain_ratio of the early half.
    """
    amp = np.abs(np.broadcast_to(np.asarray(amplitude, dtype=float), (len(y),)))
    tail = t >= t[-1] - dcfg.limit_cycle_window_s - 1e-12
    w = y[:, tail]
    half = w.shape[1] // 2
    with np.errstate(all="ignore"):
        centered = w - w.mean(axis=1, keepdims=True)
        crossings = np.sum(np.diff(np.signbit(centered), axis=1), axis=1)
        early = 0.5 * np.ptp(w[:, :half], axis=1)
        late = 0.5 * np.ptp(w[:, half:], axis=1)
        out = (
            (crossings >= dcfg.limit_cycle_min_crossings)
            & (late > SETTLING_BAND * amp)
            & (late >= dcfg.limit_cycle_sustain_ratio * early)
        )
    return out & np.all(np.isfinite(w), axis=1)


def energy_growth(energy: np.ndarray, quiet: np.ndarray, dcfg: DetectorConfig) -> tuple[np.ndarray, np.ndarray]:
    """Largest energy rise inside any run of quiet samples, and whether it breaks tolerance.

    energy: (batch, n) J. quiet: (batch, n) True where no external input acts.
    The rise at sample j is E[j] minus the run minimum up to j, divided by
    max(run maximum up to j, energy_floor). Returns (flag (batch,), max ratio (batch,)).
    """
    energy = np.asarray(energy, dtype=float)
    quiet = np.asarray(quiet, dtype=bool)
    if energy.shape != quiet.shape:
        raise ValueError("energy and quiet must have the same shape")
    ratio = np.zeros(len(energy))
    for row in range(len(energy)):
        e, q = energy[row], quiet[row]
        if not np.all(np.isfinite(e[q])):
            ratio[row] = np.inf
            continue
        edges = np.flatnonzero(np.diff(np.concatenate(([0], q.astype(np.int8), [0]))))
        for start, stop in zip(edges[::2], edges[1::2]):
            run = e[start:stop]
            rise = run - np.minimum.accumulate(run)
            scale = np.maximum(np.maximum.accumulate(run), dcfg.energy_floor)
            ratio[row] = max(ratio[row], float(np.max(rise / scale)))
    return ratio > dcfg.energy_tolerance, ratio


def intervention_stats(proposed: np.ndarray, applied: np.ndarray) -> tuple[float, float]:
    """Fraction of decisions the projection changed, and the mean change size there.

    proposed, applied: (..., 3) physical gains, one row per decision. The size is
    the Euclidean norm of the natural-log gain difference; 0 when nothing changed.
    """
    proposed = np.asarray(proposed, dtype=float).reshape(-1, 3)
    applied = np.asarray(applied, dtype=float).reshape(-1, 3)
    if proposed.shape != applied.shape or len(proposed) == 0:
        raise ValueError("proposed and applied must have the same nonempty shape")
    changed = np.any(proposed != applied, axis=1)
    if not np.any(changed):
        return 0.0, 0.0
    size = np.linalg.norm(np.log(applied[changed]) - np.log(proposed[changed]), axis=1)
    return float(np.mean(changed)), float(np.mean(size))


def segment_stability(schedule: np.ndarray, J_profile: np.ndarray, cfg: Config) -> np.ndarray:
    """True where every (gain set, inertia) pair the episode used passes Part A's frozen check.

    schedule: (batch, n, 3) physical gains per sample. J_profile: (batch, n) kg·m².
    Pairs are deduplicated before the eigenvalue check.
    """
    schedule = np.asarray(schedule, dtype=float)
    J_profile = np.asarray(J_profile, dtype=float)
    if schedule.ndim != 3 or schedule.shape[2] != 3 or J_profile.shape != schedule.shape[:2]:
        raise ValueError("schedule must be (batch, n, 3) and J_profile (batch, n)")
    pairs = np.concatenate([schedule, J_profile[..., None]], axis=2)
    unique_rows, owners = [], []
    for row in range(len(pairs)):
        u = np.unique(pairs[row], axis=0)
        unique_rows.append(u)
        owners.append(np.full(len(u), row))
    flat = np.concatenate(unique_rows)
    owner = np.concatenate(owners)
    ok = is_stable(closed_loop_radii(cfg, flat[:, 3], flat[:, :3]), cfg)
    out = np.ones(len(pairs), dtype=bool)
    np.logical_and.at(out, owner, ok)
    return out


@dataclass(frozen=True)
class EpisodeOutcome:
    """Per-row pass and its parts. *_ok flags are False on diverged rows."""

    passed: np.ndarray
    diverged: np.ndarray
    unsettled: np.ndarray
    stable: np.ndarray
    rise_ok: np.ndarray
    settle_ok: np.ndarray
    overshoot_ok: np.ndarray
    e_ss_ok: np.ndarray
    peak_ok: np.ndarray        # True where there is no holding event
    recovery_ok: np.ndarray    # True where there is no holding event
    peak_deviation: np.ndarray  # fraction of |A|, NaN without a holding event
    recovery_time: np.ndarray   # s, NaN without a holding event, inf if never back


def episode_outcome(
    resp: StepResponse,
    specs: Specs,
    events: Sequence[DisturbanceEvent | None],
    reward_cfg: RewardConfig,
    dcfg: DisturbanceConfig,
    stable: np.ndarray,
    i_max: float,
) -> EpisodeOutcome:
    """Section 5.1 pass rule, one event (or None) per row.

    No event or an event during the move: Part A's envelope on the whole record.
    Holding: Part A's envelope on the record up to the event; after it, peak
    deviation <= hold_peak_fraction, back inside the band within T_s_max and
    staying, and final e_ss within the Part A limit. Divergence and unsettled
    are taken from the whole record first. stable comes from segment_stability.
    """
    t = resp.t
    batch = len(resp.y)
    if len(events) != batch:
        raise ValueError(f"need one event per row, got {len(events)} for {batch}")
    amp = np.asarray(specs.A, dtype=float).reshape(-1)
    whole = compute_metrics(t, resp.y, amp, resp.i_cmd, resp.i_applied, i_max)
    diverged = whole.diverged.copy()
    unsettled = whole.unsettled.copy()
    stable = np.asarray(stable, dtype=bool).reshape(-1)

    rise_ok = np.zeros(batch, dtype=bool)
    settle_ok = np.zeros(batch, dtype=bool)
    overshoot_ok = np.zeros(batch, dtype=bool)
    e_ss_ok = np.zeros(batch, dtype=bool)
    peak_ok = np.ones(batch, dtype=bool)
    recovery_ok = np.ones(batch, dtype=bool)
    peak = np.full(batch, np.nan)
    recovery = np.full(batch, np.nan)

    for row in np.flatnonzero(~diverged):
        event = events[row]
        one = _row_specs(specs, row)
        if event is None or event.timing == DURING_MOVE:
            m = _row_metrics(whole, row)
            v = violations(m, one, reward_cfg)[0]
            rise_ok[row], settle_ok[row], overshoot_ok[row], e_ss_ok[row] = (v == 0.0)
            continue
        if event.timing != HOLDING:
            raise ValueError(f"unknown timing {event.timing!r}")
        k = _event_index(t, event.t_d)
        pre = compute_metrics(
            t[: k + 1], resp.y[row:row + 1, : k + 1], amp[row:row + 1],
            resp.i_cmd[row:row + 1, : k + 1], resp.i_applied[row:row + 1, : k + 1], i_max,
        )
        # An unsettled pre-event record has t_s at its last sample, finite.
        v = violations(pre, one, reward_cfg)[0]
        rise_ok[row], settle_ok[row], overshoot_ok[row], pre_e_ok = (v == 0.0)
        settle_ok[row] &= not pre.unsettled[0]
        e_ss_ok[row] = pre_e_ok and whole.e_ss[row] <= one.e_ss_max[0]
        y_row = resp.y[row:row + 1]
        peak[row] = peak_deviation(t, y_row, amp[row:row + 1], np.array([event.t_d]))[0]
        recovery[row] = recovery_time(t, y_row, amp[row:row + 1], np.array([event.t_d]))[0]
        peak_ok[row] = peak[row] <= dcfg.hold_peak_fraction
        recovery_ok[row] = recovery[row] <= one.T_s_max[0]

    for flag in (rise_ok, settle_ok, overshoot_ok, e_ss_ok, peak_ok, recovery_ok):
        flag[diverged] = False
    settle_ok &= ~unsettled
    passed = (
        ~diverged & ~unsettled & stable
        & rise_ok & settle_ok & overshoot_ok & e_ss_ok & peak_ok & recovery_ok
    )
    return EpisodeOutcome(
        passed=passed, diverged=diverged, unsettled=unsettled, stable=stable,
        rise_ok=rise_ok, settle_ok=settle_ok, overshoot_ok=overshoot_ok, e_ss_ok=e_ss_ok,
        peak_ok=peak_ok, recovery_ok=recovery_ok, peak_deviation=peak, recovery_time=recovery,
    )


def _row_specs(specs: Specs, row: int) -> Specs:
    return Specs(**{name: np.asarray(getattr(specs, name)).reshape(-1)[row:row + 1] for name in Specs.__dataclass_fields__})


def _row_metrics(m: StepMetrics, row: int) -> StepMetrics:
    return StepMetrics(**{name: np.asarray(getattr(m, name))[row:row + 1] for name in StepMetrics.__dataclass_fields__})


# --- Section 5.4 cost and practicality metrics ------------------------------

_T = TypeVar("_T")


def decision_time_s(
    decide: Callable[[np.ndarray], np.ndarray],
    observation: np.ndarray,
    repeats: int,
) -> float:
    """Median wall time of one decision (policy plus projection), batch 1, CPU, in s.

    decide maps a (1, obs_dim) observation to (1, 3) gains. One untimed warm-up
    call runs first (JIT compilation, caches), then ``repeats`` timed calls.
    """
    observation = np.asarray(observation)
    if observation.ndim != 2 or observation.shape[0] != 1:
        raise ValueError(f"observation must have shape (1, obs_dim), got {observation.shape}")
    if int(repeats) < 1:
        raise ValueError(f"repeats must be at least 1, got {repeats}")
    out = np.asarray(decide(observation))
    if out.shape != (1, 3):
        raise ValueError(f"decide must return shape (1, 3), got {out.shape}")
    times = np.empty(int(repeats))
    for k in range(len(times)):
        start = time.perf_counter()
        decide(observation)
        times[k] = time.perf_counter() - start
    return float(np.median(times))


# One counter per active count_simulated_episodes call; nested calls stack.
_episode_counters: list[list[int]] = []


def _simulators() -> list[tuple[ModuleType, str]]:
    import gaingen.adaptive.sim as adaptive_sim
    import gaingen.sim as base_sim

    return [(base_sim, "simulate_step"), (adaptive_sim, "simulate_schedule")]


def _count_rows(n_rows: int) -> None:
    for counter in _episode_counters:
        counter[0] += n_rows


def _counting_step(original: Callable) -> Callable:
    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        resp = original(*args, **kwargs)
        _count_rows(len(resp.y))
        return resp

    return wrapper


def _counting_schedule(original: Callable) -> Callable:
    signature = inspect.signature(original)

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        resp, ctrl = original(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if bound.arguments["fresh"]:  # a continued chunk (fresh=False) is the same episode
            _count_rows(len(resp.y))
        return resp, ctrl

    return wrapper


def _install_counting() -> list[tuple[ModuleType, str, Callable]]:
    """Rebind every module-level name bound to a simulator to a counting wrapper.

    ``from gaingen.sim import simulate_step`` copies the function into the
    importing module, so patching the home module alone misses those callers.
    Every loaded module is scanned; modules imported later, and function-local
    imports, read the patched home attribute. Returns (module, name, wrapper)
    for each rebinding.
    """
    patched: list[tuple[ModuleType, str, Callable]] = []
    for home, name in _simulators():
        original = getattr(home, name)
        wrap = _counting_schedule if name == "simulate_schedule" else _counting_step
        wrapper = wrap(original)
        for module in list(sys.modules.values()):
            namespace = getattr(module, "__dict__", None)
            if not isinstance(namespace, dict):
                continue
            for attr, value in list(namespace.items()):
                if value is original:
                    setattr(module, attr, wrapper)
                    patched.append((module, attr, wrapper))
    return patched


def _restore_counting(patched: list[tuple[ModuleType, str, Callable]]) -> None:
    """Put the originals back, including in modules that imported a wrapper while counting."""
    wrappers = {id(wrapper) for _, _, wrapper in patched}
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        for attr, value in list(namespace.items()):
            if id(value) in wrappers:
                setattr(module, attr, value.__wrapped__)


def count_simulated_episodes(run: Callable[[], _T]) -> tuple[_T, int]:
    """Run ``run()`` and count the episodes it simulates.

    Counts batch rows returned by gaingen.sim.simulate_step and
    gaingen.adaptive.sim.simulate_schedule, under whatever name a module
    imported them, tuning and oracle calls included. A simulate_schedule call
    with fresh=False continues an episode already counted and adds nothing.
    Calls made through a reference held outside a module namespace (a
    functools.partial or a default argument created before the count starts)
    are not seen. Returns (run's result, episode count).
    """
    counter = [0]
    outermost = not _episode_counters
    patched = _install_counting() if outermost else []
    _episode_counters.append(counter)
    try:
        result = run()
    finally:
        _episode_counters.pop()  # synchronous stack; remove() would match an equal outer counter
        if outermost:
            _restore_counting(patched)
    return result, counter[0]


_GAIN_LABELS = ("K_p (A/rad)", "K_i (A/(rad·s))", "K_d (A·s/rad)")


def plot_gain_trajectories(
    t: np.ndarray,
    schedules: dict[str, np.ndarray],
    path: Path,
) -> Path:
    """Plot K_p, K_i, K_d against time for one case, one line per method.

    t: (n,) s. schedules: method name -> (n, 3) physical gains. Three stacked
    panels with log gain axes. Writes the figure to path (parent directories
    are created) and returns path.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.asarray(t, dtype=float)
    if t.ndim != 1:
        raise ValueError(f"t must be 1-D, got shape {t.shape}")
    if not schedules:
        raise ValueError("schedules must name at least one method")
    arrays = {name: np.asarray(g, dtype=float) for name, g in schedules.items()}
    for name, gains in arrays.items():
        if gains.shape != (len(t), 3):
            raise ValueError(f"schedule {name!r} must have shape ({len(t)}, 3), got {gains.shape}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(6.0, 6.0))
    try:
        for col, (ax, label) in enumerate(zip(axes, _GAIN_LABELS)):
            for name, gains in arrays.items():
                ax.plot(t, gains[:, col], label=name)
            ax.set_ylabel(label)
            if np.all(np.concatenate([g[:, col] for g in arrays.values()]) > 0.0):
                ax.set_yscale("log")
        axes[-1].set_xlabel("time since step (s)")
        axes[0].legend(loc="best")
        fig.tight_layout()
        fig.savefig(path)
    finally:
        plt.close(fig)
    return path
