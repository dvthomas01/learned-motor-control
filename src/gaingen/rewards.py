"""Rewards: the spec-envelope reward (pass/fail, graded) and the hand-shaped baseline B3.

Spec-envelope reward. With normalized violations
    v_r  = max(0, (t_r - T_r_max) / T_r_max)
    v_s  = max(0, (t_s - T_s_max) / T_s_max)
    v_os = max(0, (OS - OS_max) / max(OS_max, os_floor))
    v_ss = max(0, (e_ss - e_ss_max) / e_ss_max)
pass/fail is 1[all v = 0] and graded is 1[pass] - sum_i w_i min(v_i, v_cap).
Diverged, unsettled, or frictionless-linear-unstable runs get r_fail = (floor of
the active variant) - 1, so they score strictly below every settled stable run.
The flags are checked first and violations are computed only for the other rows,
so no arithmetic ever touches an inf. Unstable is a hard failure: no graded
stability term.

No other shaping terms. sat_frac, effort, and i_peak never enter any reward.

Hand-shaped B3, spec-normalized but deliberately not the envelope:
    r = -(w_iae IAE / (|A| T_r_max) + w_os OS / max(OS_max, os_floor) + w_ts t_s / T_s_max)
IAE is dense and not a spec, and there is no hinge, so it keeps rewarding
improvement past the target. Diverged or unstable runs get the fixed penalty.
That fixed penalty is kept for the recorded B3 runs. It sits above many
stable-but-poor responses, so those runs are not the headline comparison.

B3-fixed caps each of four dense terms at term_cap and adds steady-state error.
Diverged, unsettled, or unstable runs get -(4 * term_cap) - 1, which is below
every settled stable run. There is still no hinge.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from gaingen.config import _get, _number, _positive
from gaingen.metrics import StepMetrics
from gaingen.specs import SpecConfig, Specs

VARIANTS = ("pass_fail", "graded")
VIOLATION_NAMES = ("rise", "settle", "overshoot", "steady_state")


@dataclass(frozen=True)
class HandShapedParams:
    w_iae: float
    w_os: float
    w_ts: float
    diverged_penalty: float


@dataclass(frozen=True)
class HandShapedFixedParams:
    """B3-fixed weights. term_cap is dimensionless and applies after weighting."""

    w_iae: float
    w_os: float
    w_ts: float
    w_ss: float
    term_cap: float


@dataclass(frozen=True)
class RewardConfig:
    variant: str              # "pass_fail" or "graded"
    weights: np.ndarray       # (4,) graded weights, order VIOLATION_NAMES
    v_cap: float
    os_floor: float           # overshoot denominator floor, from specs.yaml
    hand_shaped: HandShapedParams
    hand_shaped_fixed: HandShapedFixedParams


def load_reward_config(path: str | Path, spec_cfg: SpecConfig) -> RewardConfig:
    """Read rewards.yaml. The overshoot floor is taken from the spec config."""
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping at top level")
    variant = _get(raw, "spec_envelope", "variant")
    if variant not in VARIANTS:
        raise ValueError(f"spec_envelope.variant must be one of {VARIANTS}, got {variant!r}")
    w_block = _get(raw, "spec_envelope", "weights")
    if not isinstance(w_block, dict):
        raise ValueError("spec_envelope.weights must be a mapping")
    weights = []
    for name in VIOLATION_NAMES:
        w = _number({"weights": w_block}, "weights", name)
        if w < 0:
            raise ValueError(f"spec_envelope.weights.{name} must be non-negative, got {w}")
        weights.append(w)
    hs = HandShapedParams(
        w_iae=_positive(raw, "hand_shaped", "w_iae"),
        w_os=_positive(raw, "hand_shaped", "w_os"),
        w_ts=_positive(raw, "hand_shaped", "w_ts"),
        diverged_penalty=_number(raw, "hand_shaped", "diverged_penalty"),
    )
    fixed = HandShapedFixedParams(
        w_iae=_positive(raw, "hand_shaped_fixed", "w_iae"),
        w_os=_positive(raw, "hand_shaped_fixed", "w_os"),
        w_ts=_positive(raw, "hand_shaped_fixed", "w_ts"),
        w_ss=_positive(raw, "hand_shaped_fixed", "w_ss"),
        term_cap=_positive(raw, "hand_shaped_fixed", "term_cap"),
    )
    return RewardConfig(
        variant=variant,
        weights=np.array(weights),
        v_cap=_positive(raw, "spec_envelope", "v_cap"),
        os_floor=spec_cfg.ranges.OS_max_lo,
        hand_shaped=hs,
        hand_shaped_fixed=fixed,
    )


def reward_floor(cfg: RewardConfig) -> float:
    """Lowest reward a settled, non-diverged run can get under the active variant."""
    if cfg.variant == "pass_fail":
        return 0.0
    return -float(np.sum(cfg.weights)) * cfg.v_cap


def r_fail(cfg: RewardConfig) -> float:
    """Reward for diverged or unsettled runs: one below the active variant's floor."""
    return reward_floor(cfg) - 1.0


def _stable_mask(n: int, stable: np.ndarray | None) -> np.ndarray:
    if stable is None:
        return np.ones(n, dtype=bool)
    s = np.asarray(stable, dtype=bool)
    if s.shape != (n,):
        raise ValueError(f"stable must have shape ({n},), got {s.shape}")
    return s


def failed(m: StepMetrics, stable: np.ndarray | None = None) -> np.ndarray:
    """Diverged, unsettled, or frictionless-linear-unstable: the rows that get r_fail."""
    return m.diverged | m.unsettled | ~_stable_mask(len(m.t_r), stable)


def violations(m: StepMetrics, specs: Specs, cfg: RewardConfig) -> np.ndarray:
    """Normalized violations (batch, 4), order VIOLATION_NAMES. Only call on non-failed rows."""
    v = np.column_stack([
        (m.t_r - specs.T_r_max) / specs.T_r_max,
        (m.t_s - specs.T_s_max) / specs.T_s_max,
        (m.overshoot - specs.OS_max) / np.maximum(specs.OS_max, cfg.os_floor),
        (m.e_ss - specs.e_ss_max) / specs.e_ss_max,
    ])
    if np.any(np.isnan(v)):
        raise ValueError("NaN in metrics of a settled run; metrics must be finite unless flagged")
    return np.maximum(0.0, v)


def passes(m: StepMetrics, specs: Specs, cfg: RewardConfig, stable: np.ndarray | None = None) -> np.ndarray:
    """True where the run is settled, not diverged, linearly stable, and meets every spec."""
    ok = ~failed(m, stable)
    out = np.zeros(len(ok), dtype=bool)
    if np.any(ok):
        out[ok] = np.all(violations(_rows(m, ok), _rows(specs, ok), cfg) == 0.0, axis=1)
    return out


def spec_reward(m: StepMetrics, specs: Specs, cfg: RewardConfig, stable: np.ndarray | None = None) -> np.ndarray:
    """Spec-envelope reward, shape (batch,). Unstable rows get r_fail, same as diverged/unsettled."""
    ok = ~failed(m, stable)
    r = np.full(len(ok), r_fail(cfg))
    if np.any(ok):
        v = violations(_rows(m, ok), _rows(specs, ok), cfg)
        passed = np.all(v == 0.0, axis=1).astype(float)
        if cfg.variant == "pass_fail":
            r[ok] = passed
        else:
            r[ok] = passed - np.minimum(v, cfg.v_cap) @ cfg.weights
    return r


def iae(t: np.ndarray, y: np.ndarray, amplitude: float | np.ndarray) -> np.ndarray:
    """Integrated absolute error, rad·s, trapezoidal over t. y: (batch, n)."""
    amp = np.broadcast_to(np.asarray(amplitude, dtype=float), (len(y),))
    return np.trapezoid(np.abs(y - amp[:, None]), t, axis=1)


def hand_shaped_reward(
    t: np.ndarray, y: np.ndarray, m: StepMetrics, specs: Specs, cfg: RewardConfig,
    stable: np.ndarray | None = None,
) -> np.ndarray:
    """B3 reward, shape (batch,). Diverged or unstable rows get the fixed penalty."""
    hs = cfg.hand_shaped
    ok = ~m.diverged & _stable_mask(len(m.t_r), stable)
    r = np.full(len(ok), hs.diverged_penalty)
    if np.any(ok):
        s, mm = _rows(specs, ok), _rows(m, ok)
        A = np.abs(s.A)
        r[ok] = -(
            hs.w_iae * iae(t, y[ok], s.A) / (A * s.T_r_max)
            + hs.w_os * mm.overshoot / np.maximum(s.OS_max, cfg.os_floor)
            + hs.w_ts * mm.t_s / s.T_s_max
        )
    return r


def hand_shaped_fixed_fail(cfg: RewardConfig) -> float:
    """Reward for a diverged, unsettled, or unstable B3-fixed run.

    One below the worst settled stable reward. Each of the four capped terms
    is at most term_cap, so that worst reward is -4 * term_cap.
    """
    return -(4.0 * cfg.hand_shaped_fixed.term_cap) - 1.0


def hand_shaped_fixed_reward(
    t: np.ndarray, y: np.ndarray, m: StepMetrics, specs: Specs, cfg: RewardConfig,
    stable: np.ndarray | None = None,
) -> np.ndarray:
    """B3-fixed reward, shape (batch,). Dense, capped, no hinge at the spec.

    Failed rows are scored first and do not enter the term arithmetic.
    """
    hs = cfg.hand_shaped_fixed
    ok = ~failed(m, stable)
    r = np.full(len(m.t_r), hand_shaped_fixed_fail(cfg))
    if np.any(ok):
        s, mm = _rows(specs, ok), _rows(m, ok)
        A = np.abs(s.A)
        terms = np.column_stack([
            hs.w_iae * iae(t, y[ok], s.A) / (A * s.T_r_max),
            hs.w_os * mm.overshoot / np.maximum(s.OS_max, cfg.os_floor),
            hs.w_ts * mm.t_s / s.T_s_max,
            hs.w_ss * mm.e_ss / s.e_ss_max,
        ])
        r[ok] = -np.minimum(terms, hs.term_cap).sum(axis=1)
    return r


def _rows(obj, mask: np.ndarray):
    """Same dataclass with every array field restricted to rows where mask is True."""
    return type(obj)(**{k: v[mask] for k, v in vars(obj).items()})
