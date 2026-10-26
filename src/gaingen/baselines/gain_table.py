"""B2 fixed gain table: log-spaced load bins, each tuned by the oracle for a reference spec.

Reference spec (Dami 2026-10-26): A and OS_max at the center of their ranges. The
center T_r_max is infeasible at the heaviest bin (current-limited), so T_r_max is
found by search_reference_rise_time: step T_r_max up from the center value by
step_ratio, with T_s_max = max(center T_s_max, settle_to_rise_ratio * T_r_max),
run the oracle at the lower edge, center, and upper edge of every bin, stop at the
first T_r_max where all pass, then go extra_steps looser for margin.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from gaingen.baselines.oracle import DEFAULT_BASELINES_PATH
from gaingen.config import Config, _get, _positive

# feasible(T_r_max s, T_s_max s, loads kg·m²) -> bool per load
FeasibilityFn = Callable[[float, float, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class GainTableConfig:
    n_bins: int
    T_r_start: float   # s
    T_s_center: float  # s
    OS_max: float
    A: float           # rad
    step_ratio: float
    extra_steps: int


@dataclass(frozen=True)
class SearchStep:
    T_r: float           # s
    T_s: float           # s
    passed: np.ndarray   # bool per load


@dataclass(frozen=True)
class ReferenceSearch:
    T_r: float                         # s, reference T_r_max
    T_s: float                         # s, reference T_s_max
    first_pass_T_r: float              # s
    binding_loads: tuple[float, ...]   # loads that first passed at first_pass_T_r
    loads: np.ndarray
    trace: tuple[SearchStep, ...]


def load_gain_table_config(path: str | Path = DEFAULT_BASELINES_PATH) -> GainTableConfig:
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping at top level")
    gt = _get(raw, "gain_table", "reference_spec")
    rs = _get(raw, "gain_table", "rise_search")
    if not isinstance(gt, dict) or not isinstance(rs, dict):
        raise ValueError("gain_table.reference_spec and gain_table.rise_search must be mappings")
    n_bins = _get(raw, "gain_table", "n_bins")
    extra = _get({"rise_search": rs}, "rise_search", "extra_steps")
    for name, v, minimum in (("n_bins", n_bins, 1), ("rise_search.extra_steps", extra, 0)):
        if not isinstance(v, int) or isinstance(v, bool) or v < minimum:
            raise ValueError(f"gain_table.{name} must be an integer >= {minimum}, got {v!r}")
    ratio = _positive({"rise_search": rs}, "rise_search", "step_ratio")
    if ratio <= 1.0:
        raise ValueError(f"gain_table.rise_search.step_ratio must be > 1, got {ratio}")
    ref = {"reference_spec": gt}
    return GainTableConfig(
        n_bins=n_bins,
        T_r_start=_positive(ref, "reference_spec", "T_r_max"),
        T_s_center=_positive(ref, "reference_spec", "T_s_max"),
        OS_max=_positive(ref, "reference_spec", "OS_max"),
        A=_positive(ref, "reference_spec", "A"),
        step_ratio=ratio,
        extra_steps=extra,
    )


def bin_loads(cfg: Config, n_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lower edges, geometric centers, upper edges (kg·m²) of log-spaced bins over the training range."""
    edges = np.geomspace(cfg.load.J_L_train_min, cfg.load.J_L_train_max, n_bins + 1)
    return edges[:-1], np.sqrt(edges[:-1] * edges[1:]), edges[1:]


def search_reference_rise_time(
    feasible: FeasibilityFn,
    loads: np.ndarray,
    T_r_start: float,
    T_s_center: float,
    settle_ratio: float,
    step_ratio: float,
    extra_steps: int,
    T_r_limit: float,
) -> ReferenceSearch:
    """Smallest T_r_max (s) on the grid T_r_start * step_ratio**k feasible at every load, plus margin."""
    loads = np.asarray(loads, dtype=float)
    T_s_of = lambda T_r: max(T_s_center, settle_ratio * T_r)
    trace: list[SearchStep] = []
    k = 0
    while True:
        T_r = T_r_start * step_ratio**k
        if T_r > T_r_limit * (1 + 1e-12):
            raise RuntimeError(f"no T_r_max up to the limit {T_r_limit} s is feasible at every load")
        passed = np.asarray(feasible(T_r, T_s_of(T_r), loads), dtype=bool)
        trace.append(SearchStep(T_r=T_r, T_s=T_s_of(T_r), passed=passed))
        if passed.all():
            break
        k += 1
    T_ref = T_r_start * step_ratio ** (k + extra_steps)
    if T_ref > T_r_limit * (1 + 1e-12):
        raise RuntimeError(f"margin step {T_ref:.4g} s exceeds the T_r_max limit {T_r_limit} s")
    prev = trace[-2].passed if len(trace) > 1 else np.zeros(len(loads), dtype=bool)
    binding = tuple(float(j) for j in loads[~prev])
    return ReferenceSearch(T_r=T_ref, T_s=T_s_of(T_ref), first_pass_T_r=trace[-1].T_r,
                           binding_loads=binding, loads=loads, trace=tuple(trace))
