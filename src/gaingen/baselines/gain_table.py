"""B2 fixed gain table: log-spaced load bins, each tuned by the oracle for a reference spec.

Reference spec (Dami 2026-10-26): A and OS_max at the center of their ranges. The
center T_r_max is infeasible at the heaviest bin (current-limited), so T_r_max is
found by search_reference_rise_time: step T_r_max up from the center value by
step_ratio, with T_s_max = max(center T_s_max, settle_to_rise_ratio * T_r_max),
run the oracle at each bin's training-region tuning loads, stop at the
first T_r_max where all pass, then go extra_steps looser for margin.

Tuning loads stay in the training region: default lo/center/hi. If a bin
overlaps a held-out load interval, the geometric center is replaced by the
two interval endpoints (Dami 2026-10-27). B5 oracle labels later use the
same training-region rule.

When load torque is on, each bin is scored by the worst case over those loads
crossed with torque fractions {-fraction_max, 0, +fraction_max} times rated
output torque (N·m, output side). When it is off, there is no torque grid and
the load list is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from gaingen.baselines.oracle import DEFAULT_BASELINES_PATH, OracleBudget, OracleResult, tune
from gaingen.config import Config, _get, _positive
from gaingen.rewards import RewardConfig
from gaingen.splits import SplitConfig, in_heldout_loads, load_split_config
from gaingen.specs import SpecConfig, Specs

# feasible(T_r_max s, T_s_max s, loads kg·m²) -> bool per load
FeasibilityFn = Callable[[float, float, np.ndarray], np.ndarray]
# Order of the B2 torque grid, as fractions of rated output torque.
B2_TORQUE_FRACTION_SIGNS = (-1.0, 0.0, 1.0)


@dataclass(frozen=True)
class GainTableConfig:
    n_bins: int
    n_bins_candidates: tuple[int, ...]  # try in this order if any bin fails (decided in advance)
    T_r_start: float   # s
    T_s_center: float  # s
    OS_max: float
    A: float           # rad
    step_ratio: float
    extra_steps: int
    check_reference_loads: int
    check_near_cases: int
    check_near_factor: float
    n_torque_bins_candidates: tuple[int, ...]  # try in this order; smallest that qualifies, else the last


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
    cands = _get(raw, "gain_table", "n_bins_candidates")
    if not isinstance(cands, list) or not cands:
        raise ValueError("gain_table.n_bins_candidates must be a non-empty list of positive integers")
    n_bins_candidates = tuple(int(x) for x in cands)
    if any(c < 1 for c in n_bins_candidates) or len(set(n_bins_candidates)) != len(n_bins_candidates):
        raise ValueError(f"gain_table.n_bins_candidates must be distinct positive integers, got {cands!r}")
    if n_bins not in n_bins_candidates:
        raise ValueError(f"gain_table.n_bins ({n_bins}) must be in n_bins_candidates {n_bins_candidates}")
    torque_cands = _get(raw, "gain_table", "n_torque_bins_candidates")
    if not isinstance(torque_cands, list) or not torque_cands:
        raise ValueError("gain_table.n_torque_bins_candidates must be a non-empty list of positive integers")
    n_torque_bins_candidates = tuple(int(x) for x in torque_cands)
    if any(c < 1 for c in n_torque_bins_candidates) or len(set(n_torque_bins_candidates)) != len(n_torque_bins_candidates):
        raise ValueError(
            f"gain_table.n_torque_bins_candidates must be distinct positive integers, got {torque_cands!r}"
        )
    ratio = _positive({"rise_search": rs}, "rise_search", "step_ratio")
    if ratio <= 1.0:
        raise ValueError(f"gain_table.rise_search.step_ratio must be > 1, got {ratio}")
    ref = {"reference_spec": gt}
    chk = _get(raw, "gain_table", "check")
    if not isinstance(chk, dict):
        raise ValueError("gain_table.check must be a mapping")
    counts = {}
    for key in ("reference_loads", "near_cases"):
        v = _get({"check": chk}, "check", key)
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise ValueError(f"gain_table.check.{key} must be a positive integer, got {v!r}")
        counts[key] = v
    near_factor = _positive({"check": chk}, "check", "near_factor")
    if near_factor <= 1.0:
        raise ValueError(f"gain_table.check.near_factor must be > 1, got {near_factor}")
    return GainTableConfig(
        n_bins=n_bins,
        n_bins_candidates=n_bins_candidates,
        T_r_start=_positive(ref, "reference_spec", "T_r_max"),
        T_s_center=_positive(ref, "reference_spec", "T_s_max"),
        OS_max=_positive(ref, "reference_spec", "OS_max"),
        A=_positive(ref, "reference_spec", "A"),
        step_ratio=ratio,
        extra_steps=extra,
        check_reference_loads=counts["reference_loads"],
        check_near_cases=counts["near_cases"],
        check_near_factor=near_factor,
        n_torque_bins_candidates=n_torque_bins_candidates,
    )


@dataclass(frozen=True)
class GainTable:
    """Gains per load bin. Bin b covers [edges[b], edges[b+1]); loads outside use the nearest bin."""

    edges: np.ndarray  # (n_bins + 1,) kg·m², increasing
    gains: np.ndarray  # (n_bins, 3) physical (K_p, K_i, K_d)

    def __post_init__(self):
        e, g = np.asarray(self.edges, dtype=float), np.asarray(self.gains, dtype=float)
        if e.ndim != 1 or g.shape != (len(e) - 1, 3) or len(e) < 2:
            raise ValueError(f"need edges (n+1,) and gains (n, 3), got {e.shape} and {g.shape}")
        if np.any(np.diff(e) <= 0) or e[0] <= 0:
            raise ValueError("edges must be positive and strictly increasing")
        object.__setattr__(self, "edges", e)
        object.__setattr__(self, "gains", g)

    def bin_index(self, J_L: np.ndarray) -> np.ndarray:
        J_L = np.asarray(J_L, dtype=float)
        if not np.all(np.isfinite(J_L)) or np.any(J_L <= 0):
            raise ValueError("J_L must be finite and positive")
        return np.clip(np.searchsorted(self.edges, J_L, side="right") - 1, 0, len(self.gains) - 1)

    def lookup(self, J_L: np.ndarray) -> np.ndarray:
        """Gains (batch, 3) for loads J_L (batch,) kg·m². B2 sees the load estimate, never the spec."""
        return self.gains[self.bin_index(J_L)]

    def save(self, path: str | Path, meta: dict | None = None) -> None:
        Path(path).write_text(yaml.safe_dump({
            **(meta or {}), "edges": self.edges.tolist(), "gains": self.gains.tolist(),
        }, sort_keys=False))

    @classmethod
    def load(cls, path: str | Path) -> "GainTable":
        raw = yaml.safe_load(Path(path).read_text())
        return cls(edges=np.array(raw["edges"]), gains=np.array(raw["gains"]))


def build_table(
    cfg: Config,
    spec_cfg: SpecConfig,
    rcfg: RewardConfig,
    m_cap: float,
    budget: OracleBudget,
    reference: Specs,
    n_bins: int,
    rng: np.random.Generator,
    split: SplitConfig | None = None,
) -> tuple[GainTable, list[OracleResult]]:
    """Tune each bin with the oracle, scored by its worst training-region load.

    When load torque is on, that worst case crosses the torque grid. When it is
    off, the loads and the random-number stream match the load-only search.
    """
    split = split if split is not None else load_split_config()
    lo, _, hi = bin_loads(cfg, n_bins)
    results = []
    for pts in bin_tuning_loads(cfg, n_bins, split):
        loads_i, tau_i = expand_load_torque_cases(cfg, pts)
        results.append(tune(
            reference, loads_i, cfg, spec_cfg, rcfg, m_cap, budget, rng, tau_ext=tau_i,
        ))
    table = GainTable(edges=np.append(lo, hi[-1]), gains=np.array([r.gains for r in results]))
    return table, results


def bin_loads(cfg: Config, n_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lower edges, geometric centers, upper edges (kg·m²) of log-spaced bins over the training range."""
    edges = np.geomspace(cfg.load.J_L_train_min, cfg.load.J_L_train_max, n_bins + 1)
    return edges[:-1], np.sqrt(edges[:-1] * edges[1:]), edges[1:]


def _bin_overlaps_interval(lo: float, hi: float, hlo: float, hhi: float) -> bool:
    return lo <= hhi and hlo <= hi


def b2_torque_grid(cfg: Config) -> np.ndarray | None:
    """B2 torque grid, N·m on the output side, or None when load torque is off.

    Fractions are {-fraction_max, 0, +fraction_max} times rated output torque.
    """
    lt = getattr(cfg, "load_torque", None)
    if lt is None:
        return None
    from gaingen.env import rated_output_torque
    signs = np.asarray(B2_TORQUE_FRACTION_SIGNS, dtype=float)
    return signs * float(lt.fraction_max) * rated_output_torque(cfg)


def expand_load_torque_cases(cfg: Config, loads: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Repeat each tuning load across the torque grid.

    Feature off: the same loads (kg·m²) and tau_ext None.
    Feature on: each load repeated once per grid torque, and tau_ext (N·m,
    output side) aligned with that repeated load array.
    """
    loads = np.asarray(loads, dtype=float)
    grid = b2_torque_grid(cfg)
    if grid is None:
        return loads, None
    return np.repeat(loads, len(grid)), np.tile(grid, len(loads))


def bin_tuning_loads(cfg: Config, n_bins: int, split: SplitConfig) -> list[np.ndarray]:
    """Per-bin oracle loads (kg·m²) in the training region.

    Default: lower edge, geometric center, upper edge. If the bin overlaps a
    held-out interval, drop the center and add both interval endpoints.
    """
    lo, center, hi = bin_loads(cfg, n_bins)
    out: list[np.ndarray] = []
    for b in range(n_bins):
        pts = [lo[b], hi[b]]
        overlapped = False
        for hlo, hhi in split.heldout_loads:
            if _bin_overlaps_interval(lo[b], hi[b], hlo, hhi):
                pts.extend([hlo, hhi])
                overlapped = True
        if not overlapped:
            pts.append(center[b])
        out.append(np.unique(np.asarray(pts, dtype=float)))
    return out


def search_loads(cfg: Config, n_bins: int, split: SplitConfig) -> np.ndarray:
    """Unique training-region loads for the B2 reference-spec search."""
    return np.unique(np.concatenate(bin_tuning_loads(cfg, n_bins, split)))


def training_load_grid(cfg: Config, split: SplitConfig, n: int) -> np.ndarray:
    """n increasing log-spaced loads on the training range with held-out intervals removed."""
    if n < 1:
        raise ValueError(f"n must be positive, got {n}")
    k = 8 * n
    while k <= 1_000_000:
        dense = np.geomspace(cfg.load.J_L_train_min, cfg.load.J_L_train_max, k)
        keep = dense[~in_heldout_loads(dense, split)]
        if len(keep) >= n:
            idx = np.linspace(0, len(keep) - 1, n).round().astype(int)
            grid = np.unique(keep[idx])
            if len(grid) == n:
                return grid
        k *= 2
    raise RuntimeError(f"could not place {n} training-region loads")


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


@dataclass(frozen=True)
class ExclusionSearch:
    """Reference rise time when points the oracle never meets are left out.

    ``excluded`` is aligned with ``loads``. ``T_r`` is seconds. When every
    point is excluded, ``T_r`` is the loosest on-grid value and ``first_pass_T_r``
    is NaN. ``margin_clipped`` is true when the extra margin step would have
    passed ``T_r_limit``.
    """

    T_r: float
    T_s: float
    first_pass_T_r: float
    loads: np.ndarray
    trace: tuple[SearchStep, ...]
    excluded: np.ndarray
    margin_clipped: bool


def torque_fraction_edges(n_bins: int, fraction_max: float) -> np.ndarray:
    """Uniform bin edges on [-fraction_max, fraction_max]. Shape (n_bins + 1,)."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be positive, got {n_bins}")
    if not np.isfinite(fraction_max) or fraction_max <= 0:
        raise ValueError(f"fraction_max must be positive and finite, got {fraction_max}")
    return np.linspace(-float(fraction_max), float(fraction_max), n_bins + 1)


def cell_torque_fractions(edges: np.ndarray) -> list[np.ndarray]:
    """Lower edge, center, and upper edge of each torque bin, as fractions of rated torque."""
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("torque edges must be strictly increasing")
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        out.append(np.array([lo, 0.5 * (lo + hi), hi], dtype=float))
    return out


def choose_torque_bin_count(passed_by_count: dict[int, bool], candidates: tuple[int, ...] = (3, 5, 7)) -> tuple[int, bool]:
    """Smallest candidate whose cells all qualify. Otherwise the last candidate and False.

    ``passed_by_count[n]`` is true when every cell at that torque-bin count passes
    all of its oracle-feasible tuning points. A cell with no such points does not
    fail the count. Declared before the search: candidates are (3, 5, 7).
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")
    for n in candidates:
        if n not in passed_by_count:
            raise KeyError(f"passed_by_count is missing torque-bin count {n}")
        if passed_by_count[n]:
            return int(n), True
    return int(candidates[-1]), False


@dataclass(frozen=True)
class GainSchedule:
    """Gains indexed by inertia bin and load-torque-fraction bin.

    ``torque_edges`` are fractions of rated output torque, shape (n_t + 1,).
    ``gains`` is (n_inertia, n_torque, 3). Lookup uses J_L (kg·m²) and tau_hat
    (N·m, output side). Values outside either edge range use the nearest cell.
    An interior edge belongs to the higher bin.
    """

    inertia_edges: np.ndarray
    torque_edges: np.ndarray
    gains: np.ndarray

    def __post_init__(self):
        ie = np.asarray(self.inertia_edges, dtype=float)
        te = np.asarray(self.torque_edges, dtype=float)
        g = np.asarray(self.gains, dtype=float)
        if ie.ndim != 1 or te.ndim != 1 or g.shape != (len(ie) - 1, len(te) - 1, 3):
            raise ValueError(
                f"need inertia edges (n+1,), torque edges (m+1,), gains (n, m, 3), got {ie.shape}, {te.shape}, {g.shape}"
            )
        if len(ie) < 2 or len(te) < 2 or np.any(np.diff(ie) <= 0) or ie[0] <= 0 or np.any(np.diff(te) <= 0):
            raise ValueError("inertia edges must be positive and strictly increasing; torque edges must be strictly increasing")
        object.__setattr__(self, "inertia_edges", ie)
        object.__setattr__(self, "torque_edges", te)
        object.__setattr__(self, "gains", g)

    def _index(self, values: np.ndarray, edges: np.ndarray) -> np.ndarray:
        return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)

    def lookup(self, J_L: np.ndarray, tau_hat: np.ndarray, rated: float) -> np.ndarray:
        """Gains (batch, 3) from the load estimate and the load-torque estimate.

        ``rated`` is N·m. ``tau_hat / rated`` is the fraction used for the torque bin.
        """
        J_L = np.asarray(J_L, dtype=float)
        tau_hat = np.asarray(tau_hat, dtype=float)
        if J_L.shape != tau_hat.shape:
            raise ValueError(f"J_L and tau_hat must have the same shape, got {J_L.shape} and {tau_hat.shape}")
        if not np.all(np.isfinite(J_L)) or np.any(J_L <= 0):
            raise ValueError("J_L must be finite and positive")
        if not np.all(np.isfinite(tau_hat)):
            raise ValueError("tau_hat must be finite")
        if not np.isfinite(rated) or rated <= 0:
            raise ValueError(f"rated output torque must be positive and finite, got {rated}")
        i = self._index(J_L, self.inertia_edges)
        j = self._index(tau_hat / float(rated), self.torque_edges)
        return self.gains[i, j]

    def save(self, path: str | Path, meta: dict | None = None) -> None:
        Path(path).write_text(yaml.safe_dump({
            **(meta or {}),
            "inertia_edges": self.inertia_edges.tolist(),
            "torque_edges": self.torque_edges.tolist(),
            "gains": self.gains.tolist(),
        }, sort_keys=False))

    @classmethod
    def load(cls, path: str | Path) -> "GainSchedule":
        raw = yaml.safe_load(Path(path).read_text())
        return cls(
            inertia_edges=np.array(raw["inertia_edges"]),
            torque_edges=np.array(raw["torque_edges"]),
            gains=np.array(raw["gains"]),
        )


def search_reference_excluding(
    feasible: FeasibilityFn,
    loads: np.ndarray,
    T_r_start: float,
    T_s_center: float,
    settle_ratio: float,
    step_ratio: float,
    extra_steps: int,
    T_r_limit: float,
) -> ExclusionSearch:
    """Rise-time search that drops points the oracle never meets.

    Same grid as ``search_reference_rise_time``. A point counts only if it
    passes on some on-grid spec at or below ``T_r_limit``. The reference is
    the first such spec where every counted point has passed, plus
    ``extra_steps``, clipped to the last on-grid value when the margin step
    would pass the limit. Points that never pass are ``excluded``. When every
    point is excluded, the reference is the loosest on-grid spec.
    """
    loads = np.asarray(loads, dtype=float)
    T_s_of = lambda T_r: max(T_s_center, settle_ratio * T_r)
    trace: list[SearchStep] = []
    ever = np.zeros(len(loads), dtype=bool)
    k = 0
    while True:
        T_r = T_r_start * step_ratio**k
        if T_r > T_r_limit * (1 + 1e-12):
            break
        passed = np.asarray(feasible(T_r, T_s_of(T_r), loads), dtype=bool)
        if passed.shape != loads.shape:
            raise ValueError(f"feasible() must return shape {loads.shape}, got {passed.shape}")
        trace.append(SearchStep(T_r=T_r, T_s=T_s_of(T_r), passed=passed))
        ever |= passed
        if passed.all():
            break
        k += 1
    if not trace:
        raise RuntimeError(f"no rise-time step at or below the limit {T_r_limit} s")
    excluded = ~ever
    if bool(excluded.all()):
        last = trace[-1]
        return ExclusionSearch(
            T_r=last.T_r, T_s=last.T_s, first_pass_T_r=float("nan"), loads=loads,
            trace=tuple(trace), excluded=excluded, margin_clipped=False,
        )
    cumulative = np.zeros(len(loads), dtype=bool)
    first_i = None
    for i, step in enumerate(trace):
        cumulative |= step.passed
        if np.all(cumulative[~excluded]):
            first_i = i
            break
    if first_i is None:
        raise RuntimeError("counted points never pass together")
    T_ref = T_r_start * step_ratio ** (first_i + extra_steps)
    clipped = False
    if T_ref > T_r_limit * (1 + 1e-12):
        T_ref = trace[-1].T_r
        clipped = True
    return ExclusionSearch(
        T_r=float(T_ref), T_s=T_s_of(float(T_ref)), first_pass_T_r=trace[first_i].T_r,
        loads=loads, trace=tuple(trace), excluded=excluded, margin_clipped=clipped,
    )
