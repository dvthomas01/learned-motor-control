"""Fixed seeded evaluation splits. Training sampling excludes held-out load
intervals and the held-out spec box. oracle_feasible tags are sidecar CSVs,
not written into the npz files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from gaingen.config import Config, _get
from gaingen.specs import SpecConfig, Specs, sample_specs

DEFAULT_EVAL_PATH = Path(__file__).resolve().parents[2] / "configs" / "eval.yaml"
DEFAULT_SPLITS_DIR = Path(__file__).resolve().parents[2] / "experiments" / "splits"
SPEC_KEYS = ("T_r_max", "T_s_max", "OS_max", "A")
# Mixes with the split seed so tau_ext does not replay the load or spec stream.
TAU_SPLIT_SALT = 0x7AE7


@dataclass(frozen=True)
class SplitConfig:
    seeds: dict[str, int]
    n: dict[str, int]
    heldout_loads: tuple[tuple[float, float], ...]  # closed intervals, kg·m²
    extra_lo: tuple[float, float]  # [lo, hi) kg·m²
    extra_hi: tuple[float, float]  # (lo, hi] kg·m²
    spec_T_r: tuple[float, float]  # s, closed
    spec_OS: tuple[float, float]   # closed


def load_split_config(path: str | Path = DEFAULT_EVAL_PATH) -> SplitConfig:
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    seeds = _get(raw, "splits", "seeds")
    counts = _get(raw, "splits", "n")
    required = ("validation", "test_id", "heldout_interior", "extrapolation_lo",
                "extrapolation_hi", "heldout_specs")
    if not isinstance(seeds, dict) or not isinstance(counts, dict):
        raise ValueError("splits.seeds and splits.n must be mappings")
    missing = [k for k in required if k not in seeds or k not in counts]
    if missing:
        raise ValueError(f"splits.seeds and splits.n missing keys {missing}")
    loads = _get(raw, "splits", "heldout_loads")
    if not isinstance(loads, list) or not loads:
        raise ValueError("splits.heldout_loads must be a non-empty list of [lo, hi]")
    intervals = []
    for pair in loads:
        if not (isinstance(pair, list) and len(pair) == 2):
            raise ValueError(f"heldout_loads entries must be [lo, hi], got {pair!r}")
        lo, hi = float(pair[0]), float(pair[1])
        if not 0 < lo < hi:
            raise ValueError(f"heldout load interval must have 0 < lo < hi, got {lo}, {hi}")
        intervals.append((lo, hi))
    extra = _get(raw, "splits", "extrapolation")
    box = _get(raw, "splits", "heldout_spec_box")
    return SplitConfig(
        seeds={k: int(v) for k, v in seeds.items()},
        n={k: int(v) for k, v in counts.items()},
        heldout_loads=tuple(intervals),
        extra_lo=_pair(extra, "lo"),
        extra_hi=_pair(extra, "hi"),
        spec_T_r=_pair(box, "T_r_max"),
        spec_OS=_pair(box, "OS_max"),
    )


def _pair(block: dict, key: str) -> tuple[float, float]:
    v = block[key]
    if not (isinstance(v, list) and len(v) == 2 and 0 < float(v[0]) < float(v[1])):
        raise ValueError(f"{key} must be [lo, hi] with 0 < lo < hi, got {v!r}")
    return float(v[0]), float(v[1])


def in_heldout_loads(J_L: np.ndarray, cfg: SplitConfig) -> np.ndarray:
    J_L = np.asarray(J_L, dtype=float)
    out = np.zeros(len(J_L), dtype=bool)
    for lo, hi in cfg.heldout_loads:
        out |= (J_L >= lo) & (J_L <= hi)
    return out


def in_heldout_load_interior(J_L: np.ndarray, cfg: SplitConfig) -> np.ndarray:
    """Strictly inside a held-out interval. Endpoints are allowed as B2 tuning loads."""
    J_L = np.asarray(J_L, dtype=float)
    out = np.zeros(len(J_L), dtype=bool)
    for lo, hi in cfg.heldout_loads:
        out |= (J_L > lo) & (J_L < hi)
    return out


def in_extrapolation(J_L: np.ndarray, cfg: SplitConfig) -> np.ndarray:
    """True on [extra_lo[0], extra_lo[1]) or (extra_hi[0], extra_hi[1]]."""
    J_L = np.asarray(J_L, dtype=float)
    lo0, hi0 = cfg.extra_lo
    lo1, hi1 = cfg.extra_hi
    return ((J_L >= lo0) & (J_L < hi0)) | ((J_L > lo1) & (J_L <= hi1))


def in_heldout_spec_box(T_r: np.ndarray, OS: np.ndarray, cfg: SplitConfig) -> np.ndarray:
    return (
        (T_r >= cfg.spec_T_r[0]) & (T_r <= cfg.spec_T_r[1])
        & (OS >= cfg.spec_OS[0]) & (OS <= cfg.spec_OS[1])
    )


def sample_train_loads(n: int, cfg: Config, split: SplitConfig, rng: np.random.Generator) -> np.ndarray:
    """Log-uniform on the training range with held-out interior intervals removed."""
    lo, hi = np.log(cfg.load.J_L_train_min), np.log(cfg.load.J_L_train_max)
    out = np.empty(n)
    filled = 0
    while filled < n:
        draw = np.exp(rng.uniform(lo, hi, n - filled))
        keep = draw[~in_heldout_loads(draw, split)]
        take = min(len(keep), n - filled)
        out[filled:filled + take] = keep[:take]
        filled += take
    return out


def sample_train_specs(n: int, spec_cfg: SpecConfig, split: SplitConfig, rng: np.random.Generator) -> Specs:
    """sample_specs with the held-out (T_r, OS) box rejected."""
    parts: list[Specs] = []
    got = 0
    while got < n:
        s = sample_specs(n - got, spec_cfg, rng)
        keep = ~in_heldout_spec_box(s.T_r_max, s.OS_max, split)
        if not np.any(keep):
            continue
        parts.append(Specs(**{k: v[keep] for k, v in vars(s).items()}))
        got += int(keep.sum())
    return Specs(**{k: np.concatenate([getattr(p, k) for p in parts])[:n] for k in vars(parts[0])})


def _log_uniform_half_open(rng: np.random.Generator, lo: float, hi: float, n: int, *, left_closed: bool) -> np.ndarray:
    """Log-uniform on [lo, hi) if left_closed else (lo, hi]."""
    u0, u1 = np.log(lo), np.log(hi)
    u = rng.uniform(u0, u1, n)
    x = np.exp(u)
    if left_closed:
        x = np.minimum(x, np.nextafter(hi, lo))
        x = np.maximum(x, lo)
    else:
        x = np.maximum(x, np.nextafter(lo, hi))
        x = np.minimum(x, hi)
    return x


def _specs_and_loads(n: int, spec_cfg: SpecConfig, loads: np.ndarray, rng: np.random.Generator,
                     spec_fn) -> dict[str, np.ndarray]:
    s = spec_fn(n, spec_cfg, rng)
    return {**{k: getattr(s, k) for k in (*SPEC_KEYS, "e_ss_max")}, "J_L": loads}


def _attach_tau_ext(arrays: dict[str, np.ndarray], cfg: Config, seed: int) -> dict[str, np.ndarray]:
    """Add tau_ext (N·m, output side) when load torque is on.

    Off: the same keys write_splits has always written.
    """
    if getattr(cfg, "load_torque", None) is None:
        return arrays
    from gaingen.env import sample_tau_ext
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), TAU_SPLIT_SALT]))
    out = dict(arrays)
    out["tau_ext"] = sample_tau_ext(len(arrays["J_L"]), cfg, rng)
    return out


def write_splits(
    out_dir: str | Path,
    cfg: Config,
    spec_cfg: SpecConfig,
    split: SplitConfig,
) -> dict[str, dict[str, np.ndarray]]:
    """Write one npz per split. Returns the arrays for tests.

    When load torque is on, each split also stores tau_ext (N·m, output side),
    one value per case. When it is off, the npz keys are unchanged.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n, seeds = split.n, split.seeds

    def rng(name):
        return np.random.default_rng(seeds[name])

    data: dict[str, dict[str, np.ndarray]] = {}
    data["validation"] = _specs_and_loads(
        n["validation"], spec_cfg, sample_train_loads(n["validation"], cfg, split, rng("validation")),
        rng("validation"), lambda m, sc, r: sample_train_specs(m, sc, split, r))
    data["test_id"] = _specs_and_loads(
        n["test_id"], spec_cfg, sample_train_loads(n["test_id"], cfg, split, rng("test_id")),
        rng("test_id"), lambda m, sc, r: sample_train_specs(m, sc, split, r))

    rng_int = rng("heldout_interior")
    n_int = n["heldout_interior"]
    n_a, n_b = n_int // 2, n_int - n_int // 2
    interiors = []
    for (lo, hi), count in zip(split.heldout_loads, (n_a, n_b)):
        interiors.append(np.exp(rng_int.uniform(np.log(lo), np.log(hi), count)))
    J_int = np.concatenate(interiors)
    data["heldout_interior"] = _specs_and_loads(
        n_int, spec_cfg, J_int, rng_int, lambda m, sc, r: sample_train_specs(m, sc, split, r))

    data["extrapolation_lo"] = _specs_and_loads(
        n["extrapolation_lo"], spec_cfg,
        _log_uniform_half_open(rng("extrapolation_lo"), *split.extra_lo, n["extrapolation_lo"], left_closed=True),
        rng("extrapolation_lo"), lambda m, sc, r: sample_train_specs(m, sc, split, r))
    data["extrapolation_hi"] = _specs_and_loads(
        n["extrapolation_hi"], spec_cfg,
        _log_uniform_half_open(rng("extrapolation_hi"), *split.extra_hi, n["extrapolation_hi"], left_closed=False),
        rng("extrapolation_hi"), lambda m, sc, r: sample_train_specs(m, sc, split, r))

    rng_sp = rng("heldout_specs")
    T_r = np.exp(rng_sp.uniform(np.log(split.spec_T_r[0]), np.log(split.spec_T_r[1]), n["heldout_specs"]))
    OS = rng_sp.uniform(split.spec_OS[0], split.spec_OS[1], n["heldout_specs"])
    T_s_lo = np.maximum(spec_cfg.ranges.T_s_max_lo, spec_cfg.settle_to_rise_ratio * T_r)
    T_s = np.exp(rng_sp.uniform(np.log(T_s_lo), np.log(spec_cfg.ranges.T_s_max_hi)))
    A = np.exp(rng_sp.uniform(np.log(spec_cfg.ranges.A_lo), np.log(spec_cfg.ranges.A_hi), n["heldout_specs"]))
    J_sp = sample_train_loads(n["heldout_specs"], cfg, split, rng_sp)
    data["heldout_specs"] = {
        "T_r_max": T_r, "T_s_max": T_s, "OS_max": OS, "A": A,
        "e_ss_max": spec_cfg.e_ss_fraction * A, "J_L": J_sp,
    }

    for name, arrays in list(data.items()):
        arrays = _attach_tau_ext(arrays, cfg, seeds[name])
        data[name] = arrays
        np.savez(out_dir / f"{name}.npz", **arrays)
    (out_dir / "meta.yaml").write_text(yaml.safe_dump({
        "seeds": split.seeds, "n": split.n,
        "heldout_loads": [list(p) for p in split.heldout_loads],
        "heldout_spec_box": {"T_r_max": list(split.spec_T_r), "OS_max": list(split.spec_OS)},
    }, sort_keys=False))
    return data
