"""Seeded case sets shared by the M3 check scripts, so variants run on identical cases.

random_cases reproduces the 200-case set of scripts/m3_oracle_budget_check.py and
m3_gain_range_check.py; near_reference_cases reproduces the near-reference set of
scripts/m3_b2_table.py when given the same generator.
"""

from __future__ import annotations

import numpy as np

from gaingen.config import Config
from gaingen.env import log_uniform_loads
from gaingen.specs import SpecConfig, Specs, sample_specs

SPEC_KEYS = ("T_r_max", "T_s_max", "OS_max", "A")


def random_cases(cfg: Config, spec_cfg: SpecConfig, n: int, seed: int) -> tuple[Specs, np.ndarray, np.ndarray]:
    """(specs, loads kg·m², per-case oracle seeds) from sample_specs and log-uniform training loads."""
    rng = np.random.default_rng(seed)
    specs = sample_specs(n, spec_cfg, rng)
    loads = log_uniform_loads(cfg)(rng, n)
    seeds = rng.integers(0, 2**31 - 1, n)
    return specs, loads, seeds


def near_reference_cases(
    ref: dict, cfg: Config, spec_cfg: SpecConfig, n: int, factor: float, rng: np.random.Generator,
) -> tuple[Specs, np.ndarray, np.ndarray]:
    """Specs with each of SPEC_KEYS log-uniform in [ref / factor, ref * factor] (T_s_max >=
    settle_to_rise_ratio T_r_max by resampling), log-uniform training loads, per-case seeds."""
    draws = {k: [] for k in SPEC_KEYS}
    while len(draws["A"]) < n:
        d = {k: ref[k] * np.exp(rng.uniform(-np.log(factor), np.log(factor))) for k in SPEC_KEYS}
        if d["T_s_max"] >= spec_cfg.settle_to_rise_ratio * d["T_r_max"]:
            for k in SPEC_KEYS:
                draws[k].append(d[k])
    A = np.array(draws["A"])
    specs = Specs(**{k: np.array(v) for k, v in draws.items()}, e_ss_max=spec_cfg.e_ss_fraction * A)
    loads = np.exp(rng.uniform(np.log(cfg.load.J_L_train_min), np.log(cfg.load.J_L_train_max), n))
    seeds = rng.integers(0, 2**31 - 1, n)
    return specs, loads, seeds


def band_entry_time(t: np.ndarray, y: np.ndarray, A: float, frac: float) -> float:
    """Time (s) after which |y - A| <= frac * |A| for good; inf if outside at the end."""
    outside = np.abs(y - A) > frac * abs(A)
    if outside[-1]:
        return np.inf
    idx = np.flatnonzero(outside)
    return 0.0 if len(idx) == 0 else float(t[idx[-1] + 1])
