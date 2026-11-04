"""M6 summaries. No simulation. Seeds and percentile rules are the ones in the brief."""

from __future__ import annotations

import numpy as np

N_BOOT = 1000
BOOT_SEED = 401
NOISE_SEED = 301
NOISE_LEVELS = (0.0, 0.05, 0.10, 0.20)


def median_seed(success: np.ndarray) -> int:
    """Index of the middle seed. Sort by success, then by index."""
    values = np.asarray(success, dtype=float)
    if values.ndim != 1 or len(values) == 0 or not np.all(np.isfinite(values)):
        raise ValueError("success must be a non-empty finite 1-D array")
    order = np.lexsort((np.arange(len(values)), values))
    return int(order[len(values) // 2])


def _ci(samples: np.ndarray) -> tuple[float, float]:
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return float(lo), float(hi)


def bootstrap_median_ci(
    passed: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> tuple[float, float, float]:
    """Point success and a 95 percent interval from resampling cases.

    ``passed`` is (n_cases,) or (n_seeds, n_cases). The point is the median
    across seeds on the original cases. Each resample takes that same median
    on a draw of cases with replacement.
    """
    flags = np.asarray(passed, dtype=bool)
    if flags.ndim == 1:
        flags = flags[None, :]
    if flags.ndim != 2 or flags.shape[1] == 0:
        raise ValueError("passed must have at least one case")
    n_cases = flags.shape[1]
    point = float(np.median(flags.mean(axis=1)))
    draw = rng.integers(0, n_cases, size=(int(n_boot), n_cases))
    medians = np.median(flags[:, draw].mean(axis=2), axis=0)
    lo, hi = _ci(medians)
    return point, lo, hi


def paired_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> tuple[float, float, float, int, int]:
    """Success difference a minus b, its paired 95 percent interval, and exclusive passes.

    a and b are boolean, one entry per case, the same cases.
    """
    left = np.asarray(a, dtype=bool)
    right = np.asarray(b, dtype=bool)
    if left.shape != right.shape or left.ndim != 1 or len(left) == 0:
        raise ValueError("a and b must be non-empty boolean vectors of the same shape")
    diff = float(left.mean() - right.mean())
    n = len(left)
    draw = rng.integers(0, n, size=(int(n_boot), n))
    samples = left[draw].mean(axis=1) - right[draw].mean(axis=1)
    lo, hi = _ci(samples)
    return diff, lo, hi, int((left & ~right).sum()), int((right & ~left).sum())


def select_example_cases(
    J_L: np.ndarray,
    A: np.ndarray,
    tau_ext: np.ndarray,
    T_r_max: np.ndarray,
) -> dict[str, dict[str, int]]:
    """Indices for easy, medium, and hard, each with aiding and opposing torque.

    Aiding means tau_ext has the same sign as the step. Within a sign group,
    hard, medium, and easy are the cases closest to the 10th, 50th, and 90th
    percentile of T_r_max (s). A tie keeps the lowest index.
    """
    J = np.asarray(J_L, dtype=float)
    step = np.asarray(A, dtype=float)
    tau = np.asarray(tau_ext, dtype=float)
    rise = np.asarray(T_r_max, dtype=float)
    if not (J.shape == step.shape == tau.shape == rise.shape) or J.ndim != 1:
        raise ValueError("J_L, A, tau_ext, and T_r_max must be 1-D and the same length")
    aiding = np.sign(tau) == np.sign(step)
    out: dict[str, dict[str, int]] = {}
    for name, pct in (("hard", 10.0), ("medium", 50.0), ("easy", 90.0)):
        out[name] = {}
        for sign_name, mask in (("aiding", aiding), ("opposing", ~aiding & (tau != 0) & (step != 0))):
            idx = np.flatnonzero(mask)
            if len(idx) == 0:
                raise ValueError(f"no {sign_name} cases for the {name} example")
            target = float(np.percentile(rise[idx], pct))
            distance = np.abs(rise[idx] - target)
            out[name][sign_name] = int(idx[int(np.argmin(distance))])
    return out
