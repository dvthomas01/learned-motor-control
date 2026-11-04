"""Report helpers. The B2 envelope is a comparison subset, not a reward."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

DEFAULT_BASELINES_PATH = Path(__file__).resolve().parents[2] / "configs" / "baselines.yaml"


def load_b2_envelope(path: str | Path = DEFAULT_BASELINES_PATH) -> tuple[float, float, float]:
    """(T_r_max, T_s_max, OS_max) lower bounds, in s, s, and a fraction of the step."""
    raw = yaml.safe_load(Path(path).read_text())["gain_table"]["envelope"]
    limits = (float(raw["T_r_max"]), float(raw["T_s_max"]), float(raw["OS_max"]))
    if any(v <= 0 for v in limits):
        raise ValueError(f"B2 envelope bounds must be positive, got {limits}")
    return limits


def b2_envelope_mask(
    T_r_max: np.ndarray,
    T_s_max: np.ndarray,
    OS_max: np.ndarray,
    limits: tuple[float, float, float],
) -> np.ndarray:
    """True where the spec is at least as loose as the B2 envelope.

    T_r_max and T_s_max are s. OS_max is a fraction of the step.
    """
    T_r = np.asarray(T_r_max, dtype=float)
    T_s = np.asarray(T_s_max, dtype=float)
    OS = np.asarray(OS_max, dtype=float)
    if not (T_r.shape == T_s.shape == OS.shape):
        raise ValueError("T_r_max, T_s_max, and OS_max must have the same shape")
    t_r_min, t_s_min, os_min = limits
    return (T_r >= t_r_min) & (T_s >= t_s_min) & (OS >= os_min)


def subset_success(passed: np.ndarray, mask: np.ndarray) -> dict:
    """Success rate on mask. rate is NaN when the subset is empty."""
    passed = np.asarray(passed, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    if passed.shape != mask.shape:
        raise ValueError(f"passed shape {passed.shape} does not match mask {mask.shape}")
    n = int(mask.sum())
    n_pass = int(passed[mask].sum()) if n else 0
    rate = float(n_pass / n) if n else float("nan")
    return {"n": n, "n_pass": n_pass, "rate": rate}
