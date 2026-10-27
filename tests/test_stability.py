import csv
from pathlib import Path

import numpy as np
import pytest

from gaingen.baselines.zn import linear_zn_config, pid_closed_loop
from gaingen.stability import closed_loop_radii, is_stable

CASES = Path(__file__).resolve().parents[1] / "experiments" / "results" / "m3_gain_range_check.csv"
LINEAR = Path(__file__).resolve().parents[1] / "experiments" / "results" / "m3_linear_stability.csv"

# Low-gain PD+I well below the ZN ultimate gain (~32 A/rad at nominal).
STABLE_GAINS = np.array([[5.0, 1.0, 0.25]])
# B2 bin-2 gains: frictionless-unstable at the bin center (stability study).
UNSTABLE_GAINS = np.array([[88.19355441661008, 0.033220499921394704, 2.325335445541761]])


def test_radius_margin_is_in_config(cfg):
    assert cfg.stability.radius_margin == pytest.approx(1e-6)


def test_known_stable_pd_at_nominal(cfg):
    J = np.array([cfg.load.J_L_nominal])
    R = closed_loop_radii(cfg, J, STABLE_GAINS)
    assert R.shape == (1,)
    assert is_stable(R, cfg)[0]
    assert R[0] < 1.0 - cfg.stability.radius_margin


def test_known_unstable_high_gain_at_nominal(cfg):
    J = np.array([cfg.load.J_L_nominal])
    R = closed_loop_radii(cfg, J, UNSTABLE_GAINS)
    assert not is_stable(R, cfg)[0]
    assert R[0] > 1.0


def test_zero_ki_keeps_the_integrator_and_is_not_stable(cfg):
    J = np.array([cfg.load.J_L_nominal])
    g = STABLE_GAINS.copy()
    g[0, 1] = 0.0
    R = closed_loop_radii(cfg, J, g)
    assert R[0] == pytest.approx(1.0, abs=1e-9)
    assert not is_stable(R, cfg)[0]


def test_batch_matches_scalar_and_is_stable_uses_margin(cfg):
    J = np.array([0.005, 0.05, 0.5])
    g = np.vstack([STABLE_GAINS, UNSTABLE_GAINS, STABLE_GAINS])
    R = closed_loop_radii(cfg, J, g)
    lin = linear_zn_config(cfg)
    one = [np.max(np.abs(np.linalg.eigvals(pid_closed_loop(lin, float(j), gi)[0]))) for j, gi in zip(J, g)]
    np.testing.assert_allclose(R, one, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(is_stable(R, cfg), R <= 1.0 - cfg.stability.radius_margin)


def test_agrees_with_study_radii_on_the_default_plant(cfg):
    # m3_linear_stability.csv used pid_closed_loop_radius (integrator dropped only at Ki = 0).
    study = [r for r in csv.DictReader(l for l in LINEAR.open() if not l.startswith("#"))
             if r["source"] == "range_check"]
    J = np.array([float(r["J_L"]) for r in study])
    g = np.array([[float(r["K_p"]), float(r["K_i"]), float(r["K_d"])] for r in study])
    expected = np.array([float(r["radius"]) for r in study])
    R = closed_loop_radii(cfg, J, g)
    # Ki > 0: matrices match. Ki = 0: the official check keeps the integrator (pole at 1).
    active = g[:, 1] > 0
    np.testing.assert_allclose(R[active], expected[active], rtol=1e-9, atol=1e-9)
    if np.any(~active):
        assert np.all(R[~active] >= 1.0 - 1e-9)
