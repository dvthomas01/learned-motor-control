import csv
from pathlib import Path

import numpy as np
import pytest

from gaingen.baselines.zn import linear_zn_config
from gaingen.stability import closed_loop_radii, is_stable

CASES = Path(__file__).resolve().parents[1] / "experiments" / "results" / "m3_gain_range_check.csv"
LINEAR = Path(__file__).resolve().parents[1] / "experiments" / "results" / "m3_linear_stability.csv"

# Low-gain PD+I well below the ZN ultimate gain (~32 A/rad at nominal).
STABLE_GAINS = np.array([[5.0, 1.0, 0.25]])
# Slow integrator: pole ≈ 1 − 4e-7. The old 1e-6 margin flagged this; 1e-9 does not.
# (Kp = 100 at nominal is compliance-unstable; 50 keeps the compliance mode inside the disk.)
SMALL_KI_GAINS = np.array([[50.0, 0.02, 1.5]])
# B2 bin-2 gains: frictionless-unstable at the bin center (stability study).
UNSTABLE_GAINS = np.array([[88.19355441661008, 0.033220499921394704, 2.325335445541761]])


def test_radius_margin_is_numerical_only(cfg):
    assert cfg.stability.radius_margin == pytest.approx(1e-9)


def test_known_stable_pd_at_nominal(cfg):
    J = np.array([cfg.load.J_L_nominal])
    R = closed_loop_radii(cfg, J, STABLE_GAINS)
    assert R.pd.shape == (1,) and R.full.shape == (1,)
    assert is_stable(R, cfg)[0]
    assert R.pd[0] <= 1.0 - cfg.stability.radius_margin
    assert R.full[0] < 1.0 + cfg.stability.full_radius_tol


def test_small_ki_pi_is_stable_at_nominal(cfg):
    J = np.array([cfg.load.J_L_nominal])
    R = closed_loop_radii(cfg, J, SMALL_KI_GAINS)
    assert is_stable(R, cfg)[0]
    assert R.full[0] < 1.0
    assert 1.0 - R.full[0] < 1e-6  # the old 1e-6 margin would have flagged this pole


def test_zero_ki_pd_drops_the_integrator_and_is_stable(cfg):
    J = np.array([cfg.load.J_L_nominal])
    g = STABLE_GAINS.copy()
    g[0, 1] = 0.0
    R = closed_loop_radii(cfg, J, g)
    assert is_stable(R, cfg)[0]
    assert R.pd[0] <= 1.0 - cfg.stability.radius_margin
    assert R.full[0] < 1.0 + cfg.stability.full_radius_tol


def test_known_unstable_bin2_gains_still_fail(cfg):
    J = np.array([cfg.load.J_L_nominal])
    R = closed_loop_radii(cfg, J, UNSTABLE_GAINS)
    assert not is_stable(R, cfg)[0]
    assert R.full[0] > 1.0


def test_ki_floor_with_kp_10_to_1000_passes_when_pd_is_stable(cfg):
    """A small positive K_i must not pass or fail depending on K_p.

    PD loop: R_PD <= 1 - 1e-9. Full loop: R_full < 1 with 1e-12 eigensolver
    tolerance. K_i at the configured floor, K_p from 10 to 1000 A/rad.
    """
    Ki = float(cfg.gain_ranges.low[1])
    Kd = 1.5
    loads = np.array([0.005, cfg.load.J_L_nominal, cfg.load.J_L_train_max])
    for Kp in (10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0):
        g = np.tile(np.array([Kp, Ki, Kd]), (len(loads), 1))
        rad = closed_loop_radii(cfg, loads, g)
        got = is_stable(rad, cfg)
        pd_ok = rad.pd <= 1.0 - cfg.stability.radius_margin
        np.testing.assert_array_equal(got, pd_ok)
        assert np.all(got == (pd_ok & (rad.full < 1.0 + cfg.stability.full_radius_tol)))



def test_batch_matches_pid_closed_loop_radius(cfg):
    J = np.array([0.005, 0.05, 0.5])
    g = np.vstack([STABLE_GAINS, UNSTABLE_GAINS, np.array([[5.0, 0.0, 0.25]])])
    from gaingen.baselines.zn import pid_closed_loop_radius
    R = closed_loop_radii(cfg, J, g)
    lin = linear_zn_config(cfg)
    one = [pid_closed_loop_radius(lin, float(j), gi) for j, gi in zip(J, g)]
    # pid_closed_loop_radius drops the integrator only at K_i == 0, matching R_PD there
    # and R_full otherwise.
    legacy = np.where(g[:, 1] == 0, R.pd, R.full)
    np.testing.assert_allclose(legacy, one, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(
        is_stable(R, cfg),
        (R.pd <= 1.0 - cfg.stability.radius_margin) & (R.full < 1.0 + cfg.stability.full_radius_tol),
    )


def test_agrees_with_study_radii_on_the_default_plant(cfg):
    # m3_linear_stability.csv used pid_closed_loop_radius (integrator dropped at Ki = 0).
    study = [r for r in csv.DictReader(l for l in LINEAR.open() if not l.startswith("#"))
             if r["source"] == "range_check"]
    J = np.array([float(r["J_L"]) for r in study])
    g = np.array([[float(r["K_p"]), float(r["K_i"]), float(r["K_d"])] for r in study])
    expected = np.array([float(r["radius"]) for r in study])
    rad = closed_loop_radii(cfg, J, g)
    legacy = np.where(g[:, 1] == 0, rad.pd, rad.full)
    np.testing.assert_allclose(legacy, expected, rtol=1e-9, atol=1e-9)
