import numpy as np

from gaingen.diagnostics import (
    action_bound_fractions,
    failure_fractions,
    gaussian_bound_clip_prob,
    load_band,
    should_stop_seed,
)
from gaingen.metrics import StepMetrics
from gaingen.specs import Specs


def test_action_bound_fractions_per_gain_and_any():
    a = np.array([
        [1.0, 0.0, 0.0],
        [-1.0, 0.2, 0.1],
        [0.0, 0.0, 0.0],
        [0.5, 1.0, -1.0],
    ])
    per, any_clip = action_bound_fractions(a)
    np.testing.assert_allclose(per, [0.5, 0.25, 0.25])
    assert any_clip == 0.75


def test_gaussian_bound_clip_prob_unit_normal():
    np.testing.assert_allclose(gaussian_bound_clip_prob(1.0), 0.31731050786, rtol=1e-9)


def test_failure_fractions_counts_inf_as_spec_miss():
    n = 4
    z = np.zeros(n)
    m = StepMetrics(
        t_r=np.array([0.1, np.inf, 0.5, 0.1]),
        t_s=np.array([0.2, np.inf, 1.0, 0.2]),
        overshoot=np.array([0.0, np.inf, 0.0, 0.2]),
        e_ss=np.array([0.001, np.inf, 0.001, 0.001]),
        diverged=np.array([False, True, False, False]),
        unsettled=np.array([False, False, True, False]),
        never_rose=np.zeros(n, dtype=bool),
        sat_frac=z, effort=z, i_peak=z,
    )
    specs = Specs(
        T_r_max=np.full(n, 0.2), T_s_max=np.full(n, 0.4),
        OS_max=np.full(n, 0.1), A=np.ones(n), e_ss_max=np.full(n, 0.01),
    )
    fr = failure_fractions(m, specs, stable=np.array([True, True, True, False]))
    assert fr["unstable"] == 0.25
    assert fr["diverged"] == 0.25
    assert fr["unsettled"] == 0.25
    assert fr["fail_rise"] == 0.5
    assert fr["fail_settle"] == 0.5
    assert fr["fail_overshoot"] == 0.5
    assert fr["fail_ess"] == 0.25


def test_load_band_log_thirds():
    bands = load_band(np.array([0.005, 0.05, 0.5]), 0.005, 0.5)
    assert list(bands) == ["light", "medium", "heavy"]


def test_should_stop_seed_never_before_one_million():
    assert not should_stop_seed(t=900_000, last_high_t=0, min_t=1_000_000, patience=600_000)
    assert not should_stop_seed(t=1_000_000, last_high_t=500_000, min_t=1_000_000, patience=600_000)
    assert should_stop_seed(t=1_200_000, last_high_t=500_000, min_t=1_000_000, patience=600_000)
    assert not should_stop_seed(t=1_500_000, last_high_t=1_000_000, min_t=1_000_000, patience=600_000)
    assert should_stop_seed(t=1_600_000, last_high_t=1_000_000, min_t=1_000_000, patience=600_000)
