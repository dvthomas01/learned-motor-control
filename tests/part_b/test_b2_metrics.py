"""B2 metrics and the section 5.1 pass rule."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from gaingen.adaptive.disturbances import (
    DURING_MOVE, HOLDING, TORQUE_STEP, DisturbanceEvent, load_disturbance_config,
)
from gaingen.adaptive.metrics import (
    energy_growth, episode_outcome, intervention_stats, limit_cycle, load_detector_config,
    peak_deviation, recovery_time, segment_stability,
)
from gaingen.config import load_config
from gaingen.metrics import SETTLING_BAND
from gaingen.rewards import load_reward_config
from gaingen.sim import StepResponse
from gaingen.specs import Specs, load_spec_config
from gaingen.stability import closed_loop_radii, is_stable

ROOT = Path(__file__).resolve().parents[2]
ADAPTIVE_YAML = ROOT / "configs" / "part_b" / "adaptive.yaml"


@pytest.fixture
def det():
    return load_detector_config(ADAPTIVE_YAML)


def _response(y, dt=0.001):
    t = np.arange(y.shape[1]) * dt
    zeros = np.zeros_like(y)
    return StepResponse(t=t, y=y, y_meas=y.copy(), i_cmd=zeros, i_applied=zeros, x_final=np.zeros((len(y), 4)))


def _specs(n, t_r=0.2, t_s=0.4, os=0.2, A=1.0):
    return Specs(
        T_r_max=np.full(n, t_r), T_s_max=np.full(n, t_s), OS_max=np.full(n, os),
        A=np.full(n, A), e_ss_max=np.full(n, 0.01 * A),
    )


def _reward_and_dist():
    cfg = load_config(ROOT / "configs" / "plant.yaml")
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    return load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg), load_disturbance_config(ADAPTIVE_YAML)


def test_exponential_recovery_matches_the_analytic_time():
    dt, A, t_d, d, tau = 1e-4, 0.7, 0.8, 0.04, 0.05
    t = np.arange(20001) * dt
    y = np.where(t < t_d, A, A + d * A * np.exp(-(t - t_d) / tau))[None]
    np.testing.assert_allclose(recovery_time(t, y, A, t_d)[0], tau * np.log(d / SETTLING_BAND), atol=1e-6)
    np.testing.assert_allclose(peak_deviation(t, y, A, t_d)[0], d, rtol=1e-12)


def test_damped_oscillation_peak_matches_the_analytic_maximum():
    dt, A, t_d = 1e-5, -0.5, 0.3
    a, b, d = 20.0, 60.0, 0.1
    t = np.arange(100001) * dt
    s = np.clip(t - t_d, 0.0, None)
    y = (A + d * abs(A) * np.exp(-a * s) * np.sin(b * s))[None]
    t_star = np.arctan(b / a) / b
    expected = d * np.exp(-a * t_star) * np.sin(b * t_star)
    np.testing.assert_allclose(peak_deviation(t, y, A, t_d)[0], expected, rtol=1e-6)


def test_recovery_edge_cases():
    t = np.arange(1000) * 0.001
    A = 1.0
    stuck = np.where(t < 0.5, A, A * 1.05)[None]
    assert recovery_time(t, stuck, A, 0.5)[0] == np.inf
    quiet = np.full((1, 1000), A)
    quiet[0, 600] = A * 1.01
    assert recovery_time(t, quiet, A, 0.5)[0] == 0.0
    assert np.isnan(recovery_time(t, quiet, A, np.nan)[0])
    assert np.isnan(peak_deviation(t, quiet, A, np.nan)[0])


def test_limit_cycle_fires_on_a_sustained_oscillation(det):
    t = np.arange(2001) * 0.001
    A = 0.5
    sustained = A + 0.05 * A * np.sin(2 * np.pi * 10.0 * t)
    assert limit_cycle(t, sustained[None], A, det)[0]


def test_limit_cycle_is_silent_on_decaying_small_or_flat_tails(det):
    t = np.arange(2001) * 0.001
    A = 0.5
    s = np.clip(t - 1.5, 0.0, None)
    # Decays slowly enough that the late half is still above the band.
    decaying = A + 0.1 * A * np.exp(-s / 0.3) * np.sin(2 * np.pi * 10.0 * t)
    late = t >= 1.75
    assert 0.5 * np.ptp(decaying[late]) > SETTLING_BAND * A
    small = A + 0.01 * A * np.sin(2 * np.pi * 10.0 * t)
    flat = np.full_like(t, A)
    y = np.stack([decaying, small, flat])
    assert not np.any(limit_cycle(t, y, A, det))


def test_energy_growth_flags_a_rise_on_a_quiet_run(det):
    n = 200
    falling = np.linspace(1.0, 0.5, n)
    rising = falling.copy()
    rising[150:] += 0.01
    quiet = np.ones((2, n), dtype=bool)
    flag, ratio = energy_growth(np.stack([falling, rising]), quiet, det)
    assert not flag[0] and ratio[0] == 0.0
    assert flag[1] and ratio[1] > det.energy_tolerance


def test_energy_growth_ignores_rises_while_input_acts(det):
    n = 300
    e = np.concatenate([np.linspace(1.0, 0.5, 100), np.linspace(0.5, 2.0, 100), np.linspace(2.0, 1.0, 100)])
    quiet = np.ones(n, dtype=bool)
    quiet[100:200] = False
    flag, ratio = energy_growth(e[None], quiet[None], det)
    assert not flag[0] and ratio[0] == 0.0
    # The same signal with no input marked is a violation.
    assert energy_growth(e[None], np.ones((1, n), dtype=bool), det)[0][0]


def test_energy_growth_within_tolerance_and_nonfinite(det):
    e = np.linspace(1.0, 0.5, 50)
    e[30] += 0.5 * det.energy_tolerance * e[29]
    assert not energy_growth(e[None], np.ones((1, 50), dtype=bool), det)[0][0]
    bad = e.copy()
    bad[40] = np.nan
    flag, ratio = energy_growth(bad[None], np.ones((1, 50), dtype=bool), det)
    assert flag[0] and ratio[0] == np.inf


def test_intervention_stats_count_changes_and_log_size():
    proposed = np.array([[10.0, 1.0, 1.0], [10.0, 1.0, 1.0], [20.0, 2.0, 1.0], [5.0, 1.0, 1.0]])
    applied = proposed.copy()
    applied[2] = [10.0, 2.0, 1.0]
    applied[3] = [5.0, 1.0, np.e]
    rate, size = intervention_stats(proposed, applied)
    assert rate == 0.5
    np.testing.assert_allclose(size, 0.5 * (np.log(2.0) + 1.0))
    assert intervention_stats(proposed, proposed) == (0.0, 0.0)


def test_segment_stability_matches_part_a_per_pair():
    cfg = load_config(ROOT / "configs" / "plant_sumitomo_final.yaml")
    good = np.array([7.3, 36.5, 0.34])
    bad = np.array([5000.0, 0.0, 0.0])
    J1, J2 = 0.05, 0.10
    radii = closed_loop_radii(cfg, np.array([J1, J2, J1]), np.vstack([good, good, bad]))
    assert list(is_stable(radii, cfg)) == [True, True, False]
    n = 40
    schedule = np.tile(good, (3, n, 1))
    J = np.full((3, n), J1)
    J[1, 20:] = J2
    schedule[2, 25:] = bad
    np.testing.assert_array_equal(segment_stability(schedule, J, cfg), [True, True, False])


def test_diverged_and_unsettled_fail_before_any_arithmetic():
    reward, dcfg = _reward_and_dist()
    n = 600
    y = np.ones((3, n))
    y[:, :40] = np.linspace(0.0, 1.0, 40)
    y[0, 300:] = np.nan
    y[1, 300:] = 50.0
    y[2, -1] = 1.0 + 3 * SETTLING_BAND
    events = [None, DisturbanceEvent(TORQUE_STEP, 0.45, HOLDING, 0.0, 1.0, 0.0, 0.0), None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = episode_outcome(_response(y), _specs(3), events, reward, dcfg, np.ones(3, dtype=bool), np.inf)
    np.testing.assert_array_equal(out.diverged, [True, True, False])
    np.testing.assert_array_equal(out.unsettled, [False, False, True])
    assert not np.any(out.passed)
    assert not np.any(out.rise_ok[:2])


def test_mixed_batch_applies_the_rule_for_each_row():
    reward, dcfg = _reward_and_dist()
    n = 800
    base = np.ones(n)
    base[:40] = np.linspace(0.0, 1.0, 40)
    y = np.tile(base, (4, 1))
    y[2, 501:530] = 1.04          # holding event, inside the 5% peak limit
    y[3, 501:530] = 1.08          # holding event, peak too large
    events = [
        None,
        DisturbanceEvent(TORQUE_STEP, 0.1, DURING_MOVE, 0.0, 1.0, 0.0, 0.0),
        DisturbanceEvent(TORQUE_STEP, 0.5, HOLDING, 0.0, 1.0, 0.0, 0.0),
        DisturbanceEvent(TORQUE_STEP, 0.5, HOLDING, 0.0, 1.0, 0.0, 0.0),
    ]
    specs = _specs(4, t_s=0.1)
    stable = np.array([True, True, True, True])
    out = episode_outcome(_response(y), specs, events, reward, dcfg, stable, np.inf)
    np.testing.assert_array_equal(out.passed, [True, True, True, False])
    np.testing.assert_array_equal(out.peak_ok, [True, True, True, False])
    assert np.isnan(out.peak_deviation[0]) and np.isnan(out.recovery_time[1])
    np.testing.assert_allclose(out.peak_deviation[2:], [0.04, 0.08])
    unstable = episode_outcome(_response(y), specs, events, reward, dcfg, ~stable, np.inf)
    assert not np.any(unstable.passed)
