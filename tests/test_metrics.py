import numpy as np
import pytest
from scipy.optimize import brentq

from gaingen.metrics import RISE_HIGH, RISE_LOW, compute_metrics, metrics_from_response
from gaingen.sim import simulate_step

HORIZON = 2.0
A = 0.5  # rad


def _grid(dt: float) -> np.ndarray:
    return np.arange(int(round(HORIZON / dt)) + 1) * dt


def _first_order(t, tau, amp=A):
    return amp * (1.0 - np.exp(-t / tau))


def _second_order(t, zeta, wn, amp=A):
    """Unit-DC-gain underdamped step response, scaled by amp."""
    wd = wn * np.sqrt(1.0 - zeta**2)
    phi = np.arccos(zeta)
    return amp * (1.0 - np.exp(-zeta * wn * t) / np.sqrt(1.0 - zeta**2) * np.sin(wd * t + phi))


def _metrics(t, y, amp=A, **kw):
    y = np.atleast_2d(y)
    zeros = np.zeros_like(y)
    return compute_metrics(t, y, amp, kw.pop("i_cmd", zeros), kw.pop("i_applied", zeros), kw.pop("i_max", np.inf))


def _second_order_reference(zeta, wn):
    """Rise and settling times by root-finding on the closed form, not by rules of thumb."""
    f = lambda t: _second_order(np.asarray(t), zeta, wn, 1.0)
    fine = np.linspace(0.0, HORIZON, 2_000_001)
    z = f(fine)

    def first_cross(level):
        k = np.argmax(z >= level)
        return brentq(lambda s: f(s) - level, fine[k - 1], fine[k], xtol=1e-14)

    outside = np.abs(z - 1.0) > 0.02
    j = np.nonzero(outside)[0][-1]
    level = 1.02 if z[j] > 1.0 else 0.98
    t_s = brentq(lambda s: f(s) - level, fine[j], fine[j + 1], xtol=1e-14)
    t_r = first_cross(0.9) - first_cross(0.1)
    overshoot = np.exp(-np.pi * zeta / np.sqrt(1.0 - zeta**2))
    return t_r, t_s, overshoot


def _rise_interpolation_bound(zeta, wn, dt):
    """Linear-interpolation error bound on t_r: sum over both crossings of (dt²/8) max|z''| / |z'|.

    |z''| <= wn² / sqrt(1 - zeta²) for the unit second-order step response.
    """
    f = lambda s: _second_order(np.asarray(s, dtype=float), zeta, wn, 1.0)
    fine = np.linspace(0.0, HORIZON, 400_001)
    z = f(fine)
    curvature = wn**2 / np.sqrt(1.0 - zeta**2)
    bound = 0.0
    for level in (RISE_LOW, RISE_HIGH):
        tc = fine[np.argmax(z >= level)]
        slope = (f(tc + 1e-7) - f(tc - 1e-7)) / 2e-7
        bound += dt**2 / 8.0 * curvature / abs(slope)
    return bound


# ---------- analytic first-order response ----------

@pytest.mark.parametrize("dt, rel", [(1e-3, 1e-3), (5e-3, 1e-2)], ids=["1ms", "5ms"])
def test_first_order_rise_and_settling_match_closed_form(dt, rel):
    tau = 0.05
    t = _grid(dt)
    m = _metrics(t, _first_order(t, tau))
    assert m.t_r[0] == pytest.approx(tau * np.log(9.0), rel=rel)
    assert m.t_s[0] == pytest.approx(tau * np.log(50.0), rel=rel)
    assert m.overshoot[0] == 0.0
    assert not m.unsettled[0] and not m.never_rose[0] and not m.diverged[0]


# ---------- analytic second-order responses ----------

@pytest.mark.parametrize("zeta, wn", [(0.3, 40.0), (0.7, 40.0), (0.5, 150.0)])
@pytest.mark.parametrize("dt", [1e-3, 5e-3], ids=["1ms", "5ms"])
def test_second_order_metrics_match_closed_form(zeta, wn, dt):
    t_r_ref, t_s_ref, os_ref = _second_order_reference(zeta, wn)
    t = _grid(dt)
    m = _metrics(t, _second_order(t, zeta, wn))

    assert m.t_r[0] == pytest.approx(t_r_ref, abs=_rise_interpolation_bound(zeta, wn, dt))
    assert m.t_s[0] == pytest.approx(t_s_ref, abs=0.1 * dt)
    # Sampled peak is below the true peak by at most about curvature * (dt/2)^2 / 2.
    assert m.overshoot[0] == pytest.approx(os_ref, abs=(wn * dt) ** 2 / 4)
    assert not m.unsettled[0]


def test_interpolation_beats_sample_quantization_on_fast_response():
    # Fastest allowed bandwidth: t_r is about 12 ms, so rounding to 1 ms samples is ~8% error.
    zeta, wn = 0.7, 150.0
    t_r_ref, t_s_ref, _ = _second_order_reference(zeta, wn)
    dt = 1e-3
    t = _grid(dt)
    # Sweep the sampling phase: at any single phase the two crossing errors can cancel by luck.
    phases = np.linspace(0.0, dt, 20, endpoint=False)
    y = np.vstack([_second_order(t + p, zeta, wn) for p in phases])
    m = _metrics(t, y)

    snapped = t[np.argmax(y >= RISE_HIGH * A, axis=1)] - t[np.argmax(y >= RISE_LOW * A, axis=1)]
    interp_err = np.max(np.abs(m.t_r - t_r_ref))
    snap_err = np.max(np.abs(snapped - t_r_ref))
    assert snap_err / t_r_ref > 0.03  # what quantization would cost
    assert interp_err / t_r_ref < 5e-3
    assert interp_err < snap_err / 10


# ---------- sign, batching ----------

def test_negative_step_gives_same_metrics_as_positive():
    t = _grid(1e-3)
    y = _second_order(t, 0.3, 40.0)
    pos = _metrics(t, y, A)
    neg = _metrics(t, -y, -A)
    for field in ("t_r", "t_s", "overshoot", "e_ss"):
        np.testing.assert_allclose(getattr(neg, field), getattr(pos, field), rtol=1e-12)


def test_batch_matches_single_rows():
    t = _grid(1e-3)
    rows = np.vstack([_first_order(t, 0.05), _second_order(t, 0.3, 40.0), _first_order(t, 100.0), A * np.exp(t)])
    batch = _metrics(t, rows)
    for b in range(len(rows)):
        single = _metrics(t, rows[b])
        for field in ("diverged", "unsettled", "never_rose"):
            assert getattr(batch, field)[b] == getattr(single, field)[0], field
        # NumPy's mean may sum in a different order for a 2-D batch, so allow ulp-level differences.
        for field in ("t_r", "t_s", "overshoot", "e_ss"):
            np.testing.assert_allclose(getattr(batch, field)[b], getattr(single, field)[0], rtol=1e-12)


def test_per_row_amplitude():
    t = _grid(1e-3)
    rows = np.vstack([_first_order(t, 0.05, 0.5), _first_order(t, 0.05, 2.0)])
    m = compute_metrics(t, rows, np.array([0.5, 2.0]), np.zeros_like(rows), np.zeros_like(rows), np.inf)
    np.testing.assert_allclose(m.t_r[0], m.t_r[1], rtol=1e-12)


# ---------- never rose, unsettled ----------

def test_never_reaching_90_percent_sets_rise_time_to_horizon():
    t = _grid(1e-3)
    m = _metrics(t, _first_order(t, 10.0))  # reaches about 18% of A
    assert m.never_rose[0]
    assert m.t_r[0] == HORIZON
    assert m.unsettled[0] and m.t_s[0] == HORIZON
    assert not m.diverged[0]


def test_never_reaching_10_percent_sets_rise_time_to_horizon():
    t = _grid(1e-3)
    m = _metrics(t, _first_order(t, 100.0))  # reaches about 2% of A
    assert m.never_rose[0] and m.t_r[0] == HORIZON


def test_rise_time_uses_first_crossings_on_oscillating_response():
    # Lightly damped response crosses 10% and 90% several times; only the first counts.
    t = _grid(1e-3)
    zeta, wn = 0.05, 40.0
    m = _metrics(t, _second_order(t, zeta, wn))
    t_r_ref, _, _ = _second_order_reference(zeta, wn)
    assert m.t_r[0] == pytest.approx(t_r_ref, abs=5e-5)


def test_sustained_oscillation_is_unsettled():
    t = _grid(1e-3)
    m = _metrics(t, A * (1.0 + 0.5 * np.sin(30.0 * t)) * (t > 0))
    assert m.unsettled[0]
    assert m.t_s[0] == HORIZON


def test_response_ending_just_outside_band_is_unsettled():
    t = _grid(1e-3)
    y = _first_order(t, 0.05)
    y[-1] = 1.03 * A
    assert _metrics(t, y).unsettled[0]


# ---------- overshoot and steady-state error ----------

def test_overshoot_floored_at_zero():
    t = _grid(1e-3)
    assert _metrics(t, 0.5 * _first_order(t, 0.05)).overshoot[0] == 0.0


def test_steady_state_error_is_mean_abs_error_over_final_tenth():
    t = _grid(1e-3)
    y = np.full_like(t, A)
    tail = t >= 1.8 - 1e-9
    y[tail] = A * (1.0 + 0.004 * np.where(np.arange(tail.sum()) % 2 == 0, 1.0, -1.0))  # ±0.4%
    y[~tail] = 7.0 * A  # ignored: outside the window
    m = _metrics(t, y)
    assert m.e_ss[0] == pytest.approx(0.004 * A, rel=1e-12)


def test_steady_state_error_in_radians_scales_with_amplitude():
    t = _grid(1e-3)
    m1 = _metrics(t, 0.97 * _first_order(t, 0.05, 1.0), 1.0)
    m2 = _metrics(t, 0.97 * _first_order(t, 0.05, 2.0), 2.0)
    assert m2.e_ss[0] == pytest.approx(2.0 * m1.e_ss[0], rel=1e-9)
    assert m1.e_ss[0] == pytest.approx(0.03, rel=1e-6)


# ---------- divergence ----------

@pytest.mark.parametrize("kind", ["beyond_10A", "nan", "inf"])
def test_diverged_run_reports_infinity_for_spec_metrics(kind):
    t = _grid(1e-3)
    y = _first_order(t, 0.05)
    if kind == "beyond_10A":
        y[1000:] = 11.0 * A
    elif kind == "nan":
        y[1000:] = np.nan
    else:
        y[1000:] = np.inf
    m = _metrics(t, y)
    assert m.diverged[0]
    for field in ("t_r", "t_s", "overshoot", "e_ss"):
        assert getattr(m, field)[0] == np.inf, field


def test_exactly_10A_is_not_diverged():
    t = _grid(1e-3)
    y = _first_order(t, 0.05)
    y[500] = 10.0 * A
    assert not _metrics(t, y).diverged[0]


def test_negative_divergence_is_detected():
    t = _grid(1e-3)
    y = _first_order(t, 0.05)
    y[1500:] = -11.0 * A
    assert _metrics(t, y).diverged[0]


# ---------- current (logging-only) metrics ----------

def test_current_metrics_exclude_the_unapplied_last_sample():
    # The last current sample is computed at the horizon but never applied to the plant.
    # sat_frac, effort, and i_peak must all ignore it.
    t = _grid(1e-3)
    y = np.atleast_2d(_first_order(t, 0.05))
    i_cmd = np.zeros_like(y)
    i_cmd[0, -1] = 1e3
    i_applied = np.clip(i_cmd, -10.0, 10.0)
    m = compute_metrics(t, y, A, i_cmd, i_applied, 10.0)
    assert m.sat_frac[0] == 0.0
    assert m.effort[0] == 0.0
    assert m.i_peak[0] == 0.0

    # Same spike one sample earlier is applied, so all three see it.
    i_cmd[0, -1], i_cmd[0, -2] = 0.0, 1e3
    i_applied = np.clip(i_cmd, -10.0, 10.0)
    m = compute_metrics(t, y, A, i_cmd, i_applied, 10.0)
    n_applied = len(t) - 1
    assert m.sat_frac[0] == pytest.approx(1.0 / n_applied)
    assert m.effort[0] == pytest.approx(100.0 * 1e-3)
    assert m.i_peak[0] == 10.0


def test_effort_of_constant_current_is_i_squared_times_horizon():
    t = _grid(1e-3)
    y = np.atleast_2d(_first_order(t, 0.05))
    i = np.full_like(y, -3.0)
    m = compute_metrics(t, y, A, i, i, 10.0)
    assert m.effort[0] == pytest.approx(9.0 * HORIZON, rel=1e-12)
    assert m.i_peak[0] == 3.0
    assert m.sat_frac[0] == 0.0


def test_sat_frac_counts_commanded_current_beyond_limit():
    t = _grid(1e-3)
    y = np.atleast_2d(_first_order(t, 0.05))
    i_cmd = np.zeros_like(y)
    n_applied = len(t) - 1
    i_cmd[0, : n_applied // 4] = 25.0
    i_cmd[0, n_applied // 4 : n_applied // 2] = -25.0
    m = compute_metrics(t, y, A, i_cmd, np.clip(i_cmd, -10, 10), 10.0)
    assert m.sat_frac[0] == pytest.approx(0.5)


def test_sat_frac_is_zero_without_current_limit():
    t = _grid(1e-3)
    y = np.atleast_2d(_first_order(t, 0.05))
    i = np.full_like(y, 1e6)
    assert compute_metrics(t, y, A, i, i, np.inf).sat_frac[0] == 0.0


def test_diverged_run_current_metrics_use_samples_before_divergence():
    t = _grid(1e-3)
    y = np.atleast_2d(_first_order(t, 0.05))
    k_div = 1000
    y[0, k_div:] = np.nan
    i_cmd = np.full_like(y, 2.0)
    i_cmd[0, k_div:] = np.nan  # controller output after divergence is garbage
    m = compute_metrics(t, y, A, i_cmd, i_cmd, 10.0)
    assert m.diverged[0]
    assert np.isfinite(m.effort[0])
    assert m.effort[0] == pytest.approx(4.0 * k_div * 1e-3)
    assert m.i_peak[0] == 2.0
    assert m.sat_frac[0] == 0.0


# ---------- input validation ----------

@pytest.mark.parametrize(
    "t, y, amp, match",
    [
        (_grid(1e-3), np.zeros((1, 5)), A, "y"),
        (_grid(1e-3)[::-1], np.zeros((1, 2001)), A, "t"),
        (_grid(1e-3), np.zeros((1, 2001)), 0.0, "amplitude"),
        (_grid(1e-3), np.zeros((1, 2001)), np.array([A, A]), "amplitude"),
    ],
)
def test_invalid_inputs_are_rejected(t, y, amp, match):
    with pytest.raises(ValueError, match=match):
        compute_metrics(t, y, amp, np.zeros_like(y), np.zeros_like(y), np.inf)


# ---------- integration with the simulator ----------

def test_metrics_from_simulated_responses(cfg):
    J_L = np.array([cfg.load.J_L_train_min, cfg.load.J_L_nominal, cfg.load.J_L_train_max])
    gains = np.array([[5.0, 15.0, 0.25], [32.0, 95.0, 2.1], [150.0, 450.0, 5.0]])
    resp = simulate_step(gains, J_L, A, cfg)
    m = metrics_from_response(resp, A, cfg)
    assert not np.any(m.diverged)
    assert np.all((m.t_r > 0) & (m.t_r < HORIZON))
    assert np.all(m.overshoot >= 0)
    assert np.all(m.i_peak <= cfg.plant.i_max)
    direct = compute_metrics(resp.t, resp.y, A, resp.i_cmd, resp.i_applied, cfg.plant.i_max)
    np.testing.assert_array_equal(m.t_s, direct.t_s)


def test_metrics_from_response_uses_no_limit_when_saturation_off(cfg):
    from dataclasses import replace

    unsat = replace(cfg, plant=replace(cfg.plant, saturation=False))
    resp = simulate_step(np.array([[5000.0, 1e-3, 50.0]]), np.array([0.05]), A, unsat)
    assert np.max(np.abs(resp.i_cmd)) > cfg.plant.i_max
    assert metrics_from_response(resp, A, unsat).sat_frac[0] == 0.0
