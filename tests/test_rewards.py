import copy
from dataclasses import replace

import numpy as np
import pytest
import yaml

from gaingen.metrics import StepMetrics, compute_metrics
from gaingen.rewards import (
    hand_shaped_reward,
    iae,
    load_reward_config,
    passes,
    r_fail,
    reward_floor,
    spec_reward,
    violations,
)
from gaingen.specs import Specs, load_spec_config
from tests.conftest import REPO_ROOT

REWARDS_YAML = REPO_ROOT / "configs" / "rewards.yaml"
SPECS_YAML = REPO_ROOT / "configs" / "specs.yaml"


@pytest.fixture
def spec_cfg(cfg):
    return load_spec_config(SPECS_YAML, cfg)


@pytest.fixture
def rcfg(spec_cfg):
    return load_reward_config(REWARDS_YAML, spec_cfg)


@pytest.fixture
def graded(rcfg):
    return replace(rcfg, variant="graded")


def _specs(n=1, T_r=0.1, T_s=0.4, OS=0.1, A=0.5):
    return Specs(
        T_r_max=np.full(n, T_r), T_s_max=np.full(n, T_s), OS_max=np.full(n, OS),
        A=np.full(n, A), e_ss_max=np.full(n, 0.01 * A),
    )


def _m(t_r=0.05, t_s=0.2, OS=0.05, e_ss=0.001, diverged=False, unsettled=False):
    """StepMetrics from per-row values; scalars broadcast to one row."""
    cols = [np.atleast_1d(np.asarray(v, dtype=float)) for v in (t_r, t_s, OS, e_ss)]
    n = max(len(c) for c in cols)
    cols = [np.broadcast_to(c, n).copy() for c in cols]
    flag = lambda f: np.broadcast_to(np.atleast_1d(f), n).copy()
    zeros = np.zeros(n)
    return StepMetrics(
        t_r=cols[0], t_s=cols[1], overshoot=cols[2], e_ss=cols[3],
        diverged=flag(diverged), unsettled=flag(unsettled), never_rose=flag(False),
        sat_frac=zeros, effort=zeros, i_peak=zeros,
    )


# ---------- config and r_fail ----------

def test_r_fail_is_one_below_each_variant_floor(rcfg, graded):
    assert reward_floor(rcfg) == 0.0
    assert r_fail(rcfg) == -1.0
    assert reward_floor(graded) == -8.0
    assert r_fail(graded) == -9.0


def test_r_fail_follows_weights_and_cap(graded):
    heavier = replace(graded, weights=np.array([2.0, 1.0, 1.0, 1.0]), v_cap=3.0)
    assert r_fail(heavier) == -(5.0 * 3.0) - 1.0


def test_overshoot_floor_comes_from_specs_config(rcfg, spec_cfg):
    assert rcfg.os_floor == spec_cfg.ranges.OS_max_lo


@pytest.mark.parametrize("key, value", [("variant", "shaped"), ("v_cap", 0.0)])
def test_rejects_bad_config(spec_cfg, tmp_path, key, value):
    data = yaml.safe_load(REWARDS_YAML.read_text())
    data["spec_envelope"][key] = value
    path = tmp_path / "rewards.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=key):
        load_reward_config(path, spec_cfg)


def test_rejects_negative_weight(spec_cfg, tmp_path):
    data = yaml.safe_load(REWARDS_YAML.read_text())
    data["spec_envelope"]["weights"]["rise"] = -1.0
    path = tmp_path / "rewards.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="rise"):
        load_reward_config(path, spec_cfg)


# ---------- violations ----------

def test_violations_match_hand_calculation(rcfg):
    s = _specs(T_r=0.1, T_s=0.4, OS=0.1, A=0.5)  # e_ss_max = 0.005 rad
    m = _m(t_r=0.15, t_s=0.3, OS=0.25, e_ss=0.0075)
    v = violations(m, s, rcfg)
    np.testing.assert_allclose(v[0], [0.5, 0.0, 1.5, 0.5])


def test_overshoot_violation_uses_denominator_floor(rcfg):
    # OS_max below the floor (possible for held-out specs): denominator is the floor, 0.01.
    s = _specs(OS=0.002)
    v = violations(_m(OS=0.012), s, rcfg)
    assert v[0, 2] == pytest.approx((0.012 - 0.002) / 0.01)


def test_meeting_every_spec_exactly_passes(rcfg, graded):
    s = _specs()
    m = _m(t_r=0.1, t_s=0.4, OS=0.1, e_ss=0.005)
    assert passes(m, s, rcfg)[0]
    assert spec_reward(m, s, rcfg)[0] == 1.0
    assert spec_reward(m, s, graded)[0] == 1.0


def test_beating_specs_by_more_gives_no_extra_credit(rcfg, graded):
    s = _specs()
    just = _m(t_r=0.099, t_s=0.39, OS=0.09, e_ss=0.004)
    far = _m(t_r=0.01, t_s=0.05, OS=0.0, e_ss=0.0)
    for c in (rcfg, graded):
        assert spec_reward(just, s, c)[0] == spec_reward(far, s, c)[0] == 1.0


# ---------- pass/fail and graded ----------

def test_pass_fail_gives_zero_for_any_violation(rcfg):
    s = _specs(n=4)
    m = _m(t_r=[0.2, 0.05, 0.05, 0.05], t_s=[0.2, 0.5, 0.2, 0.2], OS=[0.05, 0.05, 0.2, 0.05],
           e_ss=[0.001, 0.001, 0.001, 0.01])
    np.testing.assert_array_equal(spec_reward(m, s, rcfg), [0.0, 0.0, 0.0, 0.0])


def test_graded_sums_weighted_capped_violations(graded):
    s = _specs()
    m = _m(t_r=0.15, t_s=0.3, OS=0.25, e_ss=0.0075)  # v = 0.5, 0, 1.5, 0.5
    assert spec_reward(m, s, graded)[0] == pytest.approx(-2.5)
    w = replace(graded, weights=np.array([2.0, 1.0, 0.5, 1.0]))
    assert spec_reward(m, s, w)[0] == pytest.approx(-(1.0 + 0.75 + 0.5))


def test_graded_caps_each_violation(graded):
    s = _specs()
    m = _m(t_r=10.0, t_s=0.3, OS=0.05, e_ss=0.001)  # v_r = 99
    assert spec_reward(m, s, graded)[0] == pytest.approx(-2.0)


# ---------- failed episodes ----------

@pytest.mark.parametrize("variant", ["pass_fail", "graded"])
def test_diverged_result_gets_r_fail(cfg, rcfg, variant):
    # Real metrics output for a diverged run: spec values are inf. With NaN, Python's
    # max(0, nan) would return 0 and score it as zero violation.
    c = replace(rcfg, variant=variant)
    t = np.arange(2001) * 1e-3
    y = np.atleast_2d(0.5 * (1 - np.exp(-t / 0.05)))
    y[0, 1000:] = np.nan
    m = compute_metrics(t, y, 0.5, np.zeros_like(y), np.zeros_like(y), np.inf)
    assert m.diverged[0] and np.isinf(m.t_r[0])
    with np.errstate(all="raise"):
        r = spec_reward(m, _specs(), c)
    assert r[0] == r_fail(c)


@pytest.mark.parametrize("variant", ["pass_fail", "graded"])
def test_unstable_gains_get_r_fail_even_if_specs_are_met(rcfg, variant):
    c = replace(rcfg, variant=variant)
    m = _m(t_r=0.05, t_s=0.2, OS=0.0, e_ss=0.001)
    assert spec_reward(m, _specs(), c, stable=np.array([False]))[0] == r_fail(c)
    assert not passes(m, _specs(), c, stable=np.array([False]))[0]


def test_hand_shaped_unstable_gets_diverged_penalty(rcfg):
    t = np.linspace(0, 1, 11)
    y = np.ones((1, 11)) * 0.5
    m = _m()
    r = hand_shaped_reward(t, y, m, _specs(), rcfg, stable=np.array([False]))
    assert r[0] == rcfg.hand_shaped.diverged_penalty


@pytest.mark.parametrize("variant", ["pass_fail", "graded"])
def test_unsettled_result_gets_r_fail(rcfg, variant):
    c = replace(rcfg, variant=variant)
    m = _m(t_r=0.05, t_s=2.0, OS=0.0, e_ss=0.001, unsettled=True)
    assert spec_reward(m, _specs(), c)[0] == r_fail(c)


@pytest.mark.parametrize("variant", ["pass_fail", "graded"])
def test_every_non_failed_episode_scores_strictly_above_r_fail(rcfg, variant):
    c = replace(rcfg, variant=variant)
    rng = np.random.default_rng(0)
    n = 20_000
    s = _specs(n)
    # Settled runs with violations from none to enormous, including every term at the cap.
    scale = 10.0 ** rng.uniform(-3, 3, size=(n, 4))
    m = _m(t_r=0.1 * scale[:, 0], t_s=0.4 * scale[:, 1], OS=0.1 * scale[:, 2], e_ss=0.005 * scale[:, 3])
    worst = _m(t_r=1e6, t_s=1e6, OS=1e6, e_ss=1e6)
    r = np.concatenate([spec_reward(m, s, c), spec_reward(worst, _specs(), c)])
    assert np.all(r > r_fail(c))
    assert np.min(r) == reward_floor(c)


def test_nan_in_settled_metrics_is_rejected(rcfg):
    with pytest.raises(ValueError, match="NaN"):
        spec_reward(_m(t_r=np.nan), _specs(), rcfg)


def test_mixed_batch(rcfg, graded):
    s = _specs(n=3)
    m = _m(t_r=[0.05, np.inf, 0.15], t_s=[0.2, np.inf, 0.2], OS=[0.05, np.inf, 0.05],
           e_ss=[0.001, np.inf, 0.001], diverged=np.array([False, True, False]))
    np.testing.assert_array_equal(spec_reward(m, s, rcfg), [1.0, -1.0, 0.0])
    np.testing.assert_allclose(spec_reward(m, s, graded), [1.0, -9.0, -0.5])


# ---------- hand-shaped (B3) ----------

def test_iae_of_first_order_response():
    tau, A = 0.05, 0.5
    t = np.arange(2001) * 1e-3
    y = np.atleast_2d(A * (1 - np.exp(-t / tau)))
    # Trapezoid error is (dt²/12) * integral of |f''| = A dt² / (12 tau) for this response.
    bound = A * 1e-6 / (12 * tau)
    assert iae(t, y, A)[0] == pytest.approx(A * tau * (1 - np.exp(-2.0 / tau)), abs=1.01 * bound)


def test_hand_shaped_matches_formula(rcfg):
    t = np.arange(2001) * 1e-3
    tau, A = 0.05, 0.5
    y = np.atleast_2d(A * (1 - np.exp(-t / tau)))
    m = compute_metrics(t, y, A, np.zeros_like(y), np.zeros_like(y), np.inf)
    s = _specs(T_r=0.1, T_s=0.4, OS=0.1, A=A)
    hs = rcfg.hand_shaped
    expected = -(hs.w_iae * iae(t, y, A)[0] / (A * 0.1) + hs.w_os * 0.0 / 0.1 + hs.w_ts * m.t_s[0] / 0.4)
    assert hand_shaped_reward(t, y, m, s, rcfg)[0] == pytest.approx(expected, rel=1e-12)


def test_hand_shaped_keeps_rewarding_improvement_past_target(rcfg):
    # No hinge: two responses that both meet every spec still get different B3 rewards.
    t = np.arange(2001) * 1e-3
    A = 0.5
    y = np.vstack([A * (1 - np.exp(-t / tau)) for tau in (0.02, 0.01)])
    m = compute_metrics(t, y, A, np.zeros_like(y), np.zeros_like(y), np.inf)
    s = _specs(n=2, T_r=0.1, T_s=0.4, A=A)
    assert np.all(passes(m, s, rcfg))
    r = hand_shaped_reward(t, y, m, s, rcfg)
    assert r[1] > r[0]


def test_hand_shaped_depends_on_spec(rcfg):
    t = np.arange(2001) * 1e-3
    A = 0.5
    y = np.atleast_2d(A * (1 - np.exp(-t / 0.05)))
    m = compute_metrics(t, y, A, np.zeros_like(y), np.zeros_like(y), np.inf)
    loose = hand_shaped_reward(t, y, m, _specs(T_r=0.3, T_s=0.9, A=A), rcfg)
    tight = hand_shaped_reward(t, y, m, _specs(T_r=0.05, T_s=0.2, A=A), rcfg)
    assert loose[0] > tight[0]


def test_hand_shaped_diverged_gets_fixed_penalty(rcfg):
    t = np.arange(2001) * 1e-3
    y = np.atleast_2d(0.5 * np.exp(t * 5))
    m = compute_metrics(t, y, 0.5, np.zeros_like(y), np.zeros_like(y), np.inf)
    assert m.diverged[0]
    with np.errstate(all="raise"):
        r = hand_shaped_reward(t, y, m, _specs(), rcfg)
    assert r[0] == rcfg.hand_shaped.diverged_penalty


def test_original_b3_penalty_sits_above_a_poor_stable_response(rcfg):
    """The recorded B3 defect: -10 is better than a capped-poor but stable reward."""
    t = np.linspace(0.0, 2.0, 21)
    y = np.ones((1, 21)) * 50.0
    m = _m(t_r=10.0, t_s=10.0, OS=10.0, e_ss=1.0)
    poor = hand_shaped_reward(t, y, m, _specs(), rcfg)[0]
    assert poor < rcfg.hand_shaped.diverged_penalty


def test_hand_shaped_fixed_caps_each_term_and_includes_steady_state(rcfg):
    from gaingen.rewards import hand_shaped_fixed_fail, hand_shaped_fixed_reward

    t = np.linspace(0.0, 2.0, 5)
    y = np.ones((1, 5))
    m = _m(t_r=0.05, t_s=0.2, OS=0.0, e_ss=0.001)
    s = _specs()
    hs = rcfg.hand_shaped_fixed
    cap = hs.term_cap
    iae_term = min(hs.w_iae * iae(t, y, s.A)[0] / (abs(s.A[0]) * s.T_r_max[0]), cap)
    os_term = min(hs.w_os * m.overshoot[0] / max(s.OS_max[0], rcfg.os_floor), cap)
    ts_term = min(hs.w_ts * m.t_s[0] / s.T_s_max[0], cap)
    ss_term = min(hs.w_ss * m.e_ss[0] / s.e_ss_max[0], cap)
    expected = -(iae_term + os_term + ts_term + ss_term)
    assert hand_shaped_fixed_reward(t, y, m, s, rcfg)[0] == pytest.approx(expected)
    assert hand_shaped_fixed_fail(rcfg) == -(4.0 * cap) - 1.0
    huge = _m(t_r=1e6, t_s=1e6, OS=1e6, e_ss=1e6)
    capped = hand_shaped_fixed_reward(t, y * 1e6, huge, s, rcfg)[0]
    assert capped == pytest.approx(-4.0 * cap)


def test_hand_shaped_fixed_has_no_hinge(rcfg):
    from gaingen.rewards import hand_shaped_fixed_reward

    t = np.arange(2001) * 1e-3
    A = 0.5
    y = np.vstack([A * (1 - np.exp(-t / tau)) for tau in (0.02, 0.01)])
    m = compute_metrics(t, y, A, np.zeros_like(y), np.zeros_like(y), np.inf)
    s = _specs(n=2, T_r=0.1, T_s=0.4, A=A)
    assert np.all(passes(m, s, rcfg))
    r = hand_shaped_fixed_reward(t, y, m, s, rcfg)
    assert r[1] > r[0]


def test_hand_shaped_fixed_failures_get_the_computed_floor(rcfg):
    from gaingen.rewards import hand_shaped_fixed_fail, hand_shaped_fixed_reward

    t = np.linspace(0.0, 1.0, 5)
    y = np.ones((1, 5))
    fail = hand_shaped_fixed_fail(rcfg)
    assert hand_shaped_fixed_reward(t, y, _m(diverged=True), _specs(), rcfg)[0] == fail
    assert hand_shaped_fixed_reward(t, y, _m(unsettled=True), _specs(), rcfg)[0] == fail
    assert hand_shaped_fixed_reward(t, y, _m(), _specs(), rcfg, stable=np.array([False]))[0] == fail


def test_every_settled_stable_fixed_run_scores_strictly_above_r_fail(rcfg):
    from gaingen.rewards import hand_shaped_fixed_fail, hand_shaped_fixed_reward

    rng = np.random.default_rng(0)
    n = 4_000
    s = _specs(n)
    scale = 10.0 ** rng.uniform(-3, 4, size=(n, 4))
    m = _m(t_r=0.1 * scale[:, 0], t_s=0.4 * scale[:, 1], OS=0.1 * scale[:, 2], e_ss=0.005 * scale[:, 3])
    t = np.linspace(0.0, 2.0, 11)
    y = rng.normal(size=(n, 11)) * scale[:, 0:1] 
    worst = _m(t_r=1e9, t_s=1e9, OS=1e9, e_ss=1e9)
    r = np.concatenate([
        hand_shaped_fixed_reward(t, y, m, s, rcfg),
        hand_shaped_fixed_reward(t, np.ones((1, 11)) * 1e6, worst, _specs(), rcfg),
    ])
    assert np.all(r > hand_shaped_fixed_fail(rcfg))
