from dataclasses import replace

import numpy as np
import pytest

from gaingen.baselines.oracle import (
    OracleBudget,
    X0_LIMIT,
    evaluate,
    load_oracle_config,
    margins,
    oracle_objective,
    restart_starts,
    rule_action,
    tune,
    unstable_search_score,
)
from gaingen.controller import gains_from_normalized, normalized_from_gains
from gaingen.rewards import load_reward_config, r_fail, spec_reward
from gaingen.metrics import StepMetrics
from gaingen.specs import Specs, load_spec_config
from tests.conftest import REPO_ROOT

SMALL = OracleBudget(popsize=8, max_generations=15, restarts=2, sigma0=0.3)


@pytest.fixture
def spec_cfg(cfg):
    return load_spec_config(REPO_ROOT / "configs" / "specs.yaml", cfg)


@pytest.fixture
def rcfg(spec_cfg):
    return load_reward_config(REPO_ROOT / "configs" / "rewards.yaml", spec_cfg)


@pytest.fixture
def ocfg():
    return load_oracle_config(REPO_ROOT / "configs" / "baselines.yaml")


def _specs(n=1, T_r=0.1, T_s=0.4, OS=0.1, A=0.5):
    return Specs(T_r_max=np.full(n, T_r), T_s_max=np.full(n, T_s), OS_max=np.full(n, OS),
                 A=np.full(n, A), e_ss_max=np.full(n, 0.01 * A))


def _m(t_r, t_s, OS, e_ss, diverged=False, unsettled=False):
    n = len(np.atleast_1d(t_r))
    a = lambda v: np.broadcast_to(np.atleast_1d(np.asarray(v, dtype=float)), n).copy()
    b = lambda v: np.broadcast_to(np.atleast_1d(v), n).copy()
    z = np.zeros(n)
    return StepMetrics(t_r=a(t_r), t_s=a(t_s), overshoot=a(OS), e_ss=a(e_ss), diverged=b(diverged),
                       unsettled=b(unsettled), never_rose=b(False), sat_frac=z, effort=z, i_peak=z)


# ---------- config ----------

def test_config_defaults(ocfg):
    assert ocfg.budget == OracleBudget(popsize=16, max_generations=60, restarts=3, sigma0=0.3)
    assert ocfg.validation_budget == OracleBudget(popsize=32, max_generations=100, restarts=5, sigma0=0.3)
    assert ocfg.m_cap == 1.0


# ---------- objective ----------

def test_margins_use_violation_normalization(rcfg):
    s = _specs(T_r=0.1, T_s=0.4, OS=0.1, A=0.5)  # e_ss_max = 0.005
    mg = margins(_m(0.05, 0.3, 0.025, 0.004), s, rcfg)
    np.testing.assert_allclose(mg[0], [0.5, 0.25, 0.75, 0.2])


def test_margin_uses_overshoot_floor(rcfg):
    s = _specs(OS=0.002)
    assert margins(_m(0.05, 0.3, 0.0, 0.0), s, rcfg)[0, 2] == pytest.approx(0.002 / 0.01)


def test_passing_objective_is_one_plus_capped_min_margin(rcfg):
    s = _specs(n=2)
    m = _m([0.05, 0.0], [0.3, 0.0], [0.025, 0.0], [0.004, 0.0])
    np.testing.assert_allclose(oracle_objective(m, s, rcfg, m_cap=1.0), [1.2, 2.0])
    np.testing.assert_allclose(oracle_objective(m, s, rcfg, m_cap=0.5), [1.2, 1.5])


def test_failing_objective_is_graded_reward(rcfg):
    s = _specs(n=3)
    m = _m([0.15, 0.05, 0.05], [0.3, 2.0, np.inf], [0.25, 0.0, np.inf], [0.0075, 0.0, np.inf],
           diverged=np.array([False, False, True]), unsettled=np.array([False, True, False]))
    graded = replace(rcfg, variant="graded")
    np.testing.assert_allclose(oracle_objective(m, s, rcfg, m_cap=1.0), spec_reward(m, s, graded))
    assert np.all(oracle_objective(m, s, rcfg, m_cap=1.0) < 1.0)


def test_unstable_search_score_slopes_toward_the_unit_circle(rcfg):
    # Oracle/B2 only. RL rewards stay a flat r_fail (see test_rewards).
    floor = r_fail(replace(rcfg, variant="graded"))
    R = np.array([1.0, 1.2, 3.0])
    np.testing.assert_allclose(unstable_search_score(R, rcfg), [floor, floor - 0.2, floor - 1.0])
    assert unstable_search_score(R, rcfg)[1] > unstable_search_score(R, rcfg)[2]


def test_evaluate_unstable_row_uses_the_radius_slope(cfg, rcfg):
    s = _specs(T_r=0.133, T_s=0.4, OS=0.13, A=0.57)
    gains = np.array([[88.19355441661008, 0.033220499921394704, 2.325335445541761]])
    obj, _, rad = evaluate(normalized_from_gains(gains, cfg.gain_ranges), s, np.array([0.05]), cfg, rcfg, 1.0)
    assert rad.full[0, 0] > 1.0
    worse = np.maximum(rad.pd, rad.full)
    assert obj[0, 0] == pytest.approx(unstable_search_score(worse[0], rcfg)[0])
    assert obj[0, 0] < r_fail(replace(rcfg, variant="graded"))


def test_objective_orders_any_pass_above_any_fail(rcfg):
    barely_pass = _m([0.1], [0.4], [0.1], [0.005])
    barely_fail = _m([0.1001], [0.4], [0.1], [0.005])
    assert oracle_objective(barely_pass, _specs(), rcfg, 1.0)[0] == 1.0
    assert oracle_objective(barely_fail, _specs(), rcfg, 1.0)[0] < 0.0


# ---------- tuning ----------

def test_rule_action_maps_to_rigid_rule_gains_inside_box(cfg):
    w = 18.0
    a = rule_action(cfg, J_L=0.05, bandwidth=w)
    assert a.shape == (3,) and np.all(np.abs(a) < 1.0)
    g = gains_from_normalized(a[None], cfg.gain_ranges)[0]
    J = 0.05 + cfg.plant.J_m_reflected
    k_a = cfg.plant.torque_per_amp
    K_p = J * w**2 / k_a
    np.testing.assert_allclose(g, [K_p, K_p * w / cfg.gain_rule.integral_ratio,
                                   2 * cfg.gain_rule.damping_ratio * J * w / k_a], rtol=1e-9)


def test_rule_action_is_clipped_into_box(cfg):
    a = rule_action(cfg, J_L=cfg.load.J_L_train_max, bandwidth=1e4)
    assert np.all(np.abs(a) < 1.0)


def test_oracle_passes_a_loose_spec_at_nominal_load(cfg, spec_cfg, rcfg, ocfg):
    s = _specs(T_r=0.4, T_s=1.0, OS=0.25, A=0.5)
    res = tune(s, np.array([0.05]), cfg, spec_cfg, rcfg, ocfg.m_cap, SMALL, np.random.default_rng(0))
    assert res.passed
    assert res.objective > 1.0
    assert np.all(np.abs(res.action) <= 1.0)
    np.testing.assert_allclose(res.gains, gains_from_normalized(res.action[None], cfg.gain_ranges)[0])


def test_oracle_is_seeded(cfg, spec_cfg, rcfg, ocfg):
    s = _specs()
    a = tune(s, np.array([0.05]), cfg, spec_cfg, rcfg, ocfg.m_cap, SMALL, np.random.default_rng(1))
    b = tune(s, np.array([0.05]), cfg, spec_cfg, rcfg, ocfg.m_cap, SMALL, np.random.default_rng(1))
    np.testing.assert_array_equal(a.action, b.action)
    assert a.objective == b.objective


def test_oracle_reports_every_restart(cfg, spec_cfg, rcfg, ocfg):
    res = tune(_specs(), np.array([0.05]), cfg, spec_cfg, rcfg, ocfg.m_cap, SMALL, np.random.default_rng(2))
    assert len(res.restart_objectives) == SMALL.restarts
    assert res.objective == max(res.restart_objectives)
    assert res.passed == any(o >= 1.0 for o in res.restart_objectives)


def test_multi_load_objective_is_worst_case(cfg, spec_cfg, rcfg, ocfg):
    # Tuning for several loads scores each candidate by its worst load.
    s = _specs(T_r=0.4, T_s=1.0, OS=0.25, A=0.5)
    loads = np.array([0.03, 0.05, 0.08])
    res = tune(s, loads, cfg, spec_cfg, rcfg, ocfg.m_cap, SMALL, np.random.default_rng(3))
    assert res.per_load_objective.shape == (3,)
    assert res.objective == pytest.approx(np.min(res.per_load_objective))


def test_unreachable_spec_is_not_passed(cfg, spec_cfg, rcfg, ocfg):
    # 1 ms rise time at the heaviest load is far beyond the current limit.
    s = _specs(T_r=0.001, T_s=0.002, OS=0.01, A=1.5)
    res = tune(s, np.array([0.5]), cfg, spec_cfg, rcfg, ocfg.m_cap, SMALL, np.random.default_rng(4))
    assert not res.passed
    assert res.objective < 1.0


def test_restart_starts_default_is_rule_then_random():
    rng = np.random.default_rng(0)
    rule = np.array([0.1, -0.2, 0.3])
    budget = OracleBudget(popsize=4, max_generations=2, restarts=3, sigma0=0.3)
    starts = restart_starts(budget, rule, rng, extra_starts=None)
    assert len(starts) == 3
    np.testing.assert_array_equal(starts[0], rule)
    assert starts[1].shape == (3,)
    assert not np.allclose(starts[1], rule)
    assert np.all(np.abs(np.stack(starts)) < 1.0)


def test_restart_starts_appends_clipped_extra_after_budget():
    rng = np.random.default_rng(1)
    rule = np.array([0.1, -0.2, 0.3])
    extra = np.array([[0.5, 0.5, 0.5], [2.0, -2.0, 0.0], rule])
    budget = OracleBudget(popsize=4, max_generations=2, restarts=2, sigma0=0.3)
    starts = restart_starts(budget, rule, rng, extra_starts=extra)
    assert len(starts) == 5
    np.testing.assert_array_equal(starts[0], rule)
    np.testing.assert_allclose(starts[2], extra[0])
    np.testing.assert_allclose(starts[3], [X0_LIMIT, -X0_LIMIT, 0.0])
    np.testing.assert_allclose(starts[4], rule)


def test_tune_extra_starts_lengthens_restart_list(cfg, spec_cfg, rcfg, ocfg):
    extra = np.array([[0.0, 0.0, 0.0]])
    res = tune(
        _specs(T_r=0.4, T_s=1.0, OS=0.25, A=0.5),
        np.array([0.05]),
        cfg, spec_cfg, rcfg, ocfg.m_cap, SMALL,
        np.random.default_rng(5),
        extra_starts=extra,
    )
    assert len(res.restart_objectives) == SMALL.restarts + 1


def test_tune_stop_at_pass_can_end_after_a_warmstart(cfg, spec_cfg, rcfg, ocfg):
    extra = np.array([[0.0, 0.0, 0.0]])
    res = tune(
        _specs(T_r=0.4, T_s=1.0, OS=0.25, A=0.5),
        np.array([0.05]),
        cfg, spec_cfg, rcfg, ocfg.m_cap, SMALL,
        np.random.default_rng(6),
        extra_starts=extra,
        stop_at_pass=True,
    )
    assert res.passed
    assert len(res.restart_objectives) <= SMALL.restarts + 1


def test_evaluate_pass_matches_score_gains(cfg, rcfg):
    """Tagging (objective >= 1 after stability replacement) and eval use the same pass."""
    from gaingen.env import score_gains

    rng = np.random.default_rng(0)
    n = 24
    actions = rng.uniform(-1.0, 1.0, (n, 3))
    loads = np.array([0.05])
    s1 = _specs(n=1, T_r=0.2, T_s=0.5, OS=0.15, A=0.5)
    obj, _, _ = evaluate(actions, s1, loads, cfg, rcfg, 1.0)
    gains = gains_from_normalized(actions, cfg.gain_ranges)
    specs = _specs(n=n, T_r=0.2, T_s=0.5, OS=0.15, A=0.5)
    _, _, _, _, _, passed, _ = score_gains(cfg, rcfg, specs, np.full(n, 0.05), gains)
    np.testing.assert_array_equal(obj[:, 0] >= 1.0, np.asarray(passed, dtype=bool))
