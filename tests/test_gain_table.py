import numpy as np
import pytest

from gaingen.baselines.gain_table import (
    GainTable,
    bin_loads,
    build_table,
    load_gain_table_config,
    search_reference_rise_time,
)
from gaingen.baselines.oracle import OracleBudget, load_oracle_config
from gaingen.rewards import load_reward_config
from gaingen.specs import Specs, load_spec_config
from tests.conftest import REPO_ROOT


@pytest.fixture
def gcfg():
    return load_gain_table_config(REPO_ROOT / "configs" / "baselines.yaml")


def test_config(gcfg):
    assert gcfg.n_bins == 10
    assert gcfg.n_bins_candidates == (5, 7, 10)
    assert (gcfg.T_r_start, gcfg.T_s_center, gcfg.OS_max, gcfg.A) == (0.09, 0.4, 0.13, 0.57)
    assert gcfg.step_ratio == 1.05
    assert gcfg.extra_steps == 1


def test_bin_loads_are_log_spaced_edges_and_centers(cfg):
    lo, center, hi = bin_loads(cfg, 5)
    edges = np.geomspace(cfg.load.J_L_train_min, cfg.load.J_L_train_max, 6)
    np.testing.assert_allclose(lo, edges[:-1])
    np.testing.assert_allclose(hi, edges[1:])
    np.testing.assert_allclose(center, np.sqrt(edges[:-1] * edges[1:]))


def _fake(threshold_by_load):
    """Load j passes when T_r >= threshold_by_load[j]. Records every call."""
    calls = []

    def feasible(T_r, T_s, loads):
        calls.append((T_r, T_s, tuple(loads)))
        return np.array([T_r >= threshold_by_load[j] - 1e-12 for j in loads])

    return feasible, calls


def test_search_stops_at_first_all_pass_and_adds_margin_steps():
    loads = np.array([1.0, 2.0, 3.0])
    feasible, calls = _fake({1.0: 0.0, 2.0: 0.1, 3.0: 0.12})
    res = search_reference_rise_time(feasible, loads, T_r_start=0.09, T_s_center=0.4, settle_ratio=2.0,
                                     step_ratio=1.05, extra_steps=1, T_r_limit=0.4)
    steps = 0.09 * 1.05 ** np.arange(len(res.trace))
    np.testing.assert_allclose([r.T_r for r in res.trace], steps)
    first = next(i for i, s in enumerate(steps) if s >= 0.12 - 1e-12)
    assert len(res.trace) == first + 1           # stops at the first all-pass value
    assert res.first_pass_T_r == pytest.approx(steps[first])
    assert res.T_r == pytest.approx(steps[first] * 1.05)
    assert res.binding_loads == (3.0,)           # loads that passed only at the final step
    assert all(not np.all(r.passed) for r in res.trace[:-1])


def test_search_settling_rule():
    feasible, calls = _fake({1.0: 0.25})
    res = search_reference_rise_time(feasible, np.array([1.0]), T_r_start=0.09, T_s_center=0.4,
                                     settle_ratio=2.0, step_ratio=1.05, extra_steps=1, T_r_limit=0.4)
    for T_r, T_s, _ in calls:
        assert T_s == pytest.approx(max(0.4, 2.0 * T_r))
    assert res.T_s == pytest.approx(max(0.4, 2.0 * res.T_r))


def test_search_raises_if_nothing_passes_below_limit():
    feasible, _ = _fake({1.0: 1.0})
    with pytest.raises(RuntimeError, match="no T_r_max"):
        search_reference_rise_time(feasible, np.array([1.0]), T_r_start=0.09, T_s_center=0.4, settle_ratio=2.0,
                                   step_ratio=1.05, extra_steps=1, T_r_limit=0.4)


def test_search_rejects_margin_beyond_limit():
    feasible, _ = _fake({1.0: 0.395})
    with pytest.raises(RuntimeError, match="limit"):
        search_reference_rise_time(feasible, np.array([1.0]), T_r_start=0.09, T_s_center=0.4, settle_ratio=2.0,
                                   step_ratio=1.05, extra_steps=1, T_r_limit=0.4)


# ---------- table ----------

def _table():
    edges = np.array([0.01, 0.1, 1.0])
    gains = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    return GainTable(edges=edges, gains=gains)


def test_lookup_picks_containing_bin_and_nearest_outside():
    t = _table()
    J = np.array([0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0])
    np.testing.assert_array_equal(t.bin_index(J), [0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(t.lookup(J)[2], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(t.lookup(J)[4], [10.0, 20.0, 30.0])


def test_lookup_rejects_bad_loads():
    with pytest.raises(ValueError):
        _table().lookup(np.array([0.0]))


def test_table_rejects_inconsistent_shapes():
    with pytest.raises(ValueError):
        GainTable(edges=np.array([0.01, 0.1]), gains=np.ones((2, 3)))
    with pytest.raises(ValueError):
        GainTable(edges=np.array([0.1, 0.01, 1.0]), gains=np.ones((2, 3)))


def test_table_yaml_roundtrip(tmp_path):
    t = _table()
    p = tmp_path / "table.yaml"
    t.save(p, meta={"commit": "abc"})
    u = GainTable.load(p)
    np.testing.assert_array_equal(u.edges, t.edges)
    np.testing.assert_array_equal(u.gains, t.gains)


def test_build_table_tunes_each_bin_for_its_worst_load(cfg):
    spec_cfg = load_spec_config(REPO_ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(REPO_ROOT / "configs" / "rewards.yaml", spec_cfg)
    ocfg = load_oracle_config(REPO_ROOT / "configs" / "baselines.yaml")
    s = Specs(T_r_max=np.array([0.4]), T_s_max=np.array([1.0]), OS_max=np.array([0.25]),
              A=np.array([0.5]), e_ss_max=np.array([0.005]))
    budget = OracleBudget(popsize=8, max_generations=10, restarts=1, sigma0=0.3)
    from gaingen.baselines.gain_table import bin_tuning_loads
    from gaingen.splits import load_split_config
    table, results = build_table(cfg, spec_cfg, rcfg, ocfg.m_cap, budget, s, n_bins=2,
                                 rng=np.random.default_rng(0))
    lo, _, hi = bin_loads(cfg, 2)
    np.testing.assert_allclose(table.edges, np.append(lo, hi[-1]))
    assert table.gains.shape == (2, 3)
    pts = bin_tuning_loads(cfg, 2, load_split_config())
    for b, r in enumerate(results):
        assert r.per_load_objective.shape == (len(pts[b]),)
        np.testing.assert_array_equal(table.gains[b], r.gains)
