import numpy as np
import pytest

from gaingen.baselines.gain_table import (
    bin_loads,
    load_gain_table_config,
    search_reference_rise_time,
)
from tests.conftest import REPO_ROOT


@pytest.fixture
def gcfg():
    return load_gain_table_config(REPO_ROOT / "configs" / "baselines.yaml")


def test_config(gcfg):
    assert gcfg.n_bins == 5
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
