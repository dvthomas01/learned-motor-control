"""Section 5.4 cost and practicality metrics: decision time, episode counting, gain plots."""

from __future__ import annotations

import importlib
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

import gaingen.adaptive.sim as adaptive_sim
import gaingen.env as env
import gaingen.sim as base_sim
from gaingen.adaptive import metrics
from gaingen.adaptive.rollout import rollout_fixed, rollout_law
from gaingen.adaptive.sim import constant_schedule
from gaingen.config import load_config

ROOT = Path(__file__).resolve().parents[2]
GAINS = np.array([[20.0, 5.0, 1.5]])


@pytest.fixture(scope="module")
def cfg():
    return load_config(ROOT / "configs" / "plant.yaml")


def _schedule(cfg, batch):
    return constant_schedule(np.repeat(GAINS, batch, axis=0), cfg.sim.n_steps + 1)


# --- decision_time_s ---------------------------------------------------------


def test_decision_time_is_the_median_of_timed_calls_after_one_warmup(monkeypatch):
    clock = [0.0]  # s, advanced only by decide, so the result is exact
    durations = iter([0.05, 0.004, 0.002, 0.001, 0.003, 0.03])  # warm-up, then 5 timed calls
    calls = []

    def decide(obs):
        calls.append(obs.shape)
        clock[0] += next(durations)
        return np.ones((1, 3))

    monkeypatch.setattr(metrics.time, "perf_counter", lambda: clock[0])
    out = metrics.decision_time_s(decide, np.zeros((1, 7)), 5)
    assert calls == [(1, 7)] * 6
    np.testing.assert_allclose(out, 0.003, rtol=1e-12)  # median of the 5 timed calls


def test_decision_time_measures_real_wall_time():
    out = metrics.decision_time_s(lambda obs: (time.sleep(0.002), np.ones((1, 3)))[1], np.zeros((1, 7)), 3)
    assert out >= 0.002


def test_decision_time_rejects_bad_inputs():
    good = lambda obs: np.ones((1, 3))  # noqa: E731
    with pytest.raises(ValueError):
        metrics.decision_time_s(good, np.zeros((2, 7)), 3)
    with pytest.raises(ValueError):
        metrics.decision_time_s(good, np.zeros((1, 7)), 0)
    with pytest.raises(ValueError):
        metrics.decision_time_s(lambda obs: np.ones((1, 2)), np.zeros((1, 7)), 3)


# --- count_simulated_episodes ------------------------------------------------


def test_counts_rows_through_each_home_module(cfg):
    def run():
        base_sim.simulate_step(np.repeat(GAINS, 3, axis=0), np.full(3, 0.05), 0.4, cfg)
        adaptive_sim.simulate_schedule(_schedule(cfg, 2), np.full(2, 0.05), 0.4, cfg)
        return "ok"

    result, count = metrics.count_simulated_episodes(run)
    assert (result, count) == ("ok", 5)


def test_counts_calls_through_names_imported_elsewhere(cfg):
    # env and the oracle bind simulate_step by name; rollout binds simulate_schedule.
    def run():
        env.call_simulate_step(np.repeat(GAINS, 4, axis=0), np.full(4, 0.05), 0.4, cfg, None)
        rollout_fixed(GAINS[0], 0.05, 0.4, 0.0, None, cfg)

    _, count = metrics.count_simulated_episodes(run)
    assert count == 5


def test_counts_function_local_imports_and_modules_imported_during_run(cfg, tmp_path, monkeypatch):
    source = textwrap.dedent(
        """
        import numpy as np
        from gaingen.sim import simulate_step

        def at_import_time(cfg):
            return simulate_step(np.array([[20.0, 5.0, 1.5]] * 2), np.full(2, 0.05), 0.4, cfg)

        def local_import(cfg):
            from gaingen.adaptive.sim import simulate_schedule, constant_schedule
            s = constant_schedule(np.array([[20.0, 5.0, 1.5]]), cfg.sim.n_steps + 1)
            return simulate_schedule(s, np.array([0.05]), 0.4, cfg)
        """
    )
    (tmp_path / "late_caller_mod.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "late_caller_mod", raising=False)

    def run():
        mod = importlib.import_module("late_caller_mod")
        mod.at_import_time(cfg)
        mod.local_import(cfg)

    _, count = metrics.count_simulated_episodes(run)
    assert count == 3
    assert sys.modules["late_caller_mod"].simulate_step is base_sim.simulate_step
    assert not hasattr(base_sim.simulate_step, "__wrapped__")


def test_a_chunked_law_rollout_counts_as_one_episode(cfg):
    # rollout_law calls simulate_schedule once per decision; continued chunks
    # (fresh=False) are the same episode.
    action = np.zeros(5)
    _, count = metrics.count_simulated_episodes(
        lambda: rollout_law(action, 0.05, 0.4, 0.2, 0.0, None, cfg, 20, 0.0, False, None)
    )
    assert count == 1


def test_counts_tuning_and_oracle_calls(cfg):
    from gaingen.baselines import oracle

    # The oracle reaches the simulator through gaingen.env.call_simulate_step.
    assert oracle.call_simulate_step is env.call_simulate_step

    _, count = metrics.count_simulated_episodes(
        lambda: oracle.call_simulate_step(np.repeat(GAINS, 6, axis=0), np.full(6, 0.05), 0.4, cfg, None)
    )
    assert count == 6


def test_restores_the_originals_and_counts_nothing_afterwards(cfg):
    before_step, before_sched = base_sim.simulate_step, adaptive_sim.simulate_schedule
    before_env = env.simulate_step

    metrics.count_simulated_episodes(lambda: None)
    assert base_sim.simulate_step is before_step
    assert adaptive_sim.simulate_schedule is before_sched
    assert env.simulate_step is before_env


def test_restores_the_originals_when_run_raises(cfg):
    before = base_sim.simulate_step

    def run():
        base_sim.simulate_step(GAINS, np.array([0.05]), 0.4, cfg)
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        metrics.count_simulated_episodes(run)
    assert base_sim.simulate_step is before
    assert env.simulate_step is before


def test_nested_counters_each_see_their_own_calls(cfg):
    def inner():
        base_sim.simulate_step(np.repeat(GAINS, 2, axis=0), np.full(2, 0.05), 0.4, cfg)
        return "inner"

    def outer():
        base_sim.simulate_step(GAINS, np.array([0.05]), 0.4, cfg)
        return metrics.count_simulated_episodes(inner)

    (inner_result, inner_count), outer_count = metrics.count_simulated_episodes(outer)
    assert (inner_result, inner_count) == ("inner", 2)
    assert outer_count == 3


def test_nested_counter_started_first_with_work_after_it(cfg):
    # Both counters hold equal values when the inner one ends; the outer must survive.
    def outer():
        _, inner_count = metrics.count_simulated_episodes(lambda: None)
        base_sim.simulate_step(GAINS, np.array([0.05]), 0.4, cfg)
        return inner_count

    inner_count, outer_count = metrics.count_simulated_episodes(outer)
    assert (inner_count, outer_count) == (0, 1)
    assert not hasattr(base_sim.simulate_step, "__wrapped__")


def test_counted_results_are_unchanged(cfg):
    plain = base_sim.simulate_step(GAINS, np.array([0.05]), 0.4, cfg)
    counted, _ = metrics.count_simulated_episodes(
        lambda: base_sim.simulate_step(GAINS, np.array([0.05]), 0.4, cfg)
    )
    np.testing.assert_array_equal(plain.y, counted.y)


# --- plot_gain_trajectories --------------------------------------------------


def test_plot_writes_the_file_with_one_line_per_method_per_gain(cfg, tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    saved = []
    real_savefig = Figure.savefig

    def spy(self, *args, **kwargs):
        saved.append(self)
        return real_savefig(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", spy)

    n = 50
    t = np.arange(n) * 1e-3
    fixed = np.repeat(GAINS, n, axis=0)
    adaptive = fixed * np.linspace(1.0, 2.0, n)[:, None]
    path = tmp_path / "sub" / "gains.png"

    out = metrics.plot_gain_trajectories(t, {"B-fixed": fixed, "ours": adaptive}, path)
    assert out == path and path.stat().st_size > 0

    assert len(saved) == 1
    fig = saved[0]
    axes = fig.axes
    assert [ax.get_ylabel().split()[0] for ax in axes] == ["K_p", "K_i", "K_d"]
    for col, ax in enumerate(axes):
        labels = [line.get_label() for line in ax.get_lines()]
        assert labels == ["B-fixed", "ours"]
        np.testing.assert_array_equal(ax.get_lines()[1].get_ydata(), adaptive[:, col])
        np.testing.assert_array_equal(ax.get_lines()[0].get_xdata(), t)
    assert not plt.fignum_exists(fig.number)  # closed after saving


def test_plot_rejects_bad_shapes(tmp_path):
    t = np.arange(5) * 1e-3
    with pytest.raises(ValueError):
        metrics.plot_gain_trajectories(t, {"a": np.ones((4, 3))}, tmp_path / "x.png")
    with pytest.raises(ValueError):
        metrics.plot_gain_trajectories(t, {"a": np.ones((5, 2))}, tmp_path / "x.png")
    with pytest.raises(ValueError):
        metrics.plot_gain_trajectories(t, {}, tmp_path / "x.png")
