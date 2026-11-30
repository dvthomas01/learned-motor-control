"""Contract for gaingen.adaptive.interfaces: names, signatures, shapes, and types only."""

from __future__ import annotations

import dataclasses
import importlib
import inspect
from pathlib import Path

import numpy as np
import pytest

from gaingen.adaptive import interfaces as api
from gaingen.adaptive.disturbances import DURING_MOVE, TORQUE_STEP, load_disturbance_config
from gaingen.adaptive.randomization import load_randomization_config
from gaingen.config import load_config
from gaingen.rewards import load_reward_config
from gaingen.specs import Specs, load_spec_config

ROOT = Path(__file__).resolve().parents[2]
ADAPTIVE_YAML = ROOT / "configs" / "part_b" / "adaptive.yaml"

SIGNATURES = {
    "simulate_schedule": (
        "gain_schedule", "J_L", "amplitude", "cfg", "rng", "tau_profile", "J_profile",
        "initial_state", "J_consistent", "states_out", "controller_state", "fresh",
        "integrate_last", "i_ff", "previous_gains",
    ),
    "constant_schedule": ("gains", "n"),
    "expand_decisions": ("decisions", "n_samples", "decision_period"),
    "decision_count": ("n_samples", "decision_period"),
    "sample_episode_event": ("spec_T_s_max", "horizon_s", "cfg", "dcfg", "rng"),
    "sample_event": ("spec_T_s_max", "horizon_s", "cfg", "dcfg", "rng", "kind", "timing"),
    "apply_event": ("event", "t", "J_L", "tau_ext"),
    "sample_plant_draws": ("n", "rcfg", "rng"),
    "randomized_config": ("cfg", "draw"),
    "feedforward_current": ("tau_ext_hat", "cfg"),
    "peak_deviation": ("t", "y", "amplitude", "t_d"),
    "recovery_time": ("t", "y", "amplitude", "t_d"),
    "limit_cycle": ("t", "y", "amplitude", "dcfg"),
    "energy_growth": ("energy", "quiet", "dcfg"),
    "intervention_stats": ("proposed", "applied"),
    "segment_stability": ("schedule", "J_profile", "cfg"),
    "episode_outcome": ("resp", "specs", "events", "reward_cfg", "dcfg", "stable", "i_max"),
    "disturbance_pass": ("resp", "specs", "event", "reward_cfg", "dcfg", "stable", "i_max"),
    "certificate_ok": ("gains_prev", "gains_next", "state", "cfg"),
    "project": ("gains_prev", "gains_proposed", "state", "cfg"),
    "decision_time_s": ("decide", "observation", "repeats"),
    "count_simulated_episodes": ("run",),
    "plot_gain_trajectories": ("t", "schedules", "path"),
}

FIELDS = {
    "StepResponse": ("t", "y", "y_meas", "i_cmd", "i_applied", "x_final"),
    "DisturbanceEvent": (
        "kind", "t_d", "timing", "delta_tau", "inertia_factor", "pulse_tau", "pulse_duration_s",
    ),
    "RandomizationConfig": (
        "enabled", "tau_c_factor", "zeta_s", "k_s_factor", "backlash_arcmin", "current_bw_factor",
    ),
    "EpisodeOutcome": (
        "passed", "diverged", "unsettled", "stable", "rise_ok", "settle_ok", "overshoot_ok",
        "e_ss_ok", "peak_ok", "recovery_ok", "peak_deviation", "recovery_time",
    ),
    "CertificateContext": ("plant", "J_L_hat", "certificate", "decision_period"),
}

# Re-exported names and the module each must come from, unchanged.
SOURCES = {
    "simulate_schedule": "gaingen.adaptive.sim",
    "constant_schedule": "gaingen.adaptive.sim",
    "expand_decisions": "gaingen.adaptive.schedule",
    "decision_count": "gaingen.adaptive.schedule",
    "DisturbanceEvent": "gaingen.adaptive.disturbances",
    "DisturbanceConfig": "gaingen.adaptive.disturbances",
    "sample_episode_event": "gaingen.adaptive.disturbances",
    "sample_event": "gaingen.adaptive.disturbances",
    "apply_event": "gaingen.adaptive.disturbances",
    "RandomizationConfig": "gaingen.adaptive.randomization",
    "sample_plant_draws": "gaingen.adaptive.randomization",
    "randomized_config": "gaingen.adaptive.randomization",
    "feedforward_current": "gaingen.adaptive.feedforward",
    "DetectorConfig": "gaingen.adaptive.metrics",
    "EpisodeOutcome": "gaingen.adaptive.metrics",
    "peak_deviation": "gaingen.adaptive.metrics",
    "recovery_time": "gaingen.adaptive.metrics",
    "limit_cycle": "gaingen.adaptive.metrics",
    "energy_growth": "gaingen.adaptive.metrics",
    "intervention_stats": "gaingen.adaptive.metrics",
    "segment_stability": "gaingen.adaptive.metrics",
    "episode_outcome": "gaingen.adaptive.metrics",
    "disturbance_pass": "gaingen.adaptive.criteria",
    "CertificateConfig": "gaingen.adaptive.certificate",
    "StepResponse": "gaingen.sim",
}

# Stubs and where the owning worker implements them.
STUB_HOMES = {
    "certificate_ok": "gaingen.adaptive.certificate",
    "project": "gaingen.adaptive.projection",
    "decision_time_s": "gaingen.adaptive.metrics",
    "count_simulated_episodes": "gaingen.adaptive.metrics",
    "plot_gain_trajectories": "gaingen.adaptive.metrics",
}


def _params(fn) -> tuple[str, ...]:
    return tuple(inspect.signature(getattr(fn, "py_func", fn)).parameters)


def test_every_exported_name_exists():
    missing = [name for name in api.__all__ if not hasattr(api, name)]
    assert missing == []
    assert set(SIGNATURES) | set(FIELDS) | set(SOURCES) <= set(api.__all__)


@pytest.mark.parametrize("name", sorted(SIGNATURES))
def test_signatures_are_frozen(name):
    assert _params(getattr(api, name)) == SIGNATURES[name]


@pytest.mark.parametrize("name", sorted(FIELDS))
def test_dataclass_fields_are_frozen(name):
    cls = getattr(api, name)
    assert dataclasses.is_dataclass(cls)
    assert tuple(f.name for f in dataclasses.fields(cls)) == FIELDS[name]


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_reexports_are_the_existing_objects(name):
    assert getattr(api, name) is getattr(importlib.import_module(SOURCES[name]), name)


@pytest.mark.parametrize("name", sorted(STUB_HOMES))
def test_stubs_raise_until_implemented_and_implementations_keep_the_signature(name):
    stub = getattr(api, name)
    if stub.__module__ == api.__name__:
        args = [None] * len(SIGNATURES[name])
        with pytest.raises(NotImplementedError):
            stub(*args)
    try:
        home = importlib.import_module(STUB_HOMES[name])
    except ModuleNotFoundError:
        return
    if hasattr(home, name):
        assert _params(getattr(home, name)) == SIGNATURES[name]


@pytest.fixture(scope="module")
def cfg():
    return load_config(ROOT / "configs" / "plant.yaml")


def test_simulate_schedule_shapes_and_types(cfg):
    batch, n = 2, cfg.sim.n_steps + 1
    period = 20
    decisions = np.tile(np.array([[20.0, 5.0, 1.5]]), (batch, api.decision_count(n, period), 1))
    schedule = api.expand_decisions(decisions, n, period)
    assert schedule.shape == (batch, n, 3)
    resp, ctrl = api.simulate_schedule(schedule, np.array([0.05, 0.1]), 0.4, cfg)
    assert isinstance(resp, api.StepResponse)
    assert resp.t.shape == (n,)
    for field in ("y", "y_meas", "i_cmd", "i_applied"):
        assert getattr(resp, field).shape == (batch, n)
        assert getattr(resp, field).dtype == np.float64
    assert isinstance(ctrl, np.ndarray) and ctrl.shape[0] == batch


def test_events_profiles_draws_and_feedforward_shapes(cfg):
    t = np.arange(cfg.sim.n_steps + 1) * cfg.sim.dt_control
    event = api.DisturbanceEvent(TORQUE_STEP, 0.1, DURING_MOVE, 0.2, 1.0, 0.0, 0.0)
    J_profile, tau_profile = api.apply_event(event, t, 0.05, 0.0)
    assert J_profile.shape == t.shape and tau_profile.shape == t.shape
    rcfg = load_randomization_config(ADAPTIVE_YAML)
    draws = api.sample_plant_draws(3, rcfg, np.random.default_rng(0))
    assert isinstance(draws, dict) and all(np.shape(v) == (3,) for v in draws.values())
    one = {k: float(v[0]) for k, v in draws.items()}
    assert isinstance(api.randomized_config(cfg, one), api.Config)
    i_ff = api.feedforward_current(np.array([0.1, -0.2]), cfg)
    assert np.shape(i_ff) == (2,)


def test_pass_rule_returns_per_row_bools(cfg):
    batch, n = 2, cfg.sim.n_steps + 1
    schedule = api.constant_schedule(np.array([[20.0, 5.0, 1.5], [20.0, 5.0, 1.5]]), n)
    resp, _ = api.simulate_schedule(schedule, np.array([0.05, 0.1]), 0.4, cfg)
    specs = Specs(
        T_r_max=np.full(batch, 0.2), T_s_max=np.full(batch, 0.4), OS_max=np.full(batch, 0.2),
        A=np.full(batch, 0.4), e_ss_max=np.full(batch, 0.004),
    )
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    reward_cfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    dcfg = load_disturbance_config(ADAPTIVE_YAML)
    stable = np.ones(batch, dtype=bool)
    out = api.episode_outcome(resp, specs, [None, None], reward_cfg, dcfg, stable, cfg.plant.i_max)
    assert isinstance(out, api.EpisodeOutcome)
    for field in FIELDS["EpisodeOutcome"]:
        assert np.shape(getattr(out, field)) == (batch,)
    assert out.passed.dtype == bool
    passed = api.disturbance_pass(resp, specs, None, reward_cfg, dcfg, stable, cfg.plant.i_max)
    assert passed.shape == (batch,) and passed.dtype == bool
