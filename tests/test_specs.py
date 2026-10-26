import copy
import re

import numpy as np
import pytest
import yaml

from gaingen.specs import Specs, bang_bang_time, is_feasible, load_spec_config, sample_specs
from tests.conftest import REPO_ROOT

SPECS_YAML = REPO_ROOT / "configs" / "specs.yaml"


@pytest.fixture
def spec_cfg(cfg):
    return load_spec_config(SPECS_YAML, cfg)


@pytest.fixture
def raw_specs():
    return yaml.safe_load(SPECS_YAML.read_text())


@pytest.fixture
def write_specs(tmp_path):
    def _write(data):
        path = tmp_path / "specs.yaml"
        path.write_text(yaml.safe_dump(data))
        return path

    return _write


# ---------- derived ranges ----------

def test_ranges_derived_from_plant_match_dami_values(spec_cfg):
    r = spec_cfg.ranges
    assert (r.T_r_max_lo, r.T_r_max_hi) == pytest.approx((0.02, 0.4), rel=1e-12)
    assert (r.T_s_max_lo, r.T_s_max_hi) == pytest.approx((0.04, 1.0), rel=1e-12)
    assert (r.OS_max_lo, r.OS_max_hi) == pytest.approx((0.01, 0.25), rel=1e-12)
    assert (r.A_lo, r.A_hi) == pytest.approx((0.2, 1.6), rel=1e-12)
    assert spec_cfg.e_ss_fraction == pytest.approx(0.01)


def test_amplitude_ceiling_is_saturated_move_within_slowest_rise_spec(cfg, spec_cfg):
    # Unrounded: a_max * T_r_max_hi^2 / 4 = 1.619 rad at J_L max; rounds down to 1.6.
    assert bang_bang_time(cfg, cfg.load.J_L_train_max, spec_cfg.ranges.A_hi) <= spec_cfg.ranges.T_r_max_hi


def test_amplitude_ceiling_follows_current_limit(cfg, raw_specs, write_specs):
    # Halving i_max halves the max acceleration: 1.619 -> 0.8095 rad, rounds down to 0.80.
    from dataclasses import replace

    weak = replace(cfg, plant=replace(cfg.plant, i_max=5.0))
    assert load_spec_config(write_specs(raw_specs), weak).ranges.A_hi == pytest.approx(0.80)


def test_settling_floor_is_ratio_times_rise_floor(spec_cfg):
    r = spec_cfg.ranges
    assert r.T_s_max_lo == pytest.approx(spec_cfg.settle_to_rise_ratio * r.T_r_max_lo, rel=1e-12)


def test_rise_time_range_follows_bandwidth_range(cfg, raw_specs, write_specs):
    # bandwidth_min 4 rad/s: slowest rise time 1.8 / 4 = 0.45 s, rounds up to 0.5.
    from dataclasses import replace

    slower = replace(cfg, gain_rule=replace(cfg.gain_rule, bandwidth_min=4.0))
    r = load_spec_config(write_specs(raw_specs), slower).ranges
    assert r.T_r_max_hi == pytest.approx(0.5)


def test_settling_floor_tracks_slower_bandwidth_ceiling(cfg, raw_specs, write_specs):
    # bandwidth_max 60 rad/s: T_r_max lower 0.03 s, so T_s_max lower becomes 0.06 s.
    from dataclasses import replace

    slower = replace(cfg, gain_rule=replace(cfg.gain_rule, bandwidth_max=60.0))
    r = load_spec_config(write_specs(raw_specs), slower).ranges
    assert r.T_s_max_lo == pytest.approx(0.06)


def test_rejects_horizon_too_short_for_slowest_rise_spec(cfg, raw_specs, write_specs):
    # Horizon 1.4 s: T_s_max upper 0.7 s < 2 * T_r_max upper 0.8 s, so slow-rise specs have no T_s_max.
    from dataclasses import replace

    short = replace(cfg, sim=replace(cfg.sim, horizon_s=1.4))
    with pytest.raises(ValueError, match="horizon"):
        load_spec_config(write_specs(raw_specs), short)


def test_settling_ceiling_follows_horizon(cfg, raw_specs, write_specs):
    from dataclasses import replace

    longer = replace(cfg, sim=replace(cfg.sim, horizon_s=4.0))
    assert load_spec_config(write_specs(raw_specs), longer).ranges.T_s_max_hi == pytest.approx(2.0)


def test_amplitude_floor_follows_friction(cfg, raw_specs, write_specs):
    # Doubling tau_c doubles the deadband at nominal load: A floor 0.126 -> 0.252, rounds up to 0.3.
    from dataclasses import replace

    sticky = replace(cfg, plant=replace(cfg.plant, tau_c=0.1))
    assert load_spec_config(write_specs(raw_specs), sticky).ranges.A_lo == pytest.approx(0.3)


def test_rejects_amplitude_range_inverted_by_plant(cfg, raw_specs, write_specs):
    # Very high friction pushes the deadband-derived A floor above the saturation-derived ceiling.
    from dataclasses import replace

    sticky = replace(cfg, plant=replace(cfg.plant, tau_c=2.0))
    with pytest.raises(ValueError, match="amplitude"):
        load_spec_config(write_specs(raw_specs), sticky)


def test_rejects_inverted_overshoot_range(cfg, raw_specs, write_specs):
    data = copy.deepcopy(raw_specs)
    data["overshoot"]["upper"] = 0.005
    with pytest.raises(ValueError, match="overshoot"):
        load_spec_config(write_specs(data), cfg)


def test_rejects_missing_key(cfg, raw_specs, write_specs):
    data = copy.deepcopy(raw_specs)
    del data["feasibility"]["settle_to_rise_ratio"]
    with pytest.raises(ValueError, match="settle_to_rise_ratio"):
        load_spec_config(write_specs(data), cfg)


def test_every_chosen_value_is_flagged_placeholder():
    unflagged = [
        line.strip() for line in SPECS_YAML.read_text().splitlines()
        if re.match(r"^\s+\w+:\s*[\d.]", line) and "PLACEHOLDER" not in line
    ]
    assert unflagged == []


# ---------- feasibility ----------

def test_feasibility_rejects_settling_below_twice_rise(spec_cfg):
    s = Specs(
        T_r_max=np.array([0.1, 0.1, 0.1]),
        T_s_max=np.array([0.19, 0.2, 0.5]),
        OS_max=np.full(3, 0.1),
        A=np.full(3, 0.5),
        e_ss_max=np.full(3, 0.005),
    )
    np.testing.assert_array_equal(is_feasible(s, spec_cfg), [False, True, True])


# ---------- sampling ----------

def test_samples_are_seeded(spec_cfg):
    a = sample_specs(500, spec_cfg, np.random.default_rng(3))
    b = sample_specs(500, spec_cfg, np.random.default_rng(3))
    c = sample_specs(500, spec_cfg, np.random.default_rng(4))
    np.testing.assert_array_equal(a.T_r_max, b.T_r_max)
    assert not np.array_equal(a.T_r_max, c.T_r_max)


def test_samples_lie_in_ranges_and_are_feasible(spec_cfg):
    s = sample_specs(20_000, spec_cfg, np.random.default_rng(0))
    r = spec_cfg.ranges
    assert len(s.T_r_max) == 20_000
    assert np.all((s.T_r_max >= r.T_r_max_lo) & (s.T_r_max <= r.T_r_max_hi))
    assert np.all((s.T_s_max >= r.T_s_max_lo) & (s.T_s_max <= r.T_s_max_hi))
    assert np.all((s.OS_max >= r.OS_max_lo) & (s.OS_max <= r.OS_max_hi))
    assert np.all((s.A >= r.A_lo) & (s.A <= r.A_hi))
    assert np.all(is_feasible(s, spec_cfg))


def test_e_ss_limit_is_fraction_of_amplitude(spec_cfg):
    s = sample_specs(100, spec_cfg, np.random.default_rng(0))
    np.testing.assert_allclose(s.e_ss_max, spec_cfg.e_ss_fraction * s.A, rtol=1e-15)


def _unit(x, lo, hi, log):
    return (np.log(x) - np.log(lo)) / (np.log(hi) - np.log(lo)) if log else (x - lo) / (hi - lo)


@pytest.mark.parametrize("field, lo, hi, log", [
    ("T_r_max", "T_r_max_lo", "T_r_max_hi", True),
    ("A", "A_lo", "A_hi", True),
    ("OS_max", "OS_max_lo", "OS_max_hi", False),
])
def test_marginals_are_uniform_on_their_scale(spec_cfg, field, lo, hi, log):
    # Conditional sampling keeps T_r_max log-uniform: each log-quintile gets 20% of draws.
    r = spec_cfg.ranges
    s = sample_specs(100_000, spec_cfg, np.random.default_rng(1))
    u = _unit(getattr(s, field), getattr(r, lo), getattr(r, hi), log)
    shares, _ = np.histogram(u, bins=5, range=(0.0, 1.0))
    np.testing.assert_allclose(shares / len(u), 0.2, atol=0.01)


def test_settling_is_log_uniform_given_rise(spec_cfg):
    r = spec_cfg.ranges
    s = sample_specs(100_000, spec_cfg, np.random.default_rng(2))
    lo = np.maximum(r.T_s_max_lo, spec_cfg.settle_to_rise_ratio * s.T_r_max)
    u = (np.log(s.T_s_max) - np.log(lo)) / (np.log(r.T_s_max_hi) - np.log(lo))
    shares, _ = np.histogram(u, bins=5, range=(0.0, 1.0))
    np.testing.assert_allclose(shares / len(u), 0.2, atol=0.01)


def test_zero_samples(spec_cfg):
    assert len(sample_specs(0, spec_cfg, np.random.default_rng(0)).A) == 0
