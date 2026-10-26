import copy
import re

import numpy as np
import pytest
import yaml

from gaingen.specs import Specs, is_feasible, load_spec_config, sample_specs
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
    assert (r.T_s_max_lo, r.T_s_max_hi) == pytest.approx((0.05, 1.0), rel=1e-12)
    assert (r.OS_max_lo, r.OS_max_hi) == pytest.approx((0.01, 0.25), rel=1e-12)
    assert (r.A_lo, r.A_hi) == pytest.approx((0.2, 1.5), rel=1e-12)
    assert spec_cfg.e_ss_fraction == pytest.approx(0.01)


def test_rise_time_range_follows_bandwidth_range(cfg, raw_specs, write_specs):
    # Halving the bandwidth floor doubles the slowest rise time (0.36 -> 0.72 s, rounds up to 0.8).
    from dataclasses import replace

    slower = replace(cfg, gain_rule=replace(cfg.gain_rule, bandwidth_min=2.5))
    r = load_spec_config(write_specs(raw_specs), slower).ranges
    assert r.T_r_max_hi == pytest.approx(0.8)


def test_slower_bandwidth_ceiling_flags_the_chosen_settling_floor(cfg, raw_specs, write_specs):
    # bandwidth_max 60 rad/s: T_r_max lower 0.03 s, so 2 * 0.03 > settling.lower 0.05 s.
    from dataclasses import replace

    slower = replace(cfg, gain_rule=replace(cfg.gain_rule, bandwidth_max=60.0))
    with pytest.raises(ValueError, match="settling.lower"):
        load_spec_config(write_specs(raw_specs), slower)


def test_settling_ceiling_follows_horizon(cfg, raw_specs, write_specs):
    from dataclasses import replace

    longer = replace(cfg, sim=replace(cfg.sim, horizon_s=4.0))
    assert load_spec_config(write_specs(raw_specs), longer).ranges.T_s_max_hi == pytest.approx(2.0)


def test_amplitude_floor_follows_friction(cfg, raw_specs, write_specs):
    # Doubling tau_c doubles the deadband at nominal load: A floor 0.126 -> 0.252, rounds up to 0.3.
    from dataclasses import replace

    sticky = replace(cfg, plant=replace(cfg.plant, tau_c=0.1))
    assert load_spec_config(write_specs(raw_specs), sticky).ranges.A_lo == pytest.approx(0.3)


def test_rejects_amplitude_ceiling_unreachable_at_max_load(cfg, raw_specs, write_specs):
    # A saturated bang-bang move of 2 rad at J_L max takes about 0.44 s, longer than T_r_max_hi.
    data = copy.deepcopy(raw_specs)
    data["amplitude"]["upper"] = 2.0
    with pytest.raises(ValueError, match="amplitude.upper"):
        load_spec_config(write_specs(data), cfg)


def test_rejects_settling_floor_below_feasible_ratio(cfg, raw_specs, write_specs):
    data = copy.deepcopy(raw_specs)
    data["settling"]["lower"] = 0.03  # below 2 * T_r_max_lo = 0.04
    with pytest.raises(ValueError, match="settling.lower"):
        load_spec_config(write_specs(data), cfg)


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


def test_log_uniform_and_uniform_marginals(spec_cfg):
    # Amplitude is independent of the feasibility rule, so its marginal is exactly log-uniform.
    s = sample_specs(50_000, spec_cfg, np.random.default_rng(1))
    r = spec_cfg.ranges
    u = (np.log(s.A) - np.log(r.A_lo)) / (np.log(r.A_hi) - np.log(r.A_lo))
    assert abs(np.mean(u) - 0.5) < 0.01
    assert abs(np.var(u) - 1 / 12) < 0.005
    v = (s.OS_max - r.OS_max_lo) / (r.OS_max_hi - r.OS_max_lo)
    assert abs(np.mean(v) - 0.5) < 0.01
    assert abs(np.var(v) - 1 / 12) < 0.005


def test_zero_samples(spec_cfg):
    assert len(sample_specs(0, spec_cfg, np.random.default_rng(0)).A) == 0
