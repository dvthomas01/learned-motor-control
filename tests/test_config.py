import copy
import re

import numpy as np
import pytest

from gaingen.config import compliance_mode, load_config
from tests.conftest import PLANT_YAML, REPO_ROOT

SUMITOMO_YAML = REPO_ROOT / "configs" / "plant_sumitomo_ecy.yaml"


def test_gain_ranges_derived_from_plant_match_hand_calculation(cfg):
    # Arrange: values from Dami's hand calculation against the placeholders.
    expected_low = np.array([0.1, 1e-3, 1e-3])   # K_p, K_i, K_d
    expected_high = np.array([1e4, 1e5, 1e2])

    # Act
    ranges = cfg.gain_ranges

    # Assert
    np.testing.assert_allclose(ranges.low, expected_low, rtol=1e-12)
    np.testing.assert_allclose(ranges.high, expected_high, rtol=1e-12)


def test_gain_ranges_scale_with_load_range(raw_cfg, write_cfg):
    data = copy.deepcopy(raw_cfg)
    data["load"]["J_L_train_max"] = 5.0  # 10x heavier top end
    ranges = load_config(write_cfg(data)).gain_ranges
    assert ranges.high[0] > 1e4  # K_p ceiling must grow with the inertia


def test_compliance_mode_at_range_ends(cfg):
    w_max_load, z_max_load = compliance_mode(cfg.plant, cfg.load.J_L_train_max)
    w_min_load, z_min_load = compliance_mode(cfg.plant, cfg.load.J_L_train_min)

    assert w_max_load == pytest.approx(290.0, rel=0.01)
    assert w_min_load == pytest.approx(693.0, rel=0.01)
    assert 0.03 < z_max_load < 0.05
    assert 0.08 < z_min_load < 0.10


def test_rejects_friction_smoothing_too_stiff_for_rk4(raw_cfg, write_cfg):
    data = copy.deepcopy(raw_cfg)
    data["gearbox"]["omega_eps"] = 0.1  # dt * (tau_c / omega_eps) / J_m = 5
    with pytest.raises(ValueError, match="omega_eps"):
        load_config(write_cfg(data))


def test_rejects_bandwidth_above_compliance_resonance(raw_cfg, write_cfg):
    data = copy.deepcopy(raw_cfg)
    data["gain_ranges"]["bandwidth_max"] = 400.0
    with pytest.raises(ValueError, match="resonance"):
        load_config(write_cfg(data))


def test_rejects_missing_parameter(raw_cfg, write_cfg):
    data = copy.deepcopy(raw_cfg)
    del data["motor"]["K_t"]
    with pytest.raises(ValueError, match="K_t"):
        load_config(write_cfg(data))


def test_rejects_non_positive_parameter(raw_cfg, write_cfg):
    data = copy.deepcopy(raw_cfg)
    data["compliance"]["k_s"] = 0.0
    with pytest.raises(ValueError, match="k_s"):
        load_config(write_cfg(data))


def test_rejects_efficiency_above_one(raw_cfg, write_cfg):
    data = copy.deepcopy(raw_cfg)
    data["gearbox"]["eta"] = 1.2
    with pytest.raises(ValueError, match="eta"):
        load_config(write_cfg(data))


def test_rejects_inverted_load_range(raw_cfg, write_cfg):
    data = copy.deepcopy(raw_cfg)
    data["load"]["J_L_train_min"] = 1.0
    with pytest.raises(ValueError, match="J_L"):
        load_config(write_cfg(data))


def test_radius_margin_default_and_rejects_out_of_range(cfg, raw_cfg, write_cfg):
    assert cfg.stability.radius_margin == pytest.approx(1e-9)
    assert cfg.stability.full_radius_tol == pytest.approx(1e-12)
    data = copy.deepcopy(raw_cfg)
    data["stability"]["radius_margin"] = 1.0
    with pytest.raises(ValueError, match="radius_margin"):
        load_config(write_cfg(data))
    data = copy.deepcopy(raw_cfg)
    data["stability"]["full_radius_tol"] = 0.0
    with pytest.raises(ValueError, match="full_radius_tol"):
        load_config(write_cfg(data))


def test_sim_timing_derived_from_rates(cfg):
    assert cfg.sim.dt_control == pytest.approx(1e-3)
    assert cfg.sim.dt_sub == pytest.approx(1e-4)
    assert cfg.sim.n_steps == 2000


def _unflagged_physical_lines(path, sections):
    current = None
    unflagged = []
    for line in path.read_text().splitlines():
        header = re.match(r"^(\w+):\s*$", line)
        if header:
            current = header.group(1)
            continue
        if current in sections and re.match(r"^\s+\w+:", line) and "PLACEHOLDER" not in line:
            unflagged.append(line.strip())
    return unflagged


def test_every_physical_parameter_is_flagged_placeholder():
    assert _unflagged_physical_lines(PLANT_YAML, {"motor", "gearbox", "compliance", "load"}) == []


def test_load_config_honors_plant_config_env(monkeypatch):
    monkeypatch.setenv("GAINGEN_PLANT_CONFIG", str(SUMITOMO_YAML))
    cfg = load_config()
    assert cfg.plant.current_lag is True
    assert cfg.plant.K_t == pytest.approx(0.512)
    assert cfg.plant.k_s == 11000.0


def test_sumitomo_every_physical_parameter_is_flagged_placeholder():
    sections = {"motor", "gearbox", "compliance", "load", "current_loop", "voltage"}
    assert _unflagged_physical_lines(SUMITOMO_YAML, sections) == []
