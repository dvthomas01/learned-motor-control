import copy
import math
import re

import numpy as np
import pytest

from gaingen.config import (
    PlantParams,
    compliance_mode,
    damping_report,
    load_config,
    rated_output_torque,
)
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


def test_replication_continuous_current_is_peak_over_three():
    cfg = load_config(REPO_ROOT / "configs" / "plant_current_torque.yaml")
    assert cfg.load_torque is not None
    assert cfg.load_torque.I_rated == pytest.approx(cfg.plant.i_max / 3)
    assert "PLACEHOLDER" in (REPO_ROOT / "configs" / "plant_current_torque.yaml").read_text()


def test_sumitomo_every_physical_parameter_is_flagged_placeholder():
    sections = {"motor", "gearbox", "compliance", "load", "current_loop", "voltage"}
    assert _unflagged_physical_lines(SUMITOMO_YAML, sections) == []


def test_load_torque_off_on_plant_yaml(cfg):
    assert cfg.load_torque is None
    assert cfg.zeta_s is None
    assert cfg.plant.c_s == pytest.approx(0.5)
    assert "I_rated" not in PlantParams.__dataclass_fields__
    with pytest.raises(ValueError, match="load_torque"):
        rated_output_torque(cfg)


def test_load_torque_false_stays_off(raw_cfg, write_cfg):
    data = copy.deepcopy(raw_cfg)
    data["features"]["load_torque"] = False
    data["motor"]["I_rated"] = 2.5
    assert load_config(write_cfg(data)).load_torque is None


def test_load_torque_on_without_I_rated_raises(raw_cfg, write_cfg):
    data = copy.deepcopy(raw_cfg)
    data["features"]["load_torque"] = True
    with pytest.raises(ValueError, match="I_rated"):
        load_config(write_cfg(data))


def test_load_torque_on_defaults_fraction_and_rated_torque(raw_cfg, write_cfg):
    data = copy.deepcopy(raw_cfg)
    data["features"]["load_torque"] = True
    data["motor"]["I_rated"] = 2.5
    loaded = load_config(write_cfg(data))
    assert loaded.load_torque is not None
    assert loaded.load_torque.I_rated == pytest.approx(2.5)
    assert loaded.load_torque.fraction_max == pytest.approx(0.3)
    expected = loaded.plant.K_t * 2.5 * loaded.plant.N * loaded.plant.eta
    assert rated_output_torque(loaded) == pytest.approx(expected)


def test_load_torque_fraction_max_key_overrides_default(raw_cfg, write_cfg):
    data = copy.deepcopy(raw_cfg)
    data["features"]["load_torque"] = True
    data["motor"]["I_rated"] = 4.0
    data["load_torque"] = {"fraction_max": 0.15}
    loaded = load_config(write_cfg(data))
    assert loaded.load_torque.fraction_max == pytest.approx(0.15)
    assert loaded.load_torque.I_rated == pytest.approx(4.0)


def test_absent_zeta_s_leaves_yaml_c_s(cfg):
    assert cfg.zeta_s is None
    assert cfg.plant.c_s == pytest.approx(0.5)
    report = damping_report(cfg)
    assert report["c_s"] == pytest.approx(0.5)
    for label, J_L in (
        ("min", cfg.load.J_L_train_min),
        ("nominal", cfg.load.J_L_nominal),
        ("max", cfg.load.J_L_train_max),
    ):
        _, zeta = compliance_mode(cfg.plant, J_L)
        assert report[label]["J_L"] == pytest.approx(J_L)
        assert report[label]["zeta"] == pytest.approx(zeta)


def test_zeta_s_sets_c_s_and_nominal_damping_ratio(raw_cfg, write_cfg):
    data = copy.deepcopy(raw_cfg)
    data["compliance"]["zeta_s"] = 0.03
    loaded = load_config(write_cfg(data))
    J_m_reflected = loaded.plant.J_m * loaded.plant.N**2
    J_L = loaded.load.J_L_nominal
    J_eff = J_m_reflected * J_L / (J_m_reflected + J_L)
    c_s = 2.0 * 0.03 * math.sqrt(loaded.plant.k_s * J_eff)
    assert loaded.zeta_s == pytest.approx(0.03)
    assert loaded.plant.c_s == pytest.approx(c_s)
    assert loaded.plant.c_s != pytest.approx(0.5)
    _, zeta_nom = compliance_mode(loaded.plant, J_L)
    assert zeta_nom == pytest.approx(0.03)
    report = damping_report(loaded)
    assert report["c_s"] == pytest.approx(c_s)
    assert set(report) >= {"c_s", "min", "nominal", "max"}
    assert report["nominal"]["zeta"] == pytest.approx(0.03)
    assert report["min"]["J_L"] == pytest.approx(loaded.load.J_L_train_min)
    assert report["max"]["J_L"] == pytest.approx(loaded.load.J_L_train_max)


def test_sumitomo_load_torque_and_zeta_stay_off():
    loaded = load_config(SUMITOMO_YAML)
    assert loaded.load_torque is None
    assert loaded.zeta_s is None
    assert loaded.plant.c_s == pytest.approx(0.5)
