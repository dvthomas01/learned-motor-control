"""Optional plant features: current-loop lag, voltage limit, backlash.

Flags default off. Off must match the M0 energy fingerprints and a reference
step response. plant.yaml is not required to list the new keys.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gaingen.config import load_config
from gaingen.plant import derivatives, energy, rk4_step
from gaingen.sim import simulate_step
from tests.conftest import PLANT_YAML
from tests.test_plant import TWO_SECONDS, _deflected_state, _loads, _lossless, _rollout_energy

LOSSLESS_HASH = "1de222165d2aba86"
PASSIVE_HASH = "3a98bd4695fb71f5"
STEP_Y_HASH = "f7305831a61b058c"
STEP_X_HASH = "f2ff427dd73d1eae"
STEP_I_HASH = "4f5f936f490b6ab5"
# Captured on the unmodified kernel, before hoisting exp and clip out of the substep loop.
SUMITOMO_STEP_Y_HASH = "ed8b22630fba99e0"
HIGH_BW_HZ = 1.0e6  # lag time constant << one RK4 substep
SUMITOMO_YAML = Path(__file__).resolve().parents[1] / "configs" / "plant_sumitomo_ecy.yaml"


def _sha16(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).hexdigest()[:16]


def _lag_on(plant, bandwidth_hz: float):
    return replace(plant, current_lag=True, current_bw=2.0 * math.pi * bandwidth_hz)


def _backlash_on(plant, lost_motion_arcmin: float = 1.0):
    return replace(plant, backlash=True, lost_motion=lost_motion_arcmin * math.pi / (180.0 * 60.0))


def test_default_config_has_optional_features_off(cfg):
    p = cfg.plant
    assert p.current_lag is False
    assert p.voltage_limit is False
    assert p.backlash is False


def test_plant_yaml_does_not_list_new_feature_keys():
    text = PLANT_YAML.read_text()
    for key in ("current_lag:", "voltage_limit:", "current_loop:", "V_bus:", "lost_motion"):
        assert key not in text


def test_flag_off_energy_fingerprints_match_m0(cfg):
    J_L = _loads(cfg)
    n = int(round(TWO_SECONDS / cfg.sim.dt_sub))
    x = _deflected_state(cfg.plant, len(J_L))
    E_loss = _rollout_energy(x, J_L, _lossless(cfg.plant), cfg.sim.dt_sub, n)
    E_pass = _rollout_energy(x, J_L, cfg.plant, cfg.sim.dt_sub, n)
    assert _sha16(E_loss) == LOSSLESS_HASH
    assert _sha16(E_pass) == PASSIVE_HASH


def test_flag_off_step_response_fingerprint(cfg):
    resp = simulate_step(np.array([[32.0, 95.0, 2.1]]), np.array([0.05]), 0.5, cfg)
    assert _sha16(resp.y) == STEP_Y_HASH
    assert _sha16(resp.x_final) == STEP_X_HASH
    assert _sha16(resp.i_applied) == STEP_I_HASH


def test_sumitomo_step_y_fingerprint():
    """Hash of resp.y on the Sumitomo plant, locked before the current-lag hoist."""
    sumitomo = load_config(SUMITOMO_YAML)
    resp = simulate_step(np.array([[32.0, 95.0, 2.1]]), np.array([0.05]), 0.5, sumitomo)
    assert _sha16(resp.y) == SUMITOMO_STEP_Y_HASH


def test_high_bandwidth_lag_matches_flag_off(cfg):
    gains = np.array([[32.0, 95.0, 2.1]])
    J_L = np.array([0.05])
    off = simulate_step(gains, J_L, 0.5, cfg)
    on = simulate_step(gains, J_L, 0.5, replace(cfg, plant=_lag_on(cfg.plant, HIGH_BW_HZ)))
    np.testing.assert_allclose(on.y, off.y, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(on.x_final, off.x_final, atol=1e-12, rtol=0.0)


def test_energy_conserved_with_lag_and_backlash_on(cfg):
    # Inside the gap the coupling torque is zero, so this is free rigid-body
    # motion (lag idle at i=0). Contact-side orbits hit the stiffness kink;
    # that is an RK4 issue, not an energy-formula one. Passivity below covers
    # contact with damping.
    p = _lossless(_lag_on(_backlash_on(cfg.plant), bandwidth_hz=1000.0))
    J_L = _loads(cfg)
    x = np.zeros((len(J_L), 4))
    x[:, 1] = 5.0
    x[:, 3] = 5.0 / p.N  # dphi = 0, stay in the gap
    n = int(round(TWO_SECONDS / cfg.sim.dt_sub))
    E = _rollout_energy(x, J_L, p, cfg.sim.dt_sub, n)
    assert np.all(E[0] > 0)
    drift = np.max(np.abs(E - E[0]), axis=0) / E[0]
    assert np.all(drift < 1e-4), drift


def test_passivity_with_lag_and_backlash_on(cfg):
    p = _lag_on(_backlash_on(cfg.plant), bandwidth_hz=1000.0)
    J_L = _loads(cfg)
    n = int(round(TWO_SECONDS / cfg.sim.dt_sub))
    E = _rollout_energy(_deflected_state(p, len(J_L)), J_L, p, cfg.sim.dt_sub, n)
    step_increase = np.diff(E, axis=0) / E[0]
    assert np.max(step_increase) < 1e-9, np.max(step_increase)
    assert np.all(E[-1] < 0.5 * E[0])


def test_backlash_deadzone_has_no_spring_torque(cfg):
    p = _lossless(_backlash_on(cfg.plant, lost_motion_arcmin=1.0))
    half = 0.5 * p.lost_motion
    x = np.array([[p.N * 0.5 * half, 0.0, 0.0, 0.0]])  # inside the gap
    dx = derivatives(x, np.zeros(1), np.array([0.05]), p)
    np.testing.assert_allclose(dx, 0.0, atol=1e-15)


def test_voltage_limit_cuts_motoring_current_at_back_emf_ceiling(cfg):
    p = replace(cfg.plant, voltage_limit=True, V_bus=1.0, K_e=1.0, saturation=False, friction=False)
    x = np.array([[0.0, 2.0, 0.0, 0.0]])  # omega_m = 2 rad/s, Ke*omega = 2 > V_bus
    dx_motor = derivatives(x, np.array([1.0]), np.array([0.05]), p)
    dx_brake = derivatives(x, np.array([-1.0]), np.array([0.05]), p)
    dx_zero = derivatives(x, np.zeros(1), np.array([0.05]), p)
    np.testing.assert_allclose(dx_motor, dx_zero)
    assert dx_brake[0, 1] < dx_zero[0, 1]


def test_sumitomo_config_loads_with_features_on():
    cfg = load_config(SUMITOMO_YAML)
    p = cfg.plant
    assert p.current_lag and p.voltage_limit and p.backlash
    assert p.N == pytest.approx(50.0)
    assert p.k_s == pytest.approx(11000.0)
    assert p.lost_motion == pytest.approx(math.pi / (180.0 * 60.0))
    assert p.current_bw == pytest.approx(2.0 * math.pi * 1000.0)
    assert p.J_m == pytest.approx(5.06e-5)
    assert p.K_t == pytest.approx(0.512)
    assert p.i_max == pytest.approx(9.30)
    assert p.K_e == pytest.approx(0.298)
    assert cfg.load.J_L_train_min == pytest.approx(0.005)
    assert cfg.load.J_L_train_max == pytest.approx(0.5)
    assert p.tau_c == pytest.approx(0.05)
    assert p.b_m == pytest.approx(1.0e-5)
    assert p.b_L == pytest.approx(1.0e-2)
    assert p.c_s == pytest.approx(0.5)
