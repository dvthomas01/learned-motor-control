from dataclasses import replace

import numpy as np
import pytest

from gaingen.config import compliance_mode
from gaingen.plant import applied_current, derivatives, energy, rk4_step

TWO_SECONDS = 2.0


def _lossless(plant):
    return replace(plant, tau_c=0.0, b_m=0.0, b_L=0.0, c_s=0.0)


def _loads(cfg):
    return np.array([cfg.load.J_L_train_min, cfg.load.J_L_nominal, cfg.load.J_L_train_max])


def _deflected_state(plant, batch):
    """Spring deflection of 0.01 rad (output side) plus nonzero velocities."""
    x = np.zeros((batch, 4))
    x[:, 0] = plant.N * 0.01   # theta_m, motor side
    x[:, 1] = 5.0              # omega_m, motor side
    x[:, 3] = -1.0             # omega_L
    return x


def _rollout_energy(x, J_L, plant, dt, n):
    i_zero = np.zeros(len(J_L))
    energies = [energy(x, J_L, plant)]
    for _ in range(n):
        x = rk4_step(x, i_zero, J_L, plant, dt)
        energies.append(energy(x, J_L, plant))
    return np.array(energies)  # (n + 1, batch)


def test_rest_state_with_no_input_stays_at_rest(cfg):
    x = np.zeros((3, 4))
    dx = derivatives(x, np.zeros(3), _loads(cfg), cfg.plant)
    np.testing.assert_array_equal(dx, 0.0)


def test_efficiency_scales_motor_driving_torque_only(cfg):
    p = cfg.plant
    dx = derivatives(np.zeros((1, 4)), np.array([2.0]), np.array([0.05]), p)
    assert dx[0, 1] == pytest.approx(p.eta * p.K_t * 2.0 / p.J_m)


def test_spring_reaction_through_gearbox_is_not_scaled_by_efficiency(cfg):
    # Pure deflection, no input, no velocity: N * J_m * dw_m = -J_L * dw_L.
    p = _lossless(cfg.plant)
    J_L = np.array([0.05])
    x = np.array([[p.N * 0.01, 0.0, 0.0, 0.0]])
    dx = derivatives(x, np.zeros(1), J_L, p)
    assert p.N * p.J_m * dx[0, 1] == pytest.approx(-J_L[0] * dx[0, 3], rel=1e-12)
    assert dx[0, 3] == pytest.approx(p.k_s * 0.01 / J_L[0], rel=1e-12)


def test_current_saturates_at_limit_when_enabled(cfg):
    p = cfg.plant
    np.testing.assert_array_equal(applied_current(np.array([-50.0, 3.0, 50.0]), p), [-p.i_max, 3.0, p.i_max])
    unsat = replace(p, saturation=False)
    np.testing.assert_array_equal(applied_current(np.array([-50.0, 50.0]), unsat), [-50.0, 50.0])


def test_dynamics_see_only_the_saturated_current(cfg):
    p = cfg.plant
    x, J_L = np.zeros((2, 4)), np.array([0.05, 0.05])
    dx = derivatives(x, np.array([50.0, p.i_max]), J_L, p)
    np.testing.assert_array_equal(dx[0], dx[1])


def test_coulomb_friction_opposes_motor_motion(cfg):
    p = replace(cfg.plant, b_m=0.0, c_s=0.0)  # isolate Coulomb friction
    x = np.array([[0.0, 10.0, 0.0, 0.0], [0.0, -10.0, 0.0, 0.0]])
    dx = derivatives(x, np.zeros(2), np.array([0.05, 0.05]), p)
    assert dx[0, 1] < 0 < dx[1, 1]
    no_friction = derivatives(x, np.zeros(2), np.array([0.05, 0.05]), replace(p, friction=False))
    np.testing.assert_allclose(no_friction[:, 1], 0.0, atol=1e-9)


def test_rigid_mode_moves_as_single_inertia(cfg):
    p = replace(cfg.plant, compliance=False)
    J_L = np.array([0.05])
    J_tot = J_L[0] + p.J_m * p.N**2
    dx = derivatives(np.zeros((1, 4)), np.array([1.0]), J_L, p)
    assert dx[0, 3] == pytest.approx(p.N * p.eta * p.K_t / J_tot, rel=1e-12)
    assert dx[0, 1] == pytest.approx(p.N * dx[0, 3], rel=1e-12)


def test_energy_conserved_without_input_or_damping(cfg):
    p = _lossless(cfg.plant)
    J_L = _loads(cfg)
    n = int(round(TWO_SECONDS / cfg.sim.dt_sub))

    E = _rollout_energy(_deflected_state(p, len(J_L)), J_L, p, cfg.sim.dt_sub, n)

    assert np.all(E[0] > 0)
    drift = np.max(np.abs(E - E[0]), axis=0) / E[0]
    assert np.all(drift < 1e-4), drift


def test_energy_non_increasing_with_losses_and_no_input(cfg):
    # Passivity: the property the Aim 2 stability layer relies on.
    p = cfg.plant
    J_L = _loads(cfg)
    n = int(round(TWO_SECONDS / cfg.sim.dt_sub))

    E = _rollout_energy(_deflected_state(p, len(J_L)), J_L, p, cfg.sim.dt_sub, n)

    step_increase = np.diff(E, axis=0) / E[0]
    assert np.max(step_increase) < 1e-9, np.max(step_increase)
    assert np.all(E[-1] < 0.5 * E[0])  # and it actually dissipates


@pytest.mark.parametrize("fn", [derivatives, rk4_step], ids=["derivatives", "rk4_step"])
@pytest.mark.parametrize("J_L", [0.0, -0.05, np.inf, np.nan], ids=["zero", "negative", "inf", "nan"])
def test_non_positive_or_non_finite_load_inertia_is_rejected(cfg, fn, J_L):
    args = (np.zeros((1, 4)), np.zeros(1), np.array([J_L]), cfg.plant)
    with pytest.raises(ValueError, match="J_L"):
        fn(*args, 1e-4) if fn is rk4_step else fn(*args)


@pytest.mark.parametrize("fn", [derivatives, rk4_step], ids=["derivatives", "rk4_step"])
@pytest.mark.parametrize("field", ["J_m", "k_s", "N"])
@pytest.mark.parametrize("value", [0.0, -1.0, np.inf])
def test_non_positive_plant_divisor_is_rejected(cfg, fn, field, value):
    p = replace(cfg.plant, **{field: value})
    args = (np.zeros((1, 4)), np.zeros(1), np.array([0.05]), p)
    with pytest.raises(ValueError, match=field):
        fn(*args, 1e-4) if fn is rk4_step else fn(*args)


def test_load_inertia_shape_must_match_batch(cfg):
    with pytest.raises(ValueError, match="J_L"):
        derivatives(np.zeros((2, 4)), np.zeros(2), np.array([0.05]), cfg.plant)


def test_compliance_mode_matches_linearized_plant_eigenvalues(cfg):
    p = replace(cfg.plant, friction=False)
    for J_L in _loads(cfg):
        A = _jacobian(p, J_L)
        eig = np.linalg.eigvals(A)
        mode = eig[np.argmax(eig.imag)]
        w_expected, z_expected = compliance_mode(p, J_L)
        assert abs(mode) == pytest.approx(w_expected, rel=0.02)
        assert -mode.real / abs(mode) == pytest.approx(z_expected, rel=0.15)


def _jacobian(plant, J_L, h=1e-6):
    x0 = np.zeros((1, 4))
    cols = []
    for j in range(4):
        dx = np.zeros((1, 4))
        dx[0, j] = h
        f_plus = derivatives(x0 + dx, np.zeros(1), np.array([J_L]), plant)
        f_minus = derivatives(x0 - dx, np.zeros(1), np.array([J_L]), plant)
        cols.append(((f_plus - f_minus) / (2 * h))[0])
    return np.column_stack(cols)
