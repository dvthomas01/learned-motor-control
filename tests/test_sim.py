import warnings
from dataclasses import replace

import numpy as np
import pytest
from scipy import signal

from gaingen.sim import simulate_step

AMPLITUDE = 0.5  # rad

# (load, (K_p, K_i, K_d)) cases, each closed-loop stable on both the compliant
# and rigid plants, including a lightly damped one that rings. Unstable cases
# are rejected by the reference, since comparing diverging signals proves nothing.
LINEAR_CASES = [
    (0.005, (5.0, 15.0, 0.25)),
    (0.05, (32.0, 95.0, 2.1)),
    (0.5, (150.0, 450.0, 5.0)),
    (0.05, (300.0, 1.0e-3, 1.0)),
]


def _linear(cfg, compliance: bool):
    plant = replace(cfg.plant, friction=False, saturation=False, compliance=compliance)
    return replace(cfg, plant=plant)


def _plant_state_space(p, J_L: float):
    """Continuous (A, B, C) from current (A) to output angle (rad), friction off."""
    if p.compliance:
        # x = [theta_m, omega_m, theta_L, omega_L]
        k, c, N = p.k_s, p.c_s, p.N
        A = np.array([
            [0, 1, 0, 0],
            [-k / (N**2 * p.J_m), -(p.b_m + c / N**2) / p.J_m, k / (N * p.J_m), c / (N * p.J_m)],
            [0, 0, 0, 1],
            [k / (N * J_L), c / (N * J_L), -k / J_L, -(c + p.b_L) / J_L],
        ])
        B = np.array([[0], [p.eta * p.K_t / p.J_m], [0], [0]])
        C = np.array([[0, 0, 1, 0]])
    else:
        # x = [theta_L, omega_L]
        J_tot = J_L + p.J_m * p.N**2
        A = np.array([[0, 1], [0, -(p.b_m * p.N**2 + p.b_L) / J_tot]])
        B = np.array([[0], [p.N * p.eta * p.K_t / J_tot]])
        C = np.array([[1, 0]])
    return A, B, C


def _reference_response(cfg, J_L: float, gains, n_samples: int) -> np.ndarray:
    """Exact ZOH plant closed with the PID difference equations, simulated by dlsim.

    Closed-loop state z = [x, I, D_prev, y_prev], input r.
    """
    dt, N_d = cfg.sim.dt_control, cfg.controller.N_d
    A, B, C = _plant_state_space(cfg.plant, J_L)
    Ad, Bd, Cd, _, _ = signal.cont2discrete((A, B, C, np.zeros((1, 1))), dt, method="zoh")
    kp, ki, kd = gains
    tf = kd / (kp * N_d)
    a, b = tf / (tf + dt), kd / (tf + dt)
    n = Ad.shape[0]

    # u = -(kp + b) C x + I + a D_prev + b y_prev + kp r
    u_row = np.hstack([-(kp + b) * Cd, [[1.0, a, b]]])
    Acl = np.zeros((n + 3, n + 3))
    Acl[:n, :n] = Ad
    Acl[:n] += Bd @ u_row
    Acl[n, :n] = -ki * dt * Cd
    Acl[n, n] = 1.0
    Acl[n + 1, :n] = -b * Cd
    Acl[n + 1, n + 1:] = [a, b]
    Acl[n + 2, :n] = Cd
    Bcl = np.vstack([Bd * kp, [[ki * dt], [0.0], [0.0]]])
    Ccl = np.hstack([Cd, np.zeros((1, 3))])
    assert np.max(np.abs(np.linalg.eigvals(Acl))) < 1.0, "reference case is closed-loop unstable"

    _, y, _ = signal.dlsim((Acl, Bcl, Ccl, np.zeros((1, 1)), dt), AMPLITUDE * np.ones(n_samples))
    return y[:, 0]


@pytest.mark.parametrize("compliance", [True, False], ids=["compliant", "rigid"])
def test_linear_closed_loop_matches_scipy(cfg, compliance):
    lin = _linear(cfg, compliance)
    J_L = np.array([case[0] for case in LINEAR_CASES])
    gains = np.array([case[1] for case in LINEAR_CASES])

    result = simulate_step(gains, J_L, AMPLITUDE, lin)

    for row, (load, g) in enumerate(LINEAR_CASES):
        ref = _reference_response(lin, load, g, len(result.t))
        assert np.max(np.abs(result.y[row] - ref)) < 1e-6 * AMPLITUDE, row


def test_batch_matches_single_env_runs(cfg):
    # Full nonlinear plant, including a case that saturates the current.
    J_L = np.array([0.005, 0.05, 0.5, 0.2])
    gains = np.array([[5.0, 15.0, 0.25], [32.0, 95.0, 2.1], [800.0, 4000.0, 20.0], [5000.0, 1e4, 50.0]])

    batch = simulate_step(gains, J_L, AMPLITUDE, cfg)

    assert np.any(np.abs(batch.i_cmd) > cfg.plant.i_max)
    for row in range(len(J_L)):
        single = simulate_step(gains[row:row + 1], J_L[row:row + 1], AMPLITUDE, cfg)
        np.testing.assert_array_equal(batch.y[row], single.y[0])
        np.testing.assert_array_equal(batch.i_cmd[row], single.i_cmd[0])


def test_output_time_grid_spans_horizon(cfg):
    result = simulate_step(np.array([[32.0, 95.0, 2.1]]), np.array([0.05]), AMPLITUDE, cfg)
    n = cfg.sim.n_steps + 1
    assert result.t.shape == (n,)
    assert result.t[0] == 0.0
    assert result.t[-1] == pytest.approx(cfg.sim.horizon_s)
    for arr in (result.y, result.y_meas, result.i_cmd, result.i_applied):
        assert arr.shape == (1, n)
    assert result.x_final.shape == (1, 4)


def test_applied_current_respects_limit(cfg):
    result = simulate_step(np.array([[5000.0, 1e-3, 50.0]]), np.array([0.05]), AMPLITUDE, cfg)
    assert np.max(np.abs(result.i_cmd)) > cfg.plant.i_max
    assert np.max(np.abs(result.i_applied)) <= cfg.plant.i_max


def test_well_tuned_response_reaches_setpoint_without_coulomb_friction(cfg):
    # With Coulomb friction on, integral-driven stick-slip creep is slower than the horizon.
    no_coulomb = replace(cfg, plant=replace(cfg.plant, friction=False))
    result = simulate_step(np.array([[32.0, 95.0, 2.1]]), np.array([0.05]), AMPLITUDE, no_coulomb)
    assert result.y[0, -1] == pytest.approx(AMPLITUDE, rel=0.01)


def test_quantized_measurement_is_whole_encoder_counts(cfg):
    quant = replace(cfg, sensor=replace(cfg.sensor, quantization=True))
    result = simulate_step(np.array([[32.0, 95.0, 2.1]]), np.array([0.05]), AMPLITUDE, quant)
    counts = result.y_meas / quant.sensor.resolution
    np.testing.assert_allclose(counts, np.round(counts), atol=1e-6)
    assert np.max(np.abs(result.y_meas - result.y)) <= 0.5 * quant.sensor.resolution + 1e-15


def test_measurement_noise_is_seeded(cfg):
    noisy = replace(cfg, sensor=replace(cfg.sensor, noise=True))
    args = (np.array([[32.0, 95.0, 2.1]]), np.array([0.05]), AMPLITUDE, noisy)
    a = simulate_step(*args, rng=np.random.default_rng(1))
    b = simulate_step(*args, rng=np.random.default_rng(1))
    c = simulate_step(*args, rng=np.random.default_rng(2))
    np.testing.assert_array_equal(a.y_meas, b.y_meas)
    assert not np.array_equal(a.y_meas, c.y_meas)


def test_noise_without_rng_is_rejected(cfg):
    noisy = replace(cfg, sensor=replace(cfg.sensor, noise=True))
    with pytest.raises(ValueError, match="rng"):
        simulate_step(np.array([[32.0, 95.0, 2.1]]), np.array([0.05]), AMPLITUDE, noisy)


@pytest.mark.parametrize(
    "gains, J_L, match",
    [
        (np.array([32.0, 95.0, 2.1]), np.array([0.05]), "gains"),
        (np.array([[0.0, 95.0, 2.1]]), np.array([0.05]), "gains"),
        (np.array([[32.0, 95.0, 2.1]]), np.array([-0.05]), "J_L"),
        (np.array([[32.0, 95.0, 2.1]]), np.array([0.05, 0.1]), "J_L"),
    ],
)
def test_invalid_inputs_are_rejected(cfg, gains, J_L, match):
    with pytest.raises(ValueError, match=match):
        simulate_step(gains, J_L, AMPLITUDE, cfg)


def test_diverging_env_does_not_warn_or_affect_others(cfg):
    unsat = replace(cfg, plant=replace(cfg.plant, saturation=False))
    gains = np.array([[1e6, 1e-3, 1e-3], [32.0, 95.0, 2.1]])
    J_L = np.array([0.05, 0.05])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = simulate_step(gains, J_L, AMPLITUDE, unsat)

    assert not np.all(np.isfinite(result.y[0]))
    single = simulate_step(gains[1:], J_L[1:], AMPLITUDE, unsat)
    np.testing.assert_allclose(result.y[1], single.y[0], rtol=0, atol=1e-12)
