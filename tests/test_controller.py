import numpy as np
import pytest

from gaingen.config import GainRanges
from gaingen.controller import gains_from_normalized, normalized_from_gains, pid_init, pid_step

DT = 1e-3
N_D = 20.0
NO_LIMIT = np.inf


def _gains(kp, ki=0.0, kd=0.0):
    return np.array([[kp, ki, kd]])


def test_proportional_term_acts_on_error():
    state = pid_init(np.zeros(1))
    u, _ = pid_step(state, np.array([0.5]), np.zeros(1), _gains(4.0), DT, N_D, NO_LIMIT)
    assert u[0] == pytest.approx(2.0)


def test_integral_accumulates_after_output():
    # u[k] = Kp e + I[k], then I[k+1] = I[k] + Ki dt e[k]
    state = pid_init(np.zeros(1))
    outputs = []
    for _ in range(5):
        u, state = pid_step(state, np.ones(1), np.zeros(1), _gains(1.0, ki=10.0), DT, N_D, NO_LIMIT)
        outputs.append(u[0])
    np.testing.assert_allclose(outputs, 1.0 + 10.0 * DT * np.arange(5))


def test_setpoint_step_gives_no_derivative_kick():
    state = pid_init(np.zeros(1))
    u, state = pid_step(state, np.ones(1), np.zeros(1), _gains(1.0, kd=5.0), DT, N_D, NO_LIMIT)
    assert u[0] == pytest.approx(1.0)
    assert state.deriv[0] == 0.0


def test_filtered_derivative_converges_to_kd_times_rate_on_ramp():
    kp, kd, slope = 2.0, 0.5, 3.0  # slope in rad/s
    state = pid_init(np.zeros(1))
    for k in range(1, 2000):
        y = np.array([slope * k * DT])
        _, state = pid_step(state, y, y, _gains(kp, kd=kd), DT, N_D, NO_LIMIT)
    assert state.deriv[0] == pytest.approx(-kd * slope, rel=1e-9)


def test_derivative_is_low_pass_filtered():
    # A single measurement jump gives -Kd dy / (Tf + dt), Tf = Kd / (Kp N_d), not -Kd dy / dt.
    kp, kd, dy = 2.0, 0.5, 1e-3
    tf = kd / (kp * N_D)
    state = pid_init(np.zeros(1))
    _, state = pid_step(state, np.array([dy]), np.array([dy]), _gains(kp, kd=kd), DT, N_D, NO_LIMIT)
    assert state.deriv[0] == pytest.approx(-kd * dy / (tf + DT))


def test_integrator_holds_while_saturated_in_error_direction():
    state = pid_init(np.zeros(1))
    for _ in range(10):
        _, state = pid_step(state, np.ones(1), np.zeros(1), _gains(100.0, ki=50.0), DT, N_D, 10.0)
    assert state.integral[0] == 0.0


def test_integrator_unwinds_while_saturated_against_error():
    wound = pid_init(np.zeros(1))._replace(integral=np.array([50.0]))
    # u = Kp e + I = -1 + 50 > i_max, but e < 0 so integrating reduces windup.
    _, state = pid_step(wound, np.array([-0.01]), np.zeros(1), _gains(100.0, ki=50.0), DT, N_D, 10.0)
    assert state.integral[0] == pytest.approx(50.0 - 50.0 * DT * 0.01)


def test_integrator_runs_freely_without_current_limit():
    state = pid_init(np.zeros(1))
    for _ in range(10):
        _, state = pid_step(state, np.ones(1), np.zeros(1), _gains(100.0, ki=50.0), DT, N_D, NO_LIMIT)
    assert state.integral[0] == pytest.approx(10 * 50.0 * DT)


def test_gains_can_change_every_call():
    state = pid_init(np.zeros(1))
    _, state = pid_step(state, np.ones(1), np.zeros(1), _gains(1.0), DT, N_D, NO_LIMIT)
    u, _ = pid_step(state, np.ones(1), np.zeros(1), _gains(3.0), DT, N_D, NO_LIMIT)
    assert u[0] == pytest.approx(3.0)


def test_batch_rows_use_their_own_gains():
    state = pid_init(np.zeros(3))
    gains = np.array([[1.0, 0, 0], [2.0, 0, 0], [5.0, 0, 0]])
    u, _ = pid_step(state, np.ones(3), np.zeros(3), gains, DT, N_D, NO_LIMIT)
    np.testing.assert_allclose(u, [1.0, 2.0, 5.0])


@pytest.mark.parametrize("gains", [_gains(0.0, kd=0.5), _gains(-1.0), _gains(1.0, ki=-1.0), _gains(np.nan)])
def test_invalid_gains_are_rejected(gains):
    with pytest.raises(ValueError, match="gains"):
        pid_step(pid_init(np.zeros(1)), np.ones(1), np.zeros(1), gains, DT, N_D, NO_LIMIT)


RANGES = GainRanges(low=np.array([0.1, 1e-3, 1e-3]), high=np.array([1e4, 1e5, 1e2]))


def test_normalized_action_maps_to_log_range_ends_and_middle():
    a = np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    g = gains_from_normalized(a, RANGES)
    np.testing.assert_allclose(g[0], RANGES.low)
    np.testing.assert_allclose(g[1], RANGES.high)
    np.testing.assert_allclose(g[2], np.sqrt(RANGES.low * RANGES.high))


def test_normalized_action_outside_unit_box_is_clipped():
    g = gains_from_normalized(np.array([[-3.0, 0.0, 7.0]]), RANGES)
    assert g[0, 0] == pytest.approx(RANGES.low[0])
    assert g[0, 2] == pytest.approx(RANGES.high[2])


def test_normalized_mapping_round_trips():
    a = np.random.default_rng(0).uniform(-1, 1, size=(50, 3))
    np.testing.assert_allclose(normalized_from_gains(gains_from_normalized(a, RANGES), RANGES), a, atol=1e-12)
