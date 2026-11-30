"""Audit of the B1 required tests (CLAUDE_PART_B.md section 11): the items the
existing tests check more weakly than the brief states. See docs/agents/b1_b2_audit.md.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gaingen.adaptive.disturbances import (
    DURING_MOVE, HOLDING, IMPACT, PAYLOAD, TORQUE_STEP, DisturbanceEvent, apply_event,
)
from gaingen.adaptive.feedforward import feedforward_current
from gaingen.adaptive.rollout import rollout_fixed
from gaingen.adaptive.sim import constant_schedule, simulate_schedule
from gaingen.config import load_config
from gaingen.plant import energy
from gaingen.sim import simulate_step

ROOT = Path(__file__).resolve().parents[2]
PLANTS = {
    "base": ROOT / "configs" / "plant.yaml",
    "primary": ROOT / "configs" / "plant_sumitomo_final.yaml",
    "replication": ROOT / "configs" / "plant_sumitomo_ecy.yaml",
}
FIELDS = ("t", "y", "y_meas", "i_cmd", "i_applied", "x_final")


def _assert_identical(a, b, fields=FIELDS):
    for name in fields:
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)


def _rule_gains(cfg, J_L, bandwidth, ki_over_kp):
    """Rigid-body PD at the given bandwidth (rad/s), damping 0.7, and K_i = ratio * K_p."""
    J = np.asarray(J_L, dtype=float) + cfg.plant.J_m_reflected
    k_a = cfg.plant.torque_per_amp
    kp = J * bandwidth**2 / k_a
    return np.stack([kp, ki_over_kp * kp, 2.0 * 0.7 * J * bandwidth / k_a], axis=-1).reshape(-1, 3)


def _torque(cfg, fraction):
    """fraction of the peak output torque K_t N eta i_max, N·m; defined on every plant config."""
    return fraction * cfg.plant.torque_per_amp * cfg.plant.i_max


def _variants():
    """Every plant config, plus the sensor and torque paths, as (id, cfg, tau_ext, seed)."""
    out = []
    for name, path in PLANTS.items():
        cfg = load_config(path)
        out.append((f"{name}", cfg, 0.0, None))
        out.append((f"{name}-torque", cfg, _torque(cfg, 0.1), None))
        noisy = replace(cfg, sensor=replace(cfg.sensor, noise=True, quantization=True))
        out.append((f"{name}-noise-quant", noisy, 0.0, 11))
    return out


VARIANTS = _variants()


# --- B1: constant schedule bit-identical to the fixed-gain path ---------------
# The existing test runs configs/plant.yaml only. The primary and replication
# plants turn on current lag, the voltage limit, and backlash, and the varying
# kernel has its own current-lag branch, which that test never reaches.


@pytest.mark.parametrize("cfg, tau_ext, seed", [v[1:] for v in VARIANTS], ids=[v[0] for v in VARIANTS])
def test_constant_schedule_is_bit_identical_on_every_plant_and_sensor_path(cfg, tau_ext, seed):
    J_L = np.array([0.02, 0.05, 0.3])
    amplitude = np.array([0.5, -0.3, 1.0])
    gains = _rule_gains(cfg, J_L, 40.0, 5.0)
    rng = (lambda: np.random.default_rng(seed)) if seed is not None else (lambda: None)
    fixed = simulate_step(gains, J_L, amplitude, cfg, rng(), tau_ext=tau_ext)
    n = len(fixed.t)
    varying, _ = simulate_schedule(
        constant_schedule(gains, n), J_L, amplitude, cfg, rng(),
        tau_profile=np.full((3, n), tau_ext),
    )
    _assert_identical(varying, fixed)


# --- B1: no events identical to Part A ----------------------------------------
# The existing tests check apply_event(None) profiles and a hand-built constant
# torque separately, never the no-event episode path end to end.


@pytest.mark.parametrize("plant", ["base", "primary"])
@pytest.mark.parametrize("tau_frac", [0.0, -0.05])
def test_no_event_episode_matches_part_a(plant, tau_frac):
    cfg = load_config(PLANTS[plant])
    J_L, amplitude = 0.05, 0.4
    tau_ext = _torque(cfg, tau_frac)
    gains = _rule_gains(cfg, J_L, 40.0, 5.0)
    part_a = simulate_step(gains, np.array([J_L]), amplitude, cfg, tau_ext=tau_ext)
    episode = rollout_fixed(gains[0], J_L, amplitude, tau_ext, None, cfg)
    _assert_identical(episode, part_a)


# --- B1: bumpless K_p and K_d changes -------------------------------------------
# The original test checked the transfer with a zero measurement increment on
# the switch sample. The rule is now CLAUDE_PART_B.md section 4.1 (b8fd633).
# test_b1_fixes.py checks command continuity in the simulator and the filtered
# rate on one scalar state. These check every step of the rule inside the
# simulator, mid-move, on the switch sample: the horizon ends at sample k, so
# the returned controller state is the one the PID step at k leaves behind.

SWITCHES = {  # (K_p factor, K_i factor, K_d factor) from the switch sample on
    "kp-up": (2.0, 1.0, 1.0),
    "kd-up": (1.0, 1.0, 2.0),
    "kd-down": (1.0, 1.0, 0.5),
    "both": (0.5, 1.0, 3.0),
    "all-three": (1.5, 4.0, 0.7),
    "kd-to-zero": (1.0, 1.0, 0.0),
}


def _until_switch(cfg, schedule, k, i_ff, seed):
    """Run samples 0..k; returns (response, controller state) after the PID step at k."""
    short = replace(cfg, sim=replace(cfg.sim, horizon_s=k * cfg.sim.dt_control))
    assert short.sim.n_steps == k
    rng = np.random.default_rng(seed) if seed is not None else None
    return simulate_schedule(schedule[:, : k + 1], np.array([0.05]), 0.4, short, rng,
                             i_ff=np.array([i_ff]))


@pytest.mark.parametrize("seed", [None, 11], ids=["clean", "noise-quant"])
@pytest.mark.parametrize("i_ff", [0.0, 0.3], ids=["no-ff", "ff"])
@pytest.mark.parametrize("kind", sorted(SWITCHES))
def test_switch_mid_move_follows_the_section_4_1_rule_in_the_simulator(kind, i_ff, seed):
    cfg = load_config(PLANTS["primary"])
    if seed is not None:
        cfg = replace(cfg, sensor=replace(cfg.sensor, noise=True, quantization=True))
    dt, k, amplitude = cfg.sim.dt_control, 60, 0.4
    gains = _rule_gains(cfg, 0.05, 40.0, 5.0)
    base = constant_schedule(gains, k + 1)
    switched = base.copy()
    switched[:, k:, :] *= np.asarray(SWITCHES[kind])
    kp, ki, kd = base[0, k]
    kp2, _, kd2 = switched[0, k]
    old, ctrl_old = _until_switch(cfg, base, k, i_ff, seed)
    new, ctrl_new = _until_switch(cfg, switched, k, i_ff, seed)

    np.testing.assert_array_equal(new.y_meas, old.y_meas)  # same state up to and including k
    np.testing.assert_array_equal(new.i_cmd[:, :k], old.i_cmd[:, :k])
    assert abs(old.y_meas[0, k] - old.y_meas[0, k - 1]) > 1e-4  # moving on the switch sample
    assert abs(old.i_cmd[0, k]) < cfg.plant.i_max  # unsaturated, so the integrator updates in both
    e = amplitude - old.y_meas[0, k]
    D, D2 = ctrl_old[0, 1], ctrl_new[0, 1]  # derivative output on sample k, A

    # The command equals what the old gains would have produced.
    np.testing.assert_allclose(new.i_cmd[0, k], old.i_cmd[0, k], rtol=1e-12, atol=1e-12)
    # Step 2: the filtered rate carries over, D' = (K_d' / K_d) D, or 0 at K_d' = 0.
    np.testing.assert_allclose(D2, D * kd2 / kd, rtol=1e-12, atol=1e-15)
    # Step 4: the integrator takes the rest, I' = I + (K_p - K_p') e + (D - D').
    # The returned integrator also holds the K_i dt e update after the command,
    # with the old K_i in the base run and the new K_i in the switched run.
    ki2 = switched[0, k, 1]
    expected = (ctrl_old[0, 0] - ki * dt * e) + (kp - kp2) * e + (D - D2) + ki2 * dt * e
    np.testing.assert_allclose(ctrl_new[0, 0], expected, rtol=1e-12, atol=1e-12)
    assert abs(D) > 1e-3 and abs((kp - kp2) * e) + abs(D - D2) > 1e-3  # the rule did real work


# --- B1: payload change conserves angular momentum at the switch --------------
# The existing test starts a rigid plant from a state with omega_m = 0 and
# omega_L != 0, which is not a rigid state, and switches only through
# J_consistent at sample 0. These check a mid-episode event from apply_event.


@pytest.mark.parametrize("factor", [0.5, 2.0])
def test_payload_event_mid_move_conserves_load_momentum_on_the_compliant_plant(factor):
    cfg = load_config(PLANTS["primary"])
    assert cfg.plant.compliance
    J_L, amplitude, k = 0.05, 0.4, 80
    n = cfg.sim.n_steps + 1
    t = np.arange(n) * cfg.sim.dt_control
    gains = _rule_gains(cfg, J_L, 40.0, 5.0)
    event = DisturbanceEvent(PAYLOAD, float(t[k]), DURING_MOVE, 0.0, factor, 0.0, 0.0)
    inertia, torque = apply_event(event, t, J_L, 0.0)
    assert inertia[k - 1] == J_L and inertia[k] == J_L * factor
    states_on = np.zeros((1, n, 4))
    states_off = np.zeros((1, n, 4))
    schedule = constant_schedule(gains, n)
    simulate_schedule(schedule, np.array([J_L]), amplitude, cfg,
                      tau_profile=torque[None], J_profile=inertia[None], states_out=states_on)
    simulate_schedule(schedule, np.array([J_L]), amplitude, cfg, states_out=states_off)
    before, after = states_off[0, k], states_on[0, k]  # the same state, before and after the switch
    np.testing.assert_array_equal(states_on[0, :k], states_off[0, :k])
    assert abs(before[3]) > 0.1  # the load is moving
    np.testing.assert_array_equal(after[:3], before[:3])
    np.testing.assert_allclose(J_L * factor * after[3], J_L * before[3], rtol=1e-15)


def test_payload_switch_on_the_rigid_plant_conserves_total_momentum_and_stays_rigid():
    cfg = load_config(PLANTS["base"])
    plant = replace(cfg.plant, compliance=False, friction=False, saturation=False, b_m=0.0, b_L=0.0)
    short = replace(cfg, plant=plant, sim=replace(cfg.sim, horizon_s=cfg.sim.dt_control))
    J0, J1, omega_L = 0.05, 0.10, 2.0
    state = np.array([[0.0, plant.N * omega_L, 0.0, omega_L]])  # rigid: omega_m = N omega_L
    states = np.zeros((1, 2, 4))
    simulate_schedule(
        np.array([[[1e-12, 0.0, 0.0]] * 2]), np.array([J1]), 1e-3, short,
        J_profile=np.full((1, 2), J1), initial_state=state, J_consistent=np.array([J0]),
        states_out=states,
    )
    after = states[0, 0]
    J_m = plant.J_m_reflected
    np.testing.assert_allclose(after[1], plant.N * after[3], rtol=1e-12)
    np.testing.assert_allclose((J1 + J_m) * after[3], (J0 + J_m) * omega_L, rtol=1e-12)


# --- B1: batched and single-environment results identical -----------------------
# The existing test compares y and i_cmd on two rows (payload and impact).
# This adds a torque step and a no-event row and compares every field.


def test_batched_and_single_runs_match_on_every_field_and_event_kind():
    cfg = load_config(PLANTS["primary"])
    n = cfg.sim.n_steps + 1
    t = np.arange(n) * cfg.sim.dt_control
    J = np.array([0.05, 0.2, 0.01, 0.1])
    gains = _rule_gains(cfg, J, 30.0, 5.0)
    events = [
        DisturbanceEvent(TORQUE_STEP, 0.9, HOLDING, _torque(cfg, -0.05), 1.0, 0.0, 0.0),
        DisturbanceEvent(PAYLOAD, 0.6, HOLDING, 0.0, 1.7, 0.0, 0.0),
        DisturbanceEvent(IMPACT, 0.2, DURING_MOVE, 0.0, 1.0, -20.0, 0.01),
        None,
    ]
    tau0 = np.array([1.0, 0.0, -1.0, 0.5])
    profiles = [apply_event(e, t, j, tau) for e, j, tau in zip(events, J, tau0)]
    inertia = np.stack([p[0] for p in profiles])
    torque = np.stack([p[1] for p in profiles])
    i_ff = feedforward_current(tau0, cfg)
    amplitude = np.array([0.4, -0.6, 0.8, 0.2])
    batch, ctrl_batch = simulate_schedule(
        constant_schedule(gains, n), J, amplitude, cfg, tau_profile=torque, J_profile=inertia, i_ff=i_ff,
    )
    for row in range(len(J)):
        sl = slice(row, row + 1)
        single, ctrl_single = simulate_schedule(
            constant_schedule(gains[sl], n), J[sl], amplitude[sl], cfg,
            tau_profile=torque[sl], J_profile=inertia[sl], i_ff=i_ff[sl],
        )
        for name in FIELDS[1:]:
            np.testing.assert_array_equal(getattr(batch, name)[row], getattr(single, name)[0], err_msg=name)
        np.testing.assert_array_equal(ctrl_batch[row], ctrl_single[0])


# --- B1: Part A energy and passivity with every new feature off -----------------
# Part A's tests (tests/test_plant.py) integrate gaingen.plant.rk4_step directly,
# so they pass whatever the Part B simulator does. These run the same checks
# through simulate_schedule: constant schedule, no event, no feedforward, no
# randomization, and a controller too weak to inject anything (K_p = 1e-300).


def _quiet_energy(plant_override):
    cfg = load_config(PLANTS["base"])
    plant = plant_override(cfg.plant)
    run_cfg = replace(cfg, plant=plant)
    J_L = np.array([cfg.load.J_L_train_min, cfg.load.J_L_nominal, cfg.load.J_L_train_max])
    n = run_cfg.sim.n_steps + 1
    x0 = np.zeros((3, 4))
    x0[:, 0] = plant.N * 0.01  # spring deflection 0.01 rad, output side
    x0[:, 1] = 5.0
    x0[:, 3] = -1.0
    states = np.zeros((3, n, 4))
    resp, _ = simulate_schedule(
        constant_schedule(np.tile([[1e-300, 0.0, 0.0]], (3, 1)), n), J_L, 1e-3, run_cfg,
        initial_state=x0, states_out=states,
    )
    assert np.max(np.abs(resp.i_applied)) < 1e-290
    return np.stack([energy(states[:, k], J_L, plant) for k in range(n)])  # (n, batch)


def test_energy_conserved_through_the_part_b_simulator_without_input_or_damping():
    E = _quiet_energy(lambda p: replace(p, tau_c=0.0, b_m=0.0, b_L=0.0, c_s=0.0))
    assert np.all(E[0] > 0)
    drift = np.max(np.abs(E - E[0]), axis=0) / E[0]
    assert np.all(drift < 1e-4), drift


def test_energy_non_increasing_through_the_part_b_simulator_with_losses():
    E = _quiet_energy(lambda p: p)
    step_increase = np.diff(E, axis=0) / E[0]
    assert np.max(step_increase) < 1e-9, np.max(step_increase)
    assert np.all(E[-1] < 0.5 * E[0])
