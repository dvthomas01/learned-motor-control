"""Projection onto the slow-variation certificate."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gaingen.adaptive.certificate import (
    load_certificate_config, project_gains, satisfies, storage_energy, violation_count,
)
from gaingen.adaptive.schedule import decision_count, expand_decisions
from gaingen.adaptive.sim import simulate_schedule
from gaingen.config import load_config
from gaingen.controller import gains_from_normalized
from gaingen.stability import closed_loop_radii, is_stable

ROOT = Path(__file__).resolve().parents[2]
CERT = load_certificate_config(ROOT / "configs" / "part_b" / "adaptive.yaml")


def _stable_gain(cfg):
    action = np.array([[0.0, -0.5, 0.0]])
    gains = gains_from_normalized(action, cfg.gain_ranges)
    J = np.array([cfg.load.J_L_nominal])
    assert bool(is_stable(closed_loop_radii(cfg, J, gains), cfg)[0])
    return gains[0], J


def test_a_feasible_proposal_is_unchanged(cfg):
    current, J = _stable_gain(cfg)
    proposed = current.copy()
    out = project_gains(current, proposed, J, cfg, CERT)
    np.testing.assert_array_equal(out[0], proposed)
    assert bool(satisfies(current, proposed, J, cfg, CERT)[0])


def test_projection_holds_ki_and_always_satisfies_the_condition(cfg):
    rng = np.random.default_rng(4)
    current, J = _stable_gain(cfg)
    proposed = gains_from_normalized(rng.uniform(-1, 1, size=(1, 3)), cfg.gain_ranges)[0]
    out = project_gains(current, proposed, J, cfg, CERT)[0]
    assert out[1] == current[1]
    assert bool(satisfies(current, out, J, cfg, CERT)[0])
    again = project_gains(current, out, J, cfg, CERT)[0]
    np.testing.assert_array_equal(again, out)
    chain = np.stack([current, out])
    assert violation_count(chain, float(J[0]), cfg, CERT) == 0


def test_certified_schedules_do_not_increase_storage_after_a_disturbance(cfg):
    rng = np.random.default_rng(11)
    current, J = _stable_gain(cfg)
    short = cfg
    n = short.sim.n_steps + 1
    period = 20
    n_dec = decision_count(n, period)
    decisions = np.repeat(current.reshape(1, 1, 3), n_dec, axis=1)
    J_L = np.repeat(J, 8)
    decisions = np.repeat(decisions, 8, axis=0)
    for row in range(8):
        for step in range(1, n_dec):
            proposal = gains_from_normalized(rng.uniform(-1, 1, size=(1, 3)), cfg.gain_ranges)[0]
            decisions[row, step] = project_gains(decisions[row, step - 1], proposal, J, cfg, CERT)[0]
    schedule = expand_decisions(decisions, n, period)
    # Already at the step, with a load-rate disturbance. Regulation, not a fresh move.
    state = np.zeros((8, 4))
    state[:, 2] = 0.2
    state[:, 3] = 0.5
    states = np.zeros((8, n, 4))
    simulate_schedule(
        schedule, J_L, np.full(8, 0.2), short,
        initial_state=state, J_consistent=J_L, states_out=states,
    )
    stored = np.stack([
        storage_energy(states[:, k, :], J_L, cfg, schedule[:, k, 0], np.full(8, 0.2))
        for k in range(n)
    ])
    rise = np.max(stored - stored[0], axis=0) / np.maximum(stored[0], 1e-9)
    assert np.all(rise <= CERT.energy_tolerance), rise
