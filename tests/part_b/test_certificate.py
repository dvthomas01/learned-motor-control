"""Dwell-time Lyapunov certificate and its projection (brief 6.4)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gaingen.adaptive.certificate import (
    CertificateModel, closed_loop_matrix, load_certificate_config,
)
from gaingen.adaptive.schedule import transfer_scale
from gaingen.baselines.zn import discretize, linear_zn_config, pid_closed_loop
from gaingen.config import load_config
from gaingen.stability import closed_loop_radii, is_stable

ROOT = Path(__file__).resolve().parents[2]
ADAPTIVE_YAML = ROOT / "configs" / "part_b" / "adaptive.yaml"
PRIMARY = ROOT / "configs" / "plant_sumitomo_final.yaml"
PERIOD = 20


@pytest.fixture(scope="module")
def primary():
    return load_config(PRIMARY)


@pytest.fixture(scope="module")
def cert():
    return load_certificate_config(ADAPTIVE_YAML)


def _stable_gains(cfg, J, rng, n):
    """n log-uniform gain sets inside the box that pass Part A at the given loads."""
    lo, hi = np.log(cfg.gain_ranges.low), np.log(cfg.gain_ranges.high)
    out = np.empty((n, 3))
    for i in range(n):
        while True:
            g = np.exp(rng.uniform(lo, hi))
            if is_stable(closed_loop_radii(cfg, np.array([J[i]]), g[None]), cfg)[0]:
                out[i] = g
                break
    return out


def _cases(cfg, n, seed):
    rng = np.random.default_rng(seed)
    J = np.exp(rng.uniform(np.log(cfg.load.J_L_train_min), np.log(cfg.load.J_L_train_max), n))
    g = _stable_gains(cfg, J, rng, n)
    prop = g * np.exp(rng.uniform(-0.25, 0.25, size=(n, 3)))
    return J, g, prop


def test_kernel_matrix_matches_part_a(primary):
    lin = linear_zn_config(primary)
    rng = np.random.default_rng(0)
    for _ in range(20):
        J = float(np.exp(rng.uniform(np.log(0.005), np.log(0.5))))
        g = np.exp(rng.uniform(np.log(primary.gain_ranges.low), np.log(primary.gain_ranges.high)))
        Ad, Bd, C = discretize(lin, J)
        np.testing.assert_array_equal(
            closed_loop_matrix(Ad, Bd, C, *g, primary.sim.dt_control, primary.controller.N_d),
            pid_closed_loop(lin, J, g)[0],
        )


def test_constant_gains_accept_exactly_what_part_a_accepts(primary, cert):
    rng = np.random.default_rng(1)
    n = 300
    J = np.exp(rng.uniform(np.log(0.005), np.log(0.5), n))
    g = np.exp(rng.uniform(np.log(primary.gain_ranges.low), np.log(primary.gain_ranges.high), size=(n, 3)))
    model = CertificateModel(primary, J, cert, PERIOD)
    anchor = model.anchor(g)
    expected = is_stable(closed_loop_radii(primary, J, g), primary)
    assert 0 < expected.sum() < n
    np.testing.assert_array_equal(model.satisfies(anchor, g), expected)


def test_no_change_energy_factor_is_the_hold_contraction(primary, cert):
    J, g, _ = _cases(primary, 30, 2)
    model = CertificateModel(primary, J, cert, PERIOD)
    anchor = model.anchor(g)
    assert np.all(anchor.rho < 1.0)
    np.testing.assert_allclose(model.c_value(anchor, g), anchor.rho, rtol=1e-9)
    dt, N_d = primary.sim.dt_control, primary.controller.N_d
    assert transfer_scale(g[0, 0], g[0, 2], g[0, 0], g[0, 2], N_d, dt) == 1.0


def test_projection_output_satisfies_the_certificate(primary, cert):
    J, g, prop = _cases(primary, 200, 3)
    model = CertificateModel(primary, J, cert, PERIOD)
    anchor = model.anchor(g)
    out, changed = model.project(anchor, prop)
    assert np.all(model.satisfies(anchor, out))
    assert 0 < changed.sum() < len(J)


def test_projection_is_idempotent(primary, cert):
    J, g, prop = _cases(primary, 120, 4)
    model = CertificateModel(primary, J, cert, PERIOD)
    anchor = model.anchor(g)
    once, _ = model.project(anchor, prop)
    twice, changed = model.project(anchor, once)
    np.testing.assert_array_equal(twice, once)
    assert not np.any(changed)


def test_a_satisfying_proposal_passes_through_unchanged(primary, cert):
    J, g, prop = _cases(primary, 200, 5)
    model = CertificateModel(primary, J, cert, PERIOD)
    anchor = model.anchor(g)
    ok = model.satisfies(anchor, prop)
    assert ok.any()
    out, changed = model.project(anchor, prop)
    np.testing.assert_array_equal(out[ok], prop[ok])
    assert not np.any(changed[ok])
    assert np.all(changed[~ok])


def _brute_force(model, anchor, row, target_log, radius, points):
    """Smallest log distance to target among certified grid points in a cube around it."""
    axes = [np.linspace(t - radius, t + radius, points) if model.free[i] else np.array([np.log(anchor.gains[row, i])])
            for i, t in enumerate(target_log)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    grid = grid[np.all((grid >= model.lo) & (grid <= model.hi), axis=1)]
    sub = CertificateModel(model.cfg, np.full(len(grid), model.J[row]), model.cert, model.m)
    sub_anchor = sub.anchor(np.repeat(anchor.gains[row:row + 1], len(grid), axis=0))
    ok = sub.satisfies(sub_anchor, np.exp(grid))
    dist = np.linalg.norm(grid[ok] - target_log, axis=1)
    return float(dist.min()), (axes[0][1] - axes[0][0]) if points > 1 else 0.0


@pytest.mark.parametrize("adapt_ki", [False, True])
def test_projection_is_minimal_against_brute_force(primary, cert, adapt_ki):
    c = replace(cert, adapt_ki=adapt_ki)
    J, g, prop = _cases(primary, 60, 6)
    model = CertificateModel(primary, J, c, PERIOD)
    anchor = model.anchor(g)
    out, changed = model.project(anchor, prop)
    rows = np.flatnonzero(changed)[:4]
    assert len(rows) >= 3
    points = 61 if not adapt_ki else 25
    for row in rows:
        target = np.log(prop[row])
        if not adapt_ki:
            target[1] = np.log(g[row, 1])
        ours = float(np.linalg.norm(np.log(out[row]) - target))
        radius = ours + 0.02
        brute, spacing = _brute_force(model, anchor, row, target, radius, points)
        assert ours <= brute + 0.5 * spacing * np.sqrt(3.0) + 1e-3, (row, ours, brute)


def test_certified_schedules_never_raise_the_linear_model_energy(primary, cert):
    """The guarantee on the model itself: V at each decision boundary does not increase."""
    J, g, _ = _cases(primary, 40, 7)
    model = CertificateModel(primary, J, cert, PERIOD)
    lin = linear_zn_config(primary)
    rng = np.random.default_rng(8)
    n_state = model.Ad.shape[1] + 3
    s = rng.normal(size=(len(J), n_state)) / np.sqrt(model.qdiag)
    anchor = model.anchor(g)
    energy = [model.energy(anchor, s)]
    dt, N_d = primary.sim.dt_control, primary.controller.N_d
    d = model.Ad.shape[1] + 1
    for _ in range(30):
        prop = anchor.gains * np.exp(rng.uniform(-0.25, 0.25, size=(len(J), 3)))
        new, _ = model.project(anchor, prop)
        for b in range(len(J)):
            M = pid_closed_loop(lin, J[b], anchor.gains[b])[0]
            s[b] = np.linalg.matrix_power(M, PERIOD) @ s[b]
            s[b, d] *= transfer_scale(anchor.gains[b, 0], anchor.gains[b, 2], new[b, 0], new[b, 2], N_d, dt)
        anchor = model.anchor(new)
        energy.append(model.energy(anchor, s))
    energy = np.array(energy)
    assert np.all(np.diff(energy, axis=0) <= 1e-9 * energy[:-1])
