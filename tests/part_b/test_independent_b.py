"""Compare the independent Part B simulator with the main one (brief B10 item).

``independent_sim_b`` shares no code with the main simulator. This file
imports the main code only to compare against it. The 500-case comparison is
the agreement gate and runs by default; the 60-case subset is a fast smoke test.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from tests.part_b import independent_sim_b as ind

ROOT = Path(__file__).resolve().parents[2]
SUBSET_CASES = 60
FULL_CASES = 500
AGREEMENT_TARGET = 0.99
# First sample whose |y_independent - y_main| / |A| exceeds this is reported.
DIVERGE_REPORT = 1e-3
FORBIDDEN = (
    "gaingen.sim", "gaingen.controller", "gaingen.plant",
    "gaingen.metrics", "gaingen.stability", "gaingen.adaptive",
)


# --- independence -----------------------------------------------------------


def _imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text())
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                names.append("." * node.level + (node.module or ""))
            else:
                names.append(node.module or "")
                names.extend(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def test_independent_module_imports_no_main_simulator_code():
    names = _imported_modules(Path(ind.__file__))
    bad = [n for n in names if any(n == f or n.startswith(f + ".") for f in FORBIDDEN)]
    relative = [n for n in names if n.startswith(".")]
    gaingen_any = [n for n in names if n == "gaingen" or n.startswith("gaingen.")]
    assert not bad, bad
    assert not relative, relative
    # Stronger than the rule: nothing from gaingen at all.
    assert not gaingen_any, gaingen_any


def test_import_check_catches_a_forbidden_import(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text("from gaingen.adaptive.sim import simulate_schedule\nimport gaingen.plant\n")
    names = _imported_modules(probe)
    assert any(n.startswith("gaingen.adaptive") for n in names)
    assert "gaingen.plant" in names


# --- the independent model on its own ----------------------------------------


@pytest.fixture(scope="module")
def plant() -> ind.Plant:
    return ind.load_plant(ROOT / "configs" / "plant_sumitomo_final.yaml")


def _open_loop(plant, events, n_samples, J_L=0.05):
    """Zero current command: the plant alone, driven only by the events."""
    batch = len(events)
    return ind.integrate_open_loop(
        np.zeros((batch, n_samples)), np.full(batch, J_L), np.zeros(batch),
        events, ind.broadcast(plant, batch), n_samples,
    )


def _total_momentum(p, state, J):
    """J_L omega_L + N J_m omega_m, N·m·s at the output. Spring, damper, and backlash are internal."""
    return J * state[3] + p.N * p.J_m * state[1]


def test_impact_momentum_change_equals_the_pulse_integral(plant):
    p = ind.with_overrides(plant, friction=False, b_m=0.0, b_L=0.0)
    # Start and end off the sample and substep grids on purpose.
    event = ind.Event("impact", 0.05031, "holding", 0.0, 1.0, 12.0, 0.00713)
    state, J = _open_loop(p, [event], n_samples=200)
    np.testing.assert_allclose(_total_momentum(p, state, J)[0], 12.0 * 0.00713, rtol=1e-9)


def test_payload_change_conserves_load_angular_momentum(plant):
    p = ind.with_overrides(plant, friction=False, b_m=0.0, b_L=0.0)
    kick = ind.Event("impact", 0.0, "during_move", 0.0, 1.0, 5.0, 0.004)
    payload = ind.Event("payload", 0.03007, "holding", 0.0, 1.7, 0.0, 0.0)
    state, J = _open_loop(p, [(kick, payload)], n_samples=200)
    np.testing.assert_allclose(J[0], 0.05 * 1.7)
    np.testing.assert_allclose(_total_momentum(p, state, J)[0], 5.0 * 0.004, rtol=1e-9)
    # Keeping omega_L instead of J omega_L would break the balance.
    assert abs(state[3][0]) > 0.0


def test_constant_torque_step_gives_the_analytic_static_offset(plant):
    """With K_i = 0, no feedforward, held torque tau: offset = tau / (K_p * K_t N eta)."""
    p = ind.with_overrides(plant, friction=False, backlash=False, b_L=0.0, b_m=0.0)
    kp, kd = 10.0, 0.4  # PD radius 0.988 at J_L = 0.05: settled long before 2 s
    n = int(round(p.horizon / p.dt)) + 1
    sched = np.tile(np.array([kp, 0.0, kd]), (1, n, 1))
    tau = 1.0
    t, y, _ = ind.simulate(sched, np.array([0.05]), np.array([0.2]), np.array([tau]), [None], np.zeros(1), ind.broadcast(p, 1))
    offset = tau / (kp * p.K_t * p.N * p.eta)
    np.testing.assert_allclose(y[0, -1] - 0.2, offset, rtol=1e-4)


def test_feedforward_holds_the_torque_and_the_integrator_stays_near_zero(plant):
    p = ind.with_overrides(plant, friction=False)
    n = int(round(p.horizon / p.dt)) + 1
    sched = np.tile(np.array([10.0, 50.0, 0.4]), (1, n, 1))
    tau = np.array([1.5])
    i_ff = ind.feedforward(tau, p)
    _, _, _, integral = ind.simulate(
        sched, np.array([0.05]), np.array([0.2]), tau, [None], i_ff, ind.broadcast(p, 1), return_integral=True,
    )
    assert abs(integral[0]) < 1e-3 * abs(i_ff[0])


def test_my_bumpless_rule_keeps_the_command_and_the_filtered_rate(plant):
    """Brief 4.1: on a K_p or K_d change the switch-sample command equals the old gains' command.

    In rate form, D = -K_d v with v the old filter's rate, D' = -K_d' v, and the
    integrator absorbs (K_p - K_p') e + (D - D'). A K_i change needs nothing.
    """
    dt, N_d = plant.dt, plant.N_d
    integral, rate, y_prev, r, meas = 0.1, 0.8, 0.020, 0.5, 0.023
    e = r - meas
    old = np.array([20.0, 5.0, 1.5])
    rate_old = ind.filter_rate(rate, meas - y_prev, old, dt, N_d)
    u_old = old[0] * e + integral - old[2] * rate_old
    for new in ((40.0, 5.0, 1.5), (20.0, 5.0, 4.0), (8.0, 70.0, 0.4), (20.0, 90.0, 1.5)):
        new = np.array(new)
        u, (integral_new, rate_new) = ind.pid_step(integral, rate, y_prev, r, meas, new, old, 0.0, np.inf, dt, N_d)
        assert rate_new == rate_old
        np.testing.assert_allclose(u, u_old, rtol=1e-14)
        absorbed = integral + (old[0] - new[0]) * e - (old[2] - new[2]) * rate_old
        np.testing.assert_allclose(integral_new, absorbed + new[1] * dt * e, rtol=1e-14)


def test_my_bumpless_rule_from_zero_kd_starts_the_new_derivative_at_zero(plant):
    """Brief 4.1: D' = 0 when K_d = 0, so the new filter starts from a zero rate."""
    dt, N_d = plant.dt, plant.N_d
    integral, rate, y_prev, r, meas = 0.1, 0.0, 0.020, 0.5, 0.023
    old = np.array([20.0, 5.0, 0.0])
    new = np.array([20.0, 5.0, 1.0])
    u_old = old[0] * (r - meas) + integral
    u, (_, rate_new) = ind.pid_step(integral, rate, y_prev, r, meas, new, old, 0.0, np.inf, dt, N_d)
    assert rate_new == 0.0
    np.testing.assert_allclose(u, u_old, rtol=1e-14)


def test_my_pid_matches_part_a_recursion_at_constant_gains(plant):
    """Same gains every sample: the rate form equals Part A's ampere form to rounding."""
    dt, N_d = plant.dt, plant.N_d
    g = np.array([25.0, 40.0, 1.2])
    tf = g[2] / (g[0] * N_d)
    rng = np.random.default_rng(3)
    meas = np.cumsum(rng.normal(0.0, 1e-3, 50))
    deriv = 0.0
    integral = 0.0
    rate = 0.0
    integral_ind = 0.0
    for k in range(1, 50):
        deriv = (tf * deriv - g[2] * (meas[k] - meas[k - 1])) / (tf + dt)
        u_ref = g[0] * (0.3 - meas[k]) + integral + deriv
        integral += g[1] * dt * (0.3 - meas[k])
        u, (integral_ind, rate) = ind.pid_step(integral_ind, rate, meas[k - 1], 0.3, meas[k], g, g, 0.0, np.inf, dt, N_d)
        np.testing.assert_allclose(u, u_ref, rtol=1e-12, atol=1e-15)


def test_main_switch_matches_my_rule_with_a_moving_measurement(plant):
    """Main bumpless_switch, then the new-gain PID step, against my switch sample (nonzero increment)."""
    from gaingen.adaptive.schedule import bumpless_switch
    from gaingen.controller import pid_scalar

    dt, N_d = plant.dt, plant.N_d
    r, y0, y1, y2 = 0.5, 0.0, 0.02, 0.025
    old = np.array([20.0, 5.0, 1.5])
    _, integral, deriv = pid_scalar(0.0, 0.0, y0, r, y1, old[0], old[1], old[2], dt, N_d, np.inf)
    _, (integral_ind, rate) = ind.pid_step(0.0, 0.0, y0, r, y1, old, old, 0.0, np.inf, dt, N_d)
    np.testing.assert_allclose(integral, integral_ind, rtol=1e-12)
    u_old, _, _ = pid_scalar(integral, deriv, y1, r, y2, old[0], old[1], old[2], dt, N_d, np.inf)
    for new in ((40.0, 5.0, 0.6), (8.0, 70.0, 4.0), (20.0, 5.0, 3.0)):
        new = np.array(new)
        i_sw, d_sw = bumpless_switch(integral, deriv, y1, r, y2, old[0], old[2], new[0], new[2], N_d, dt)
        u_main, i_main, d_main = pid_scalar(i_sw, d_sw, y1, r, y2, new[0], new[1], new[2], dt, N_d, np.inf)
        u_ind, (i_ind, rate_ind) = ind.pid_step(integral, rate, y1, r, y2, new, old, 0.0, np.inf, dt, N_d)
        np.testing.assert_allclose(u_main, u_old, rtol=1e-12)
        np.testing.assert_allclose(u_ind, u_main, rtol=1e-12)
        np.testing.assert_allclose(i_ind, i_main, rtol=1e-12)
        np.testing.assert_allclose(-new[2] * rate_ind, d_main, rtol=1e-12)


# --- comparison with the main simulator --------------------------------------


@pytest.fixture(scope="module")
def main_context():
    from gaingen.adaptive.disturbances import load_disturbance_config
    from gaingen.config import load_config
    from gaingen.rewards import load_reward_config
    from gaingen.specs import load_spec_config

    cfg = load_config(ROOT / "configs" / "plant_sumitomo_final.yaml")
    spec_cfg = load_spec_config(ROOT / "configs" / "specs_sumitomo_final.yaml", cfg)
    reward_cfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    dcfg = load_disturbance_config(str(ROOT / "configs" / "part_b" / "adaptive.yaml"))
    return cfg, reward_cfg, dcfg


def _main_outcomes(cases: ind.Cases, ctx):
    from gaingen.adaptive.disturbances import DisturbanceEvent, apply_event
    from gaingen.adaptive.feedforward import feedforward_current
    from gaingen.adaptive.metrics import episode_outcome, segment_stability
    from gaingen.adaptive.randomization import randomized_config
    from gaingen.adaptive.sim import simulate_schedule
    from gaingen.specs import Specs

    cfg, reward_cfg, dcfg = ctx
    n = cfg.sim.n_steps + 1
    t = np.arange(n) * cfg.sim.dt_control
    y = np.empty((len(cases.J_L), n))
    passed = np.empty(len(cases.J_L), dtype=bool)
    parts = []
    for i in range(len(cases.J_L)):
        draw = cases.draws[i]
        cfg_i = cfg if draw is None else randomized_config(cfg, draw)
        ev = cases.events[i]
        main_ev = None if ev is None else DisturbanceEvent(
            ev.kind, ev.t_d, ev.timing, ev.delta_tau, ev.factor, ev.pulse_tau, ev.duration,
        )
        inertia, torque = apply_event(main_ev, t, cases.J_L[i], cases.tau_ext[i])
        i_ff = feedforward_current(np.array([cases.tau_hat[i]]), cfg_i) if cases.ff_on[i] else np.zeros(1)
        sched = cases.schedule[i:i + 1]
        resp, _ = simulate_schedule(
            sched, cases.J_L[i:i + 1], cases.spec["A"][i:i + 1], cfg_i,
            tau_profile=torque[None, :], J_profile=inertia[None, :], i_ff=i_ff,
        )
        stable = segment_stability(sched, inertia[None, :], cfg_i)
        specs = Specs(**{k: cases.spec[k][i:i + 1] for k in ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")})
        out = episode_outcome(resp, specs, [main_ev], reward_cfg, dcfg, stable, cfg_i.plant.i_max)
        y[i] = resp.y[0]
        passed[i] = bool(out.passed[0])
        parts.append({
            name: bool(getattr(out, name)[0]) for name in (
                "diverged", "unsettled", "stable", "rise_ok", "settle_ok", "overshoot_ok",
                "e_ss_ok", "peak_ok", "recovery_ok",
            )
        })
    return t, y, passed, parts


def compare(n_cases: int, ctx) -> dict:
    cases = ind.make_cases(n_cases, ind.CASE_SEED)
    mine = ind.run_cases(cases, ROOT)
    t, y_main, pass_main, parts_main = _main_outcomes(cases, ctx)
    amp = np.abs(cases.spec["A"])[:, None]
    err = np.abs(mine["y"] - y_main) / amp
    agree = mine["passed"] == pass_main
    disagreements = []
    for i in np.flatnonzero(~agree):
        # NaN counts as diverging: only one side went non-finite.
        over = np.flatnonzero(~(err[i] <= DIVERGE_REPORT))
        disagreements.append({
            "case": int(i),
            "seed": ind.CASE_SEED,
            "split_index": int(cases.split_index[i]),
            "independent": {k: bool(v[i]) for k, v in mine["parts"].items()},
            "main": parts_main[i],
            "first_diverging_sample": int(over[0]) if len(over) else None,
            "max_rel_error": float(err[i].max()),
            "event": cases.events[i],
            "shape": cases.shape[i],
            "randomized": cases.draws[i] is not None,
            "ff_on": bool(cases.ff_on[i]),
        })
    per_case_max = err.max(axis=1)
    return {
        "n": n_cases,
        "agreement": float(np.mean(agree)),
        "pass_rate_independent": float(np.mean(mine["passed"])),
        "pass_rate_main": float(np.mean(pass_main)),
        "median_rel_error": float(np.median(err)),
        "p99_rel_error": float(np.quantile(err, 0.99)),
        "max_rel_error": float(err.max()),
        "median_case_max": float(np.median(per_case_max)),
        "p95_case_max": float(np.quantile(per_case_max, 0.95)),
        "disagreements": disagreements,
        "cases": cases,
    }


def _report(result: dict) -> dict:
    summary = {k: v for k, v in result.items() if k not in ("disagreements", "cases")}
    print("\nxcheck summary:", summary)
    for d in result["disagreements"]:
        print("xcheck disagreement:", d)
    return summary


def _check(result: dict) -> None:
    summary = _report(result)
    assert result["agreement"] >= AGREEMENT_TARGET, (summary, result["disagreements"])
    assert result["median_rel_error"] < 1e-3, summary


def test_seeded_subset_smoke_test_against_the_main_simulator(main_context):
    """Fast smoke test: median trajectory error only.

    The agreement gate (>= 99% on >= 500 cases) is
    test_full_500_cases_agree_with_the_main_simulator. One disagreement in 60
    cases would already be below 99%, so the subset does not assert agreement.
    """
    result = compare(SUBSET_CASES, main_context)
    _report(result)
    assert result["median_rel_error"] < 1e-3, result["agreement"]


def test_full_500_cases_agree_with_the_main_simulator(main_context):
    result = compare(FULL_CASES, main_context)
    cases = result["cases"]
    # The mix the brief asks for is really present.
    kinds = {None if e is None else e.kind for e in cases.events}
    assert kinds == {None, "torque_step", "payload", "impact"}
    assert {e.timing for e in cases.events if e is not None} == {"during_move", "holding"}
    assert set(cases.shape) == set(ind.SHAPES)
    assert cases.ff_on.any() and (~cases.ff_on).any()
    assert any(d is None for d in cases.draws) and any(d is not None for d in cases.draws)
    _check(result)


# --- certificate decisions ----------------------------------------------------


def _main_certificate_ok():
    from gaingen.adaptive import interfaces

    return interfaces.certificate_ok


def test_certificate_decisions_match():
    """Placeholder until cert lands: builds the 500 gain pairs, compares nothing yet."""
    gains_prev, gains_next = ind.certificate_cases(FULL_CASES, ind.CASE_SEED)
    assert gains_prev.shape == gains_next.shape == (FULL_CASES, 3)
    certificate_ok = _main_certificate_ok()
    try:
        certificate_ok(gains_prev[:1], gains_next[:1], None, None)
    except NotImplementedError:
        pytest.skip("certificate_ok is still the interfaces stub on part-b; cert has not landed")
    except Exception:  # noqa: BLE001 - a real implementation rejects the None context
        pass
    pytest.skip("certificate landed: implement ind.certificate_ok from docs/part_b_certificate.md first")
