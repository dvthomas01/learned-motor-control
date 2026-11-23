"""Feasibility pilot for adaptive gains. No policy is trained.

The case count, seed, CMA budget, and slope limit are declared in
configs/part_b/pilot.yaml. This script does not change them.

(a) CMA-ES on three normalized gains, disturbance included, Part A stability
    required in the objective.
(b) CMA-ES on the five-parameter error law, no projection.
(c) The same law, every decision passed through the projection.

The reported pass includes the certificate for (b) and (c), and Part A's
frozen check for (a). The CMA objective for (b) does not penalize a
certificate violation. That is what makes (b) unconstrained.
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cma
import numpy as np
import yaml

from gaingen.adaptive.certificate import load_certificate_config, violation_count
from gaingen.adaptive.criteria import disturbance_pass
from gaingen.adaptive.disturbances import (
    DURING_MOVE, HOLDING, IMPACT, PAYLOAD, TORQUE_STEP, DisturbanceEvent, load_disturbance_config, sample_event,
)
from gaingen.adaptive.rollout import rollout_fixed, rollout_law
from gaingen.config import load_config
from gaingen.controller import gains_from_normalized
from gaingen.env import sample_tau_ext, training_load_sampler, training_spec_sampler
from gaingen.metrics import compute_metrics
from gaingen.rewards import load_reward_config, violations
from gaingen.specs import Specs, load_spec_config
from gaingen.stability import closed_loop_radii, is_stable

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "results" / "part_b"
WORKERS = 8

_STATE: dict = {}


def _init() -> None:
    os.environ["NUMBA_NUM_THREADS"] = "1"
    cfg = load_config(ROOT / "configs" / "plant_sumitomo_final.yaml")
    spec_cfg = load_spec_config(ROOT / "configs" / "specs_sumitomo_final.yaml", cfg)
    _STATE["cfg"] = cfg
    _STATE["spec_cfg"] = spec_cfg
    _STATE["reward"] = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    _STATE["dcfg"] = load_disturbance_config(ROOT / "configs" / "part_b" / "adaptive.yaml")
    _STATE["cert"] = load_certificate_config(ROOT / "configs" / "part_b" / "adaptive.yaml")
    _STATE["pilot"] = yaml.safe_load((ROOT / "configs" / "part_b" / "pilot.yaml").read_text())["pilot"]


def _specs(case: dict) -> Specs:
    return Specs(
        T_r_max=np.array([case["T_r_max"]]),
        T_s_max=np.array([case["T_s_max"]]),
        OS_max=np.array([case["OS_max"]]),
        A=np.array([case["A"]]),
        e_ss_max=np.array([case["e_ss_max"]]),
    )


def _event(case: dict) -> DisturbanceEvent:
    return DisturbanceEvent(
        case["kind"], case["t_d"], case["timing"], case["delta_tau"],
        case["inertia_factor"], case["pulse_tau"], case["pulse_duration_s"],
    )


def _envelope_objective(resp, specs, event) -> float:
    reward = _STATE["reward"]
    dcfg = _STATE["dcfg"]
    i_max = _STATE["cfg"].plant.i_max
    passed = bool(disturbance_pass(resp, specs, event, reward, dcfg, np.array([True]), i_max)[0])
    if passed:
        return 1.0
    metrics = compute_metrics(resp.t, resp.y, specs.A, resp.i_cmd, resp.i_applied, i_max)
    if bool(metrics.diverged[0]):
        return -20.0
    if event.timing == DURING_MOVE:
        if bool(metrics.unsettled[0]) or bool(metrics.never_rose[0]):
            return -12.0
        over = violations(metrics, specs, reward)[0]
        return -float(np.minimum(over, 2.0).sum())
    k = int(np.searchsorted(resp.t, event.t_d, side="left"))
    deviation = float(np.max(np.abs(resp.y[0, k:] - specs.A[0])) / abs(specs.A[0]))
    return -1.0 - deviation


def _search(x0: np.ndarray, evaluate, pilot: dict, rng: np.random.Generator):
    es = cma.CMAEvolutionStrategy(x0, float(pilot["sigma0"]), {
        "popsize": int(pilot["popsize"]),
        "bounds": [-1.0, 1.0],
        "maxiter": int(pilot["max_generations"]),
        "seed": int(rng.integers(1, 2**31 - 1)),
        "verbose": -9,
    })
    best_x, best_obj = x0.copy(), -np.inf
    while not es.stop():
        X = np.clip(np.asarray(es.ask()), -1.0, 1.0)
        scores = np.array([evaluate(row) for row in X])
        es.tell(list(X), list(-scores))
        i = int(np.argmax(scores))
        if scores[i] > best_obj:
            best_obj = float(scores[i])
            best_x = X[i].copy()
        if bool(pilot["stop_at_pass"]) and best_obj >= 1.0:
            break
    return best_x, best_obj


def _run_case(case: dict) -> dict:
    cfg = _STATE["cfg"]
    dcfg = _STATE["dcfg"]
    cert = _STATE["cert"]
    pilot = _STATE["pilot"]
    specs = _specs(case)
    event = _event(case)
    rng = np.random.default_rng(int(case["search_seed"]))
    slope = float(pilot["slope_limit"])
    period = dcfg.decision_period

    def score_fixed(action: np.ndarray) -> float:
        gains = gains_from_normalized(action.reshape(1, 3), cfg.gain_ranges)[0]
        radii = closed_loop_radii(cfg, np.array([case["J_L"]]), gains.reshape(1, 3))
        if not bool(is_stable(radii, cfg)[0]):
            return -30.0
        resp = rollout_fixed(gains, case["J_L"], case["A"], case["tau_ext"], event, cfg)
        return _envelope_objective(resp, specs, event)

    def score_law(action: np.ndarray, project: bool) -> float:
        resp, _, _ = rollout_law(
            action, case["J_L"], case["A"], case["T_r_max"], case["tau_ext"], event, cfg,
            period, slope, project, cert,
        )
        return _envelope_objective(resp, specs, event)

    fixed_x, _ = _search(np.zeros(3), score_fixed, pilot, rng)
    law_x, _ = _search(np.zeros(5), lambda a: score_law(a, False), pilot, rng)
    proj_x, _ = _search(np.zeros(5), lambda a: score_law(a, True), pilot, rng)

    fixed_gains = gains_from_normalized(fixed_x.reshape(1, 3), cfg.gain_ranges)[0]
    fixed_resp = rollout_fixed(fixed_gains, case["J_L"], case["A"], case["tau_ext"], event, cfg)
    law_resp, law_gains, _ = rollout_law(
        law_x, case["J_L"], case["A"], case["T_r_max"], case["tau_ext"], event, cfg,
        period, slope, False, cert,
    )
    proj_resp, proj_gains, intervened = rollout_law(
        proj_x, case["J_L"], case["A"], case["T_r_max"], case["tau_ext"], event, cfg,
        period, slope, True, cert,
    )
    i_max = cfg.plant.i_max
    reward = _STATE["reward"]
    fixed_stable = bool(is_stable(closed_loop_radii(cfg, np.array([case["J_L"]]), fixed_gains.reshape(1, 3)), cfg)[0])
    law_violations = violation_count(law_gains, case["J_L"], cfg, cert)
    proj_violations = violation_count(proj_gains, case["J_L"], cfg, cert)
    n_dec = int(len(law_gains))
    return {
        "index": int(case["index"]),
        "kind": case["kind"],
        "timing": case["timing"],
        "a_pass": bool(disturbance_pass(fixed_resp, specs, event, reward, dcfg, np.array([fixed_stable]), i_max)[0]),
        "b_pass": bool(disturbance_pass(law_resp, specs, event, reward, dcfg, np.array([law_violations == 0]), i_max)[0]),
        "c_pass": bool(disturbance_pass(proj_resp, specs, event, reward, dcfg, np.array([proj_violations == 0]), i_max)[0]),
        "b_envelope": bool(disturbance_pass(law_resp, specs, event, reward, dcfg, np.array([True]), i_max)[0]),
        "c_envelope": bool(disturbance_pass(proj_resp, specs, event, reward, dcfg, np.array([True]), i_max)[0]),
        "b_violations": int(law_violations),
        "c_violations": int(proj_violations),
        "c_interventions": int(intervened),
        "n_decisions": n_dec,
    }


def _cases(pilot: dict, cfg, spec_cfg, dcfg) -> list[dict]:
    rng = np.random.default_rng(int(pilot["seed"]))
    n = int(pilot["n_cases"])
    loads = training_load_sampler(cfg)(rng, n)
    specs = training_spec_sampler(spec_cfg)(rng, n)
    torque = sample_tau_ext(n, cfg, rng)
    kinds = [TORQUE_STEP] * 67 + [PAYLOAD] * 67 + [IMPACT] * 66
    if len(kinds) != n:
        raise RuntimeError(f"kind list has length {len(kinds)}, expected {n}")
    rows = []
    for i in range(n):
        timing = DURING_MOVE if i % 2 == 0 else HOLDING
        event = sample_event(
            float(specs.T_s_max[i]), cfg.sim.horizon_s, cfg, dcfg, rng,
            kind=kinds[i], timing=timing,
        )
        rows.append({
            "index": i,
            "search_seed": int(rng.integers(1, 2**31 - 1)),
            "J_L": float(loads[i]),
            "tau_ext": float(torque[i]),
            "T_r_max": float(specs.T_r_max[i]),
            "T_s_max": float(specs.T_s_max[i]),
            "OS_max": float(specs.OS_max[i]),
            "A": float(specs.A[i]),
            "e_ss_max": float(specs.e_ss_max[i]),
            "kind": event.kind,
            "timing": event.timing,
            "t_d": event.t_d,
            "delta_tau": event.delta_tau,
            "inertia_factor": event.inertia_factor,
            "pulse_tau": event.pulse_tau,
            "pulse_duration_s": event.pulse_duration_s,
        })
    return rows


def _summarize(rows: list[dict]) -> dict:
    a = np.array([row["a_pass"] for row in rows])
    b = np.array([row["b_pass"] for row in rows])
    c = np.array([row["c_pass"] for row in rows])
    improvement = int(b.sum() - a.sum())
    kept = int(c.sum() - a.sum())
    gate_b = improvement >= 5
    gate_c = kept >= (2.0 / 3.0) * improvement
    gate_v = int(sum(row["c_violations"] for row in rows)) == 0
    groups = {}
    for kind in (TORQUE_STEP, PAYLOAD, IMPACT):
        for timing in (DURING_MOVE, HOLDING):
            mask = [row["kind"] == kind and row["timing"] == timing for row in rows]
            picked = [row for row, keep in zip(rows, mask) if keep]
            groups[f"{kind}/{timing}"] = {
                "n": len(picked),
                "a_pass": int(sum(row["a_pass"] for row in picked)),
                "b_pass": int(sum(row["b_pass"] for row in picked)),
                "c_pass": int(sum(row["c_pass"] for row in picked)),
                "b_violations": int(sum(row["b_violations"] for row in picked)),
                "c_violations": int(sum(row["c_violations"] for row in picked)),
                "c_interventions": int(sum(row["c_interventions"] for row in picked)),
            }
    decisions = int(sum(row["n_decisions"] for row in rows))
    return {
        "n": len(rows),
        "a_pass": int(a.sum()),
        "b_pass": int(b.sum()),
        "c_pass": int(c.sum()),
        "b_envelope_pass": int(sum(row["b_envelope"] for row in rows)),
        "c_envelope_pass": int(sum(row["c_envelope"] for row in rows)),
        "only_b": int(np.sum(b & ~a)),
        "only_c": int(np.sum(c & ~a)),
        "only_adaptive": int(np.sum((b | c) & ~a)),
        "b_violation_total": int(sum(row["b_violations"] for row in rows)),
        "b_cases_with_a_violation": int(sum(row["b_violations"] > 0 for row in rows)),
        "c_violation_total": int(sum(row["c_violations"] for row in rows)),
        "c_interventions": int(sum(row["c_interventions"] for row in rows)),
        "c_intervention_rate": float(sum(row["c_interventions"] for row in rows) / max(decisions, 1)),
        "groups": groups,
        "gate": {
            "b_beats_a_by_5_cases": gate_b,
            "c_keeps_two_thirds": bool(gate_c),
            "c_has_zero_violations": gate_v,
            "passed": bool(gate_b and gate_c and gate_v),
            "improvement_b_minus_a": improvement,
            "improvement_c_minus_a": kept,
        },
    }


def main() -> None:
    _init()
    cases = _cases(_STATE["pilot"], _STATE["cfg"], _STATE["spec_cfg"], _STATE["dcfg"])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "pilot_cases.npz", **{
        key: np.array([row[key] for row in cases])
        for key in cases[0] if key not in ("kind", "timing")
    })
    # Strings do not belong in a numeric save. Write them beside it.
    (OUT / "pilot_cases_labels.txt").write_text("".join(
        f"{row['index']} {row['kind']} {row['timing']}\n" for row in cases
    ))
    rows = []
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init) as pool:
        for done, row in enumerate(pool.map(_run_case, cases), start=1):
            rows.append(row)
            print(f"{done}/{len(cases)} a={row['a_pass']} b={row['b_pass']} c={row['c_pass']}", flush=True)
    summary = _summarize(rows)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    report = {
        "commit": commit,
        "dirty": dirty,
        "config": "configs/part_b/pilot.yaml",
        "plant": "configs/plant_sumitomo_final.yaml",
        "budget": _STATE["pilot"],
        "summary": summary,
        "rows": rows,
    }
    (OUT / "pilot.yaml").write_text(yaml.safe_dump(report, sort_keys=False))
    print(yaml.safe_dump({"summary": summary, "commit": commit, "dirty": dirty}, sort_keys=False))


if __name__ == "__main__":
    main()
