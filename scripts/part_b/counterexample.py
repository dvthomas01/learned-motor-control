"""Search for a frozen-stable gain schedule that still grows or diverges.

Budget, plant, and the two CMA starts are declared in configs/part_b/pilot.yaml.
The budget is not a function of the result. Each phase is scored only when
every phase passes Part A's frozen spectral-radius check. The objective is
the late position error, or a larger value when the response diverges.
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import subprocess
from pathlib import Path

import cma
import numpy as np
import yaml

from gaingen.adaptive.certificate import storage_energy
from gaingen.adaptive.sim import simulate_schedule
from gaingen.config import load_config
from gaingen.controller import gains_from_normalized
from gaingen.metrics import DIVERGENCE_FACTOR, compute_metrics
from gaingen.stability import closed_loop_radii, is_stable

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "results" / "part_b"


def _commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _phases(x: np.ndarray, cfg, n_phases: int) -> np.ndarray:
    action = np.asarray(x, dtype=float).reshape(n_phases, 3)
    return gains_from_normalized(np.clip(action, -1.0, 1.0), cfg.gain_ranges)


def _schedule(gains: np.ndarray, n: int) -> np.ndarray:
    schedule = np.zeros((1, n, 3), dtype=float)
    edges = np.linspace(0, n, len(gains) + 1).astype(int)
    for i, row in enumerate(gains):
        schedule[0, edges[i]:edges[i + 1]] = row
    return schedule


def _stable_phases(gains: np.ndarray, J_L: float, cfg) -> bool:
    radii = closed_loop_radii(cfg, np.full(len(gains), J_L), gains)
    return bool(np.all(is_stable(radii, cfg)))


def _score(x, cfg, J_L: float, amplitude: float, n_phases: int) -> float:
    gains = _phases(x, cfg, n_phases)
    if not _stable_phases(gains, J_L, cfg):
        return -1.0
    n = cfg.sim.n_steps + 1
    schedule = _schedule(gains, n)
    resp, _ = simulate_schedule(schedule, np.array([J_L]), amplitude, cfg)
    metrics = compute_metrics(
        resp.t, resp.y, np.array([amplitude]), resp.i_cmd, resp.i_applied, cfg.plant.i_max,
    )
    if bool(metrics.diverged[0]) or not np.isfinite(resp.y).all():
        peak = float(np.nanmax(np.abs(resp.y)))
        return 10.0 + min(peak / abs(amplitude), 100.0)
    late = resp.y[0, (3 * n) // 4:]
    return float(np.max(np.abs(late - amplitude)) / abs(amplitude))


def main() -> None:
    raw = yaml.safe_load((ROOT / "configs" / "part_b" / "pilot.yaml").read_text())
    block = raw["counterexample"]
    cfg = load_config(ROOT / "configs" / "plant_sumitomo_final.yaml")
    J_L = float(block["J_L"])
    amplitude = float(block["amplitude"])
    n_phases = int(block["n_phases"])
    rng = np.random.default_rng(int(block["seed"]))
    starts = [np.zeros(n_phases * 3)]
    alternate = np.zeros((n_phases, 3))
    for i in range(n_phases):
        alternate[i] = (0.8, -0.8, 0.0) if i % 2 == 0 else (-0.8, -0.8, 0.5)
    starts.append(alternate.reshape(-1))
    best_x, best_score = None, -np.inf
    n_evals = 0
    for x0 in starts[: int(block["restarts"])]:
        es = cma.CMAEvolutionStrategy(x0, float(block["sigma0"]), {
            "popsize": int(block["popsize"]),
            "bounds": [-1.0, 1.0],
            "maxiter": int(block["max_generations"]),
            "seed": int(rng.integers(1, 2**31 - 1)),
            "verbose": -9,
        })
        while not es.stop():
            X = np.clip(np.asarray(es.ask()), -1.0, 1.0)
            scores = np.array([
                _score(row, cfg, J_L, amplitude, n_phases) for row in X
            ])
            n_evals += len(X)
            es.tell(list(X), list(-scores))
            i = int(np.argmax(scores))
            if scores[i] > best_score:
                best_score = float(scores[i])
                best_x = X[i].copy()
    gains = _phases(best_x, cfg, n_phases)
    n = cfg.sim.n_steps + 1
    schedule = _schedule(gains, n)
    states = np.zeros((1, n, 4))
    resp, _ = simulate_schedule(
        schedule, np.array([J_L]), amplitude, cfg, states_out=states,
    )
    stored = np.array([
        storage_energy(states[:, k, :], np.array([J_L]), cfg, schedule[:, k, 0], np.array([amplitude]))[0]
        for k in range(n)
    ])
    base = max(float(stored[0]), 1e-9)
    rise = float(np.max(stored - stored[0]) / base)
    metrics = compute_metrics(
        resp.t, resp.y, np.array([amplitude]), resp.i_cmd, resp.i_applied, cfg.plant.i_max,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    report = {
        "commit": _commit(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
        "config": "configs/part_b/pilot.yaml",
        "plant": "configs/plant_sumitomo_final.yaml",
        "budget": {key: block[key] for key in ("seed", "popsize", "max_generations", "restarts", "sigma0", "n_phases")},
        "n_evals": n_evals,
        "best_objective": best_score,
        "diverged": bool(metrics.diverged[0]),
        "divergence_factor": DIVERGENCE_FACTOR,
        "late_error_over_amplitude": None if bool(metrics.diverged[0]) else best_score,
        "max_relative_storage_rise": rise,
        "every_phase_frozen_stable": _stable_phases(gains, J_L, cfg),
        "gains": gains.tolist(),
        "found_divergence_or_late_error_above_one_step": bool(metrics.diverged[0] or (best_score > 1.0 and not bool(metrics.diverged[0]))),
    }
    (OUT / "counterexample.yaml").write_text(yaml.safe_dump(report, sort_keys=False))
    np.savez(
        OUT / "counterexample_trace.npz",
        t=resp.t[::10], y=resp.y[0, ::10], storage=stored[::10], gains=gains,
    )
    print(yaml.safe_dump(report, sort_keys=False))


if __name__ == "__main__":
    main()
