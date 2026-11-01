"""2D B2: inertia bins by load, torque bins by the load-torque estimate.

Inertia bins stay at gain_table.n_bins (10, log-spaced). Torque bins are uniform
on [-fraction_max, fraction_max]. Try n_torque_bins_candidates in order. Keep
the smallest count where every cell passes all of its oracle-feasible tuning
points. If none do, keep the last count and write the failing cells.

A tuning point counts in the reference-spec search only if the oracle can meet
the reference spec there. Points that never do are excluded and logged. A cell
whose points are all excluded still gets the oracle's worst-case gains.

    GAINGEN_PLANT_CONFIG=configs/plant_sumitomo_final.yaml \
        .venv-arm/bin/python scripts/run_b2_2d.py --specs configs/specs_sumitomo_final.yaml --workers 8
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _point_oracle(args):
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    from gaingen.baselines.gain_table import load_gain_table_config
    from gaingen.baselines.oracle import load_oracle_config, tune
    from gaingen.config import load_config
    from gaingen.rewards import load_reward_config
    from gaingen.specs import Specs, load_spec_config

    T_r, T_s, J_L, tau, seed, specs_path = args
    cfg = load_config()
    spec_cfg = load_spec_config(specs_path, cfg)
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    ocfg = load_oracle_config()
    g = load_gain_table_config()
    specs = Specs(
        T_r_max=np.array([T_r]), T_s_max=np.array([T_s]), OS_max=np.array([g.OS_max]),
        A=np.array([g.A]), e_ss_max=np.array([spec_cfg.e_ss_fraction * g.A]),
    )
    res = tune(
        specs, np.array([J_L]), cfg, spec_cfg, rcfg, ocfg.m_cap, ocfg.budget,
        np.random.default_rng(seed), tau_ext=np.array([tau]),
    )
    return {"passed": bool(res.passed), "objective": float(res.objective),
            "K_p": float(res.gains[0]), "K_i": float(res.gains[1]), "K_d": float(res.gains[2])}


def _cell_oracle(args):
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    from gaingen.baselines.gain_table import load_gain_table_config
    from gaingen.baselines.oracle import load_oracle_config, tune
    from gaingen.config import load_config
    from gaingen.rewards import load_reward_config
    from gaingen.specs import Specs, load_spec_config

    T_r, T_s, J_L, tau, seed, specs_path, best_effort = args
    cfg = load_config()
    spec_cfg = load_spec_config(specs_path, cfg)
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    ocfg = load_oracle_config()
    g = load_gain_table_config()
    specs = Specs(
        T_r_max=np.full(len(J_L), T_r), T_s_max=np.full(len(J_L), T_s),
        OS_max=np.full(len(J_L), g.OS_max), A=np.full(len(J_L), g.A),
        e_ss_max=np.full(len(J_L), spec_cfg.e_ss_fraction * g.A),
    )
    res = tune(
        specs, np.asarray(J_L, dtype=float), cfg, spec_cfg, rcfg, ocfg.m_cap, ocfg.budget,
        np.random.default_rng(seed), tau_ext=np.asarray(tau, dtype=float),
    )
    return {
        "passed": bool(res.passed), "objective": float(res.objective), "best_effort": bool(best_effort),
        "K_p": float(res.gains[0]), "K_i": float(res.gains[1]), "K_d": float(res.gains[2]),
        "n_points": int(len(J_L)),
    }


def _cells(cfg, split, n_inertia: int, n_torque: int, rated: float, fraction_max: float):
    from gaingen.baselines.gain_table import bin_loads, bin_tuning_loads, cell_torque_fractions, torque_fraction_edges

    lo, _, hi = bin_loads(cfg, n_inertia)
    inertia_edges = np.append(lo, hi[-1])
    torque_edges = torque_fraction_edges(n_torque, fraction_max)
    loads = bin_tuning_loads(cfg, n_inertia, split)
    cells = []
    for i, J in enumerate(loads):
        for j, fr in enumerate(cell_torque_fractions(torque_edges)):
            tau = fr * rated
            cells.append({
                "i": i, "j": j,
                "J": np.repeat(J, len(tau)),
                "tau": np.tile(tau, len(J)),
            })
    return inertia_edges, torque_edges, cells


def _unique_points(cells):
    seen = {}
    order = []
    for cell in cells:
        for J, tau in zip(cell["J"], cell["tau"]):
            key = (round(float(J), 12), round(float(tau), 8))
            if key not in seen:
                seen[key] = len(order)
                order.append(key)
    return order, seen


def _run_count(n_torque, cfg, split, g, spec_cfg, specs_path, rated, fraction_max, workers, seed, out_dir):
    from gaingen.baselines.gain_table import search_reference_excluding

    n_inertia = g.n_bins
    inertia_edges, torque_edges, cells = _cells(cfg, split, n_inertia, n_torque, rated, fraction_max)
    unique, index = _unique_points(cells)
    ids = np.arange(len(unique))
    already = np.zeros(len(unique), dtype=bool)
    rows = []
    step = [0]
    ex = ProcessPoolExecutor(workers)

    def feasible(T_r, T_s, id_array):
        pending = [int(i) for i in id_array if not already[int(i)]]
        jobs = []
        for i in pending:
            J, tau = unique[i]
            sd = int(np.random.SeedSequence([seed, n_torque, step[0], i]).generate_state(1)[0])
            jobs.append((T_r, T_s, J, tau, sd, str(specs_path)))
        got = list(ex.map(_point_oracle, jobs)) if jobs else []
        out = already.copy()
        for i, result in zip(pending, got):
            out[i] = result["passed"]
            already[i] = already[i] or result["passed"]
            J, tau = unique[i]
            rows.append({
                "n_torque_bins": n_torque, "step": step[0], "T_r_max": T_r, "T_s_max": T_s,
                "J_L": J, "tau_ext": tau, "passed": result["passed"], "objective": result["objective"],
            })
        n_pass = int(out.sum())
        print(
            f"n_torque={n_torque} step {step[0]}: T_r {T_r:.4f} T_s {T_s:.3f}  "
            f"pass {n_pass}/{len(out)}  new calls {len(jobs)}",
            flush=True,
        )
        step[0] += 1
        return out

    t0 = time.perf_counter()
    search = search_reference_excluding(
        feasible, ids, g.T_r_start, g.T_s_center, spec_cfg.settle_to_rise_ratio,
        g.step_ratio, g.extra_steps, spec_cfg.ranges.T_r_max_hi,
    )
    excluded_keys = {unique[i] for i in np.flatnonzero(search.excluded)}
    cell_jobs = []
    for c_i, cell in enumerate(cells):
        included_J, included_tau = [], []
        all_J, all_tau = [], []
        for J, tau in zip(cell["J"], cell["tau"]):
            key = (round(float(J), 12), round(float(tau), 8))
            all_J.append(float(J))
            all_tau.append(float(tau))
            if key not in excluded_keys:
                included_J.append(float(J))
                included_tau.append(float(tau))
        best_effort = len(included_J) == 0
        use_J = all_J if best_effort else included_J
        use_tau = all_tau if best_effort else included_tau
        sd = int(np.random.SeedSequence([seed, n_torque, 10_000 + c_i]).generate_state(1)[0])
        cell_jobs.append((search.T_r, search.T_s, use_J, use_tau, sd, str(specs_path), best_effort, cell))
    tuned = list(ex.map(_cell_oracle, [job[:7] for job in cell_jobs]))
    ex.shutdown()
    elapsed = time.perf_counter() - t0

    failing = []
    gains = np.zeros((n_inertia, n_torque, 3))
    for job, result in zip(cell_jobs, tuned):
        cell = job[-1]
        gains[cell["i"], cell["j"]] = [result["K_p"], result["K_i"], result["K_d"]]
        if not result["best_effort"] and not result["passed"]:
            failing.append({"inertia_bin": cell["i"], "torque_bin": cell["j"], "objective": result["objective"]})
    all_pass = len(failing) == 0
    prefix = out_dir / f"torque_bins_{n_torque}"
    prefix.mkdir(parents=True, exist_ok=True)
    if rows:
        with (prefix / "reference_search.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    excluded_rows = [
        {"J_L": J, "tau_ext": tau, "fraction": tau / rated}
        for i, (J, tau) in enumerate(unique) if search.excluded[i]
    ]
    with (prefix / "excluded_points.csv").open("w", newline="") as f:
        fields = ["J_L", "tau_ext", "fraction"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(excluded_rows)
    (prefix / "cells.yaml").write_text(yaml.safe_dump({
        "n_inertia_bins": n_inertia,
        "n_torque_bins": n_torque,
        "all_cells_pass": all_pass,
        "n_excluded_points": len(excluded_rows),
        "n_unique_points": len(unique),
        "failing_cells": failing,
        "reference_spec": {
            "T_r_max": float(search.T_r), "T_s_max": float(search.T_s),
            "OS_max": g.OS_max, "A": g.A,
        },
        "first_pass_T_r_max": None if np.isnan(search.first_pass_T_r) else float(search.first_pass_T_r),
        "margin_clipped": bool(search.margin_clipped),
        "elapsed_s": elapsed,
        "gains": gains.tolist(),
        "inertia_edges": inertia_edges.tolist(),
        "torque_edges": torque_edges.tolist(),
    }, sort_keys=False))
    print(
        f"n_torque={n_torque} done in {elapsed:.0f}s  excluded {len(excluded_rows)}/{len(unique)}  "
        f"cells pass {all_pass}  failing {len(failing)}",
        flush=True,
    )
    return {
        "all_pass": all_pass, "gains": gains, "inertia_edges": inertia_edges,
        "torque_edges": torque_edges, "failing": failing, "search": search, "elapsed": elapsed,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    os.environ["NUMBA_NUM_THREADS"] = "1"

    from gaingen.baselines.gain_table import GainSchedule, choose_torque_bin_count, load_gain_table_config
    from gaingen.config import load_config, rated_output_torque
    from gaingen.splits import load_split_config
    from gaingen.specs import load_spec_config

    cfg = load_config()
    if cfg.load_torque is None:
        raise SystemExit("2D B2 requires features.load_torque")
    spec_cfg = load_spec_config(args.specs, cfg)
    split = load_split_config()
    g = load_gain_table_config()
    rated = rated_output_torque(cfg)
    fraction_max = float(cfg.load_torque.fraction_max)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ran = {}
    chosen = None
    for n in g.n_torque_bins_candidates:
        ran[n] = _run_count(
            n, cfg, split, g, spec_cfg, args.specs.resolve(), rated, fraction_max,
            args.workers, args.seed, args.out_dir,
        )
        if ran[n]["all_pass"]:
            chosen, qualified = choose_torque_bin_count(
                {k: ran[k]["all_pass"] if k in ran else False for k in g.n_torque_bins_candidates}
            )
            break
    else:
        chosen, qualified = choose_torque_bin_count(
            {k: ran[k]["all_pass"] for k in g.n_torque_bins_candidates}
        )
    result = ran[chosen]
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT,
    ).stdout.strip()
    schedule = GainSchedule(result["inertia_edges"], result["torque_edges"], result["gains"])
    schedule.save(args.out_dir / "m3_b2_schedule.yaml", meta={
        "commit": commit, "seed": args.seed, "n_inertia_bins": g.n_bins,
        "n_torque_bins": chosen, "qualified": qualified,
        "reference_spec": {
            "T_r_max": float(result["search"].T_r), "T_s_max": float(result["search"].T_s),
            "OS_max": g.OS_max, "A": g.A,
        },
        "failing_cells": result["failing"],
    })
    print(f"chose n_torque_bins={chosen} qualified={qualified}", flush=True)


if __name__ == "__main__":
    main()
