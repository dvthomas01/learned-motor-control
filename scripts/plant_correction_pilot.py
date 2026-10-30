"""Oracle-only pilot for the plant correction. No training and no splits.

Five Sumitomo variants, 200 cases, seed 0, the same draw order as
scripts/run_sumitomo_study.py. Each variant regenerates specs from its own
ranges. Load torque, when on, is a separate stream (seed 10001) so it does
not move the spec or load draws. Default oracle budget. Does not edit
plant.yaml, plant_sumitomo_ecy.yaml, or specs.yaml.

    python scripts/plant_correction_pilot.py [--workers N] [--n 200]
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PLANT = ROOT / "configs" / "plant_sumitomo_ecy.yaml"
SPECS = ROOT / "configs" / "specs.yaml"
OUT = ROOT / "experiments" / "results" / "plant_correction_pilot"
TORQUE_SEED = 10001
CASE_SEED = 0

# (name, step cap, zeta_s, load torque). Cap is pi rad when on.
VARIANTS = (
    ("a_as_is", False, None, False),
    ("b_step_cap", True, None, False),
    ("c_zeta", False, 0.03, False),
    ("d_load_torque", False, None, True),
    ("e_all", True, 0.03, True),
)


def _commit() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT, check=True,
    )
    return proc.stdout.strip()


def _write_variant_files(name: str, cap: bool, zeta_s: float | None, load_torque: bool) -> tuple[Path, Path]:
    """Copy the Sumitomo plant and the specs into the pilot directory with this variant's keys."""
    plant = yaml.safe_load(PLANT.read_text())
    if zeta_s is not None:
        plant["compliance"]["zeta_s"] = float(zeta_s)
    plant["features"]["load_torque"] = bool(load_torque)
    specs = yaml.safe_load(SPECS.read_text())
    specs.setdefault("amplitude", {})
    specs["amplitude"]["task_cap"] = float(math.pi) if cap else None
    dest = OUT / "variants" / name
    dest.mkdir(parents=True, exist_ok=True)
    plant_path = dest / "plant.yaml"
    specs_path = dest / "specs.yaml"
    plant_path.write_text(yaml.safe_dump(plant, sort_keys=False))
    specs_path.write_text(yaml.safe_dump(specs, sort_keys=False))
    return plant_path, specs_path


def _cases(plant_path: Path, specs_path: Path, n: int, load_torque: bool):
    from gaingen.cases import random_cases
    from gaingen.config import load_config
    from gaingen.env import sample_tau_ext
    from gaingen.specs import load_spec_config

    cfg = load_config(plant_path)
    spec_cfg = load_spec_config(specs_path, cfg)
    specs, loads, seeds = random_cases(cfg, spec_cfg, n, CASE_SEED)
    if load_torque:
        tau = sample_tau_ext(n, cfg, np.random.default_rng(TORQUE_SEED))
    else:
        tau = None
    return cfg, spec_cfg, specs, loads, seeds, tau


def _oracle_job(payload: dict) -> dict:
    os.environ["NUMBA_NUM_THREADS"] = "1"
    from gaingen.baselines.oracle import load_oracle_config, tune
    from gaingen.config import load_config
    from gaingen.rewards import load_reward_config
    from gaingen.specs import Specs, load_spec_config

    cfg = load_config(payload["plant"])
    spec_cfg = load_spec_config(payload["specs"], cfg)
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    ocfg = load_oracle_config()
    s = Specs(**{k: np.array([v]) for k, v in payload["spec"].items()})
    tau = payload["tau_ext"]
    tau_ext = None if tau is None else np.array([float(tau)])
    res = tune(
        s, np.array([payload["J_L"]]), cfg, spec_cfg, rcfg, ocfg.m_cap, ocfg.budget,
        np.random.default_rng(payload["seed"]), require_stability=payload["require_stability"],
        tau_ext=tau_ext,
    )
    return {
        "case": payload["case"],
        "J_L": payload["J_L"],
        "tau_ext": 0.0 if tau is None else float(tau),
        "require_stability": payload["require_stability"],
        **payload["spec"],
        "passed": bool(res.passed),
        "objective": float(res.objective),
        "K_p": float(res.gains[0]),
        "K_i": float(res.gains[1]),
        "K_d": float(res.gains[2]),
        "n_evals": int(res.n_evals),
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _ki_stats(rows: list[dict], cfg, spec_cfg, specs, loads, tau) -> dict:
    """Ki of stability-required passes, and the share of those passes lost at the Ki floor."""
    from gaingen.env import score_gains
    from gaingen.rewards import load_reward_config

    passed = np.array([r["passed"] for r in rows])
    ki = np.array([r["K_i"] for r in rows])
    floor = float(cfg.gain_ranges.low[1])
    out = {
        "n_pass": int(passed.sum()),
        "ki_floor": floor,
        "ki_unit": "A/(rad·s)",
        "p10": None,
        "p50": None,
        "p90": None,
        "fraction_lost_at_floor": None,
    }
    if not passed.any():
        return out
    qs = np.percentile(ki[passed], [10, 50, 90])
    out["p10"], out["p50"], out["p90"] = (float(q) for q in qs)
    gains = np.array([[r["K_p"], r["K_i"], r["K_d"]] for r in rows])
    gains[passed, 1] = floor
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    tau_ext = None if tau is None else np.asarray(tau, dtype=float)
    still = score_gains(cfg, rcfg, specs, loads, gains, tau_ext=tau_ext)[5]
    kept = int(np.asarray(still)[passed].sum())
    out["still_pass_at_floor"] = kept
    out["fraction_lost_at_floor"] = float(1.0 - kept / int(passed.sum()))
    return out


def _reasons(rows: list[dict], cfg, spec_cfg, specs, loads, tau) -> dict:
    """Primary infeasibility reason for stability-required misses. Same labels as the audit."""
    from dataclasses import replace

    from gaingen.env import score_gains
    from gaingen.rewards import load_reward_config, violations
    from feasibility_breakdown import REASONS, _primary

    passed = np.array([r["passed"] for r in rows])
    counts = {k: 0 for k in (*REASONS, "unclassified")}
    inf = np.flatnonzero(~passed)
    counts["n_infeasible"] = int(len(inf))
    if len(inf) == 0:
        return counts
    gains = np.array([[r["K_p"], r["K_i"], r["K_d"]] for r in rows])[inf]
    s = type(specs)(**{k: getattr(specs, k)[inf] for k in vars(specs)})
    J = loads[inf]
    tau_ext = None if tau is None else np.asarray(tau, dtype=float)[inf]
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    m, _, stable, _, _, passed_now, _ = score_gains(cfg, rcfg, s, J, gains, tau_ext=tau_ext)
    stable = np.asarray(stable, dtype=bool)
    passed_now = np.asarray(passed_now, dtype=bool)

    def _flip(plant):
        return np.asarray(
            score_gains(replace(cfg, plant=plant), rcfg, s, J, gains, tau_ext=tau_ext)[5], dtype=bool,
        )

    pass_sat = _flip(replace(cfg.plant, saturation=False))
    pass_v = _flip(replace(cfg.plant, voltage_limit=False))
    pass_b = _flip(replace(cfg.plant, backlash=False))
    v = np.full((len(inf), 4), np.nan)
    ok = ~(np.asarray(m.diverged) | np.asarray(m.unsettled))
    if np.any(ok):
        v[ok] = violations(
            type(m)(**{k: np.asarray(getattr(m, k))[ok] for k in vars(m)}),
            type(s)(**{k: getattr(s, k)[ok] for k in vars(s)}),
            rcfg,
        )
    fail_ess = ok & np.isfinite(v[:, 3]) & (v[:, 3] > 0)
    fail_rso = ok & np.isfinite(v[:, :3]).all(axis=1) & (v[:, :3] > 0).any(axis=1)
    for i in range(len(inf)):
        flags = {
            "current_saturation": (not passed_now[i]) and bool(pass_sat[i]),
            "voltage_limit": bool(cfg.plant.voltage_limit) and (not passed_now[i]) and bool(pass_v[i]) and not bool(pass_sat[i]),
            "backlash_or_ess": (
                (bool(cfg.plant.backlash) and (not passed_now[i]) and bool(pass_b[i]) and not bool(pass_sat[i]) and not bool(pass_v[i]))
                or bool(fail_ess[i])
            ),
            "linear_instability": not bool(stable[i]),
            "rise_settle_overshoot_unreachable": bool(fail_rso[i]) or bool(m.unsettled[i]) or bool(m.never_rose[i]),
        }
        counts[_primary(flags)] += 1
    return counts


def _describe(cfg, spec_cfg) -> dict:
    from gaingen.config import damping_report

    r = spec_cfg.ranges
    report = damping_report(cfg)
    return {
        "spec_ranges": {
            "T_r_max": [r.T_r_max_lo, r.T_r_max_hi],
            "T_s_max": [r.T_s_max_lo, r.T_s_max_hi],
            "OS_max": [r.OS_max_lo, r.OS_max_hi],
            "A": [r.A_lo, r.A_hi],
            "A_task_cap": spec_cfg.A_task_cap,
        },
        "c_s": report["c_s"],
        "zeta": {k: report[k]["zeta"] for k in ("min", "nominal", "max")},
        "load_torque": cfg.load_torque is not None,
        "zeta_s": cfg.zeta_s,
    }


def _run_variant(name, cap, zeta_s, load_torque, n, workers) -> dict:
    plant_path, specs_path = _write_variant_files(name, cap, zeta_s, load_torque)
    cfg, spec_cfg, specs, loads, seeds, tau = _cases(plant_path, specs_path, n, load_torque)
    base = []
    for i in range(n):
        base.append({
            "case": i,
            "plant": str(plant_path),
            "specs": str(specs_path),
            "J_L": float(loads[i]),
            "seed": int(seeds[i]),
            "tau_ext": None if tau is None else float(tau[i]),
            "spec": {k: float(getattr(specs, k)[i]) for k in vars(specs)},
        })
    block = {"variant": name, "description": _describe(cfg, spec_cfg)}
    t0 = time.perf_counter()
    for require, label in ((True, "constrained"), (False, "unconstrained")):
        jobs = [{**row, "require_stability": require} for row in base]
        with ProcessPoolExecutor(workers) as ex:
            rows = list(ex.map(_oracle_job, jobs))
        rows.sort(key=lambda r: r["case"])
        _write_csv(OUT / f"{name}_{label}.csv", rows)
        passed = np.array([r["passed"] for r in rows])
        block[label] = {"n": n, "feasible": int(passed.sum()), "feasible_rate": float(passed.mean())}
        if require:
            block["ki"] = _ki_stats(rows, cfg, spec_cfg, specs, loads, tau)
            block["infeasible_reasons"] = _reasons(rows, cfg, spec_cfg, specs, loads, tau)
        print(
            f"{name} {label}: {block[label]['feasible']}/{n} ({block[label]['feasible_rate']:.1%})",
            flush=True,
        )
    block["stability_cost"] = block["unconstrained"]["feasible_rate"] - block["constrained"]["feasible_rate"]
    block["elapsed_s"] = time.perf_counter() - t0
    print(f"{name} stability cost {block['stability_cost']:.1%} in {block['elapsed_s']:.0f} s", flush=True)
    return block


def main() -> None:
    os.environ["NUMBA_NUM_THREADS"] = "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--ranges-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    commit = _commit()
    print(f"commit {commit} workers {args.workers} n {args.n}", flush=True)
    summary = {"commit": commit, "n": args.n, "case_seed": CASE_SEED, "torque_seed": TORQUE_SEED, "variants": {}}
    t0 = time.perf_counter()
    for name, cap, zeta_s, load_torque in VARIANTS:
        if args.ranges_only:
            plant_path, specs_path = _write_variant_files(name, cap, zeta_s, load_torque)
            from gaingen.config import load_config
            from gaingen.specs import load_spec_config
            cfg = load_config(plant_path)
            spec_cfg = load_spec_config(specs_path, cfg)
            summary["variants"][name] = _describe(cfg, spec_cfg)
            print(name, summary["variants"][name]["spec_ranges"]["A"], "zeta", summary["variants"][name]["zeta"], flush=True)
            continue
        summary["variants"][name] = _run_variant(name, cap, zeta_s, load_torque, args.n, args.workers)
    summary["elapsed_s"] = time.perf_counter() - t0
    dest = OUT / "summary.yaml"
    dest.write_text(yaml.safe_dump(summary, sort_keys=False))
    print(f"-> {dest.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
