"""M3 stability study (Dami 2026-10-26). Study only: no plant.yaml or reward defaults change.

Sensitivity: 200-case oracle + B2 rebuild at omega_eps x {0.25, 0.5, 2, 4} and c_s x {0.5, 2}.
Constrained oracle: same 200 cases, frictionless linear spectral radius must be < 1.
Motor-side feedback: PID on theta_m / N; specs still on theta_L.
Also: tanh-slope output damping, light-load creep timing per omega_eps, B2 K_i vs creep.

Uses the same 200 cases and per-case seeds as scripts/m3_gain_range_check.py (--seed 0).

    python scripts/m3_stability_study.py [--workers 8]
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
AMPLITUDES = (0.2, 0.4, 0.57, 0.8, 1.6)
UNSTABLE = 1.0 + 1e-9


def band_entry_time(t: np.ndarray, y: np.ndarray, A: float, frac: float) -> float:
    outside = np.abs(y - A) > frac * abs(A)
    if outside[-1]:
        return np.inf
    idx = np.flatnonzero(outside)
    return 0.0 if len(idx) == 0 else float(t[idx[-1] + 1])


def _cfg_for(kind: str):
    from gaingen.config import FEEDBACK_MOTOR, load_config, variant_config

    cfg = load_config()
    if kind.startswith("omega_eps_x"):
        return variant_config(cfg, omega_eps_factor=float(kind.split("x", 1)[1]))
    if kind.startswith("c_s_x"):
        return variant_config(cfg, c_s_factor=float(kind.split("x", 1)[1]))
    if kind == "motor":
        return variant_config(cfg, feedback=FEEDBACK_MOTOR)
    return cfg


def _oracle_job(payload: dict) -> dict:
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    from gaingen.baselines.oracle import load_oracle_config, tune
    from gaingen.baselines.zn import linear_zn_config, pid_closed_loop_radius
    from gaingen.rewards import load_reward_config
    from gaingen.specs import Specs, load_spec_config

    cfg = _cfg_for(payload["kind"])
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    ocfg = load_oracle_config()
    s = Specs(**{k: np.array([v]) for k, v in payload["spec"].items()})
    res = tune(s, np.array([payload["J_L"]]), cfg, spec_cfg, rcfg, ocfg.m_cap, ocfg.budget,
               np.random.default_rng(payload["seed"]))
    rad = pid_closed_loop_radius(linear_zn_config(cfg), payload["J_L"], res.gains)
    return {
        "kind": payload["kind"], "case": payload["case"], "J_L": payload["J_L"], **payload["spec"],
        "passed": res.passed, "objective": res.objective,
        "K_p": float(res.gains[0]), "K_i": float(res.gains[1]), "K_d": float(res.gains[2]),
        "radius": rad, "unstable": rad >= UNSTABLE, "n_evals": res.n_evals,
        "substeps": cfg.sim.substeps, "omega_eps": cfg.plant.omega_eps, "c_s": cfg.plant.c_s,
        "feedback": cfg.controller.feedback,
    }


def _b2_job(payload: dict) -> dict:
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    from gaingen.baselines.gain_table import build_table, load_gain_table_config
    from gaingen.baselines.oracle import load_oracle_config
    from gaingen.baselines.zn import linear_zn_config, pid_closed_loop_radius
    from gaingen.metrics import metrics_from_response
    from gaingen.rewards import load_reward_config, passes
    from gaingen.sim import simulate_step
    from gaingen.specs import Specs, load_spec_config
    from gaingen.stability import closed_loop_radii, is_stable

    cfg = _cfg_for(payload["kind"])
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    ocfg = load_oracle_config()
    g = load_gain_table_config()
    ref = payload["ref"]
    reference = Specs(T_r_max=np.array([ref["T_r_max"]]), T_s_max=np.array([ref["T_s_max"]]),
                      OS_max=np.array([ref["OS_max"]]), A=np.array([ref["A"]]),
                      e_ss_max=np.array([spec_cfg.e_ss_fraction * ref["A"]]))
    table, results = build_table(cfg, spec_cfg, rcfg, ocfg.m_cap, ocfg.budget, reference, g.n_bins,
                                 np.random.default_rng(payload["seed"]))
    grid = np.geomspace(cfg.load.J_L_train_min, cfg.load.J_L_train_max, g.check_reference_loads)
    specs = Specs(**{k: np.repeat(v, len(grid)) for k, v in vars(reference).items()})
    g_grid = table.lookup(grid)
    ok = passes(metrics_from_response(simulate_step(g_grid, grid, specs.A, cfg), specs.A, cfg), specs, rcfg,
                stable=is_stable(closed_loop_radii(cfg, grid, g_grid), cfg))
    lin = linear_zn_config(cfg)
    radii = []
    for b, r in enumerate(results):
        for J in (table.edges[b], np.sqrt(table.edges[b] * table.edges[b + 1]), table.edges[b + 1]):
            radii.append(pid_closed_loop_radius(lin, float(J), r.gains))
    return {
        "kind": payload["kind"],
        "bins_passed": all(r.passed for r in results),
        "b2_ref_pass": int(ok.sum()),
        "b2_ref_n": int(len(grid)),
        "b2_unstable_frac": float(np.mean(np.array(radii) >= UNSTABLE)),
        "gains": [r.gains.tolist() for r in results],
        "K_i": [float(r.gains[1]) for r in results],
        "edges": table.edges.tolist(),
        "substeps": cfg.sim.substeps,
    }


def _read_csv(name: str) -> list[dict]:
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def _default_row() -> dict:
    from gaingen.baselines.zn import linear_zn_config, pid_closed_loop_radius
    from gaingen.config import load_config

    cfg = load_config()
    lin = linear_zn_config(cfg)
    cases = _read_csv("m3_gain_range_check.csv")
    passed = np.array([r["passed"] == "True" for r in cases])
    rad = np.array([
        pid_closed_loop_radius(lin, float(r["J_L"]), np.array([float(r["K_p"]), float(r["K_i"]), float(r["K_d"])]))
        for r in cases
    ])
    table = yaml.safe_load((RESULTS / "m3_b2_table.yaml").read_text())
    b2_u = []
    for b in table["bins"]:
        lo, hi = b["J_L_lo"], b["J_L_hi"]
        for J in (lo, np.sqrt(lo * hi), hi):
            b2_u.append(pid_closed_loop_radius(lin, float(J), np.array(b["gains"])) >= UNSTABLE)
    return {
        "kind": "default", "n": len(cases), "feasible": float(passed.mean()),
        "flips": 0, "flips_gain": 0, "flips_loss": 0,
        "oracle_unstable_frac": float((rad >= UNSTABLE).mean()),
        "oracle_unstable_among_pass": float((rad[passed] >= UNSTABLE).mean()) if passed.any() else float("nan"),
        "b2_ref_pass": 48, "b2_ref_n": 50, "b2_unstable_frac": float(np.mean(b2_u)),
        "bins_passed": True, "median_Kp": float(np.median([float(r["K_p"]) for r in cases if r["passed"] == "True"])),
        "median_Ki": float(np.median([float(r["K_i"]) for r in cases if r["passed"] == "True"])),
        "median_Kd": float(np.median([float(r["K_d"]) for r in cases if r["passed"] == "True"])),
        "substeps": cfg.sim.substeps,
    }


def _summarize(kind: str, rows: list[dict], default_pass: np.ndarray, b2: dict | None) -> dict:
    passed = np.array([r["passed"] for r in rows])
    rad = np.array([r["radius"] for r in rows])
    flips = passed != default_pass
    out = {
        "kind": kind, "n": len(rows), "feasible": float(passed.mean()),
        "flips": int(flips.sum()), "flips_gain": int(np.sum(passed & ~default_pass)),
        "flips_loss": int(np.sum(~passed & default_pass)),
        "oracle_unstable_frac": float((rad >= UNSTABLE).mean()),
        "oracle_unstable_among_pass": float((rad[passed] >= UNSTABLE).mean()) if passed.any() else float("nan"),
        "median_Kp": float(np.median([r["K_p"] for r, p in zip(rows, passed) if p])) if passed.any() else float("nan"),
        "median_Ki": float(np.median([r["K_i"] for r, p in zip(rows, passed) if p])) if passed.any() else float("nan"),
        "median_Kd": float(np.median([r["K_d"] for r, p in zip(rows, passed) if p])) if passed.any() else float("nan"),
        "substeps": rows[0]["substeps"] if rows else None,
        "b2_ref_pass": None, "b2_ref_n": None, "b2_unstable_frac": None, "bins_passed": None,
    }
    if b2:
        out.update({k: b2[k] for k in ("b2_ref_pass", "b2_ref_n", "b2_unstable_frac", "bins_passed")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.environ["NUMBA_NUM_THREADS"] = "1"

    from gaingen.config import friction_slope_output, load_config, variant_config
    from gaingen.metrics import metrics_from_response
    from gaingen.rewards import load_reward_config, passes
    from gaingen.sim import simulate_step
    from gaingen.specs import Specs, load_spec_config

    raw = yaml.safe_load((ROOT / "configs" / "baselines.yaml").read_text())["stability_study"]
    cases = _read_csv("m3_gain_range_check.csv")
    n = int(raw["n_cases"])
    if len(cases) != n:
        raise RuntimeError(f"expected {n} cases in m3_gain_range_check.csv, got {len(cases)}")
    default_pass = np.array([r["passed"] == "True" for r in cases])
    rng = np.random.default_rng(int(raw["seed"]))
    # Recreate the per-case CMA seeds the same way as m3_gain_range_check.py
    from gaingen.env import log_uniform_loads
    from gaingen.specs import sample_specs

    cfg0 = load_config()
    spec_cfg0 = load_spec_config(ROOT / "configs" / "specs.yaml", cfg0)
    sample_specs(n, spec_cfg0, rng)
    log_uniform_loads(cfg0)(rng, n)
    seeds = rng.integers(0, 2**31 - 1, n)
    spec_keys = ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")
    jobs_meta = [
        {"case": int(r["case"]), "J_L": float(r["J_L"]), "seed": int(seeds[int(r["case"])]),
         "spec": {k: float(r[k]) for k in spec_keys}}
        for r in cases
    ]
    plant_kinds = [f"omega_eps_x{f:g}" for f in raw["omega_eps_factors"]] + [f"c_s_x{f:g}" for f in raw["c_s_factors"]]
    extra_kinds = ["constrained", "motor"]
    ref = yaml.safe_load((RESULTS / "m3_b2_reference_spec.yaml").read_text())["reference_spec"]

    oracle_jobs = [{**m, "kind": kind} for kind in plant_kinds + extra_kinds for m in jobs_meta]
    t0 = time.perf_counter()
    oracle_rows: list[dict] = []
    print(f"{len(oracle_jobs)} oracle jobs on {args.workers} workers", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(_oracle_job, j) for j in oracle_jobs]
        done = 0
        for fut in as_completed(futs):
            oracle_rows.append(fut.result())
            done += 1
            if done % 50 == 0 or done == len(oracle_jobs):
                print(f"  oracle {done}/{len(oracle_jobs)}", flush=True)
    print(f"oracle wall {time.perf_counter() - t0:.0f} s", flush=True)

    b2_rows = {}
    print(f"B2 rebuilds: {plant_kinds}", flush=True)
    t1 = time.perf_counter()
    with ProcessPoolExecutor(min(args.workers, len(plant_kinds))) as ex:
        futs = {ex.submit(_b2_job, {"kind": kind, "seed": int(raw["seed"]), "ref": ref}): kind for kind in plant_kinds}
        for fut in as_completed(futs):
            b2_rows[futs[fut]] = fut.result()
            print(f"  B2 {futs[fut]} done", flush=True)
    print(f"B2 wall {time.perf_counter() - t1:.0f} s", flush=True)

    default = _default_row()
    summaries = [default]
    by_kind = {}
    for r in oracle_rows:
        by_kind.setdefault(r["kind"], []).append(r)
    for kind in plant_kinds + extra_kinds:
        rows = sorted(by_kind[kind], key=lambda r: r["case"])
        summaries.append(_summarize(kind, rows, default_pass, b2_rows.get(kind)))

    # Light-load creep for each omega_eps: retune loose spec, then t_in_band and Ki=0.
    loads = {"min": cfg0.load.J_L_train_min, "nominal": cfg0.load.J_L_nominal, "max": cfg0.load.J_L_train_max}
    R = spec_cfg0.ranges
    loose = {"T_r_max": R.T_r_max_hi, "T_s_max": R.T_s_max_hi, "OS_max": R.OS_max_hi}
    creep_jobs = []
    k = 0
    for kind in ["default"] + [f"omega_eps_x{f:g}" for f in raw["omega_eps_factors"]]:
        for load_name, J_L in loads.items():
            for A in AMPLITUDES:
                spec = {**loose, "A": A, "e_ss_max": spec_cfg0.e_ss_fraction * A}
                creep_jobs.append({"kind": kind, "case": k, "J_L": J_L, "seed": int(raw["seed"]) + k, "spec": spec,
                                   "load_name": load_name, "A": A})
                k += 1
    print(f"{len(creep_jobs)} light-load creep jobs", flush=True)
    creep_oracle = []
    with ProcessPoolExecutor(args.workers) as ex:
        creep_oracle = list(ex.map(_oracle_job, creep_jobs))
    creep_rows = []
    rcfg0 = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg0)
    for job, res in zip(creep_jobs, creep_oracle):
        cfg = cfg0 if job["kind"] == "default" else _cfg_for(job["kind"])
        A = job["A"]
        g = np.array([[res["K_p"], res["K_i"], res["K_d"]]])
        g0 = np.array([[res["K_p"], 0.0, res["K_d"]]])
        resp = simulate_step(np.vstack([g, g0]), np.array([job["J_L"], job["J_L"]]), A, cfg)
        t_in = band_entry_time(resp.t, resp.y[0], A, spec_cfg0.e_ss_fraction)
        t_in0 = band_entry_time(resp.t, resp.y[1], A, spec_cfg0.e_ss_fraction)
        creep_rows.append({
            "kind": job["kind"], "load": job["load_name"], "A": A, "passed": res["passed"],
            "K_i": res["K_i"], "t_in_band": t_in, "t_in_band_Ki0": t_in0,
            "e_ss_over_A": float(metrics_from_response(type(resp)(
                t=resp.t, y=resp.y[:1], y_meas=resp.y_meas[:1], i_cmd=resp.i_cmd[:1],
                i_applied=resp.i_applied[:1], x_final=resp.x_final[:1],
            ), A, cfg).e_ss[0] / A),
        })

    # Default B2: is e_ss met with K_i = 0?
    from gaingen.baselines.gain_table import GainTable, load_gain_table_config
    gcfg = load_gain_table_config()
    table = GainTable.load(RESULTS / "m3_b2_table.yaml")
    ref_s = Specs(T_r_max=np.array([ref["T_r_max"]]), T_s_max=np.array([ref["T_s_max"]]),
                  OS_max=np.array([ref["OS_max"]]), A=np.array([ref["A"]]),
                  e_ss_max=np.array([spec_cfg0.e_ss_fraction * ref["A"]]))
    grid = np.geomspace(cfg0.load.J_L_train_min, cfg0.load.J_L_train_max, gcfg.check_reference_loads)
    specs = Specs(**{k: np.repeat(v, len(grid)) for k, v in vars(ref_s).items()})
    g_b2 = table.lookup(grid)
    g_b2_0 = g_b2.copy()
    g_b2_0[:, 1] = 0.0
    m_full = metrics_from_response(simulate_step(g_b2, grid, specs.A, cfg0), specs.A, cfg0)
    m_ki0 = metrics_from_response(simulate_step(g_b2_0, grid, specs.A, cfg0), specs.A, cfg0)
    ok_full = passes(m_full, specs, rcfg0)
    ok_ki0 = passes(m_ki0, specs, rcfg0)
    ess_ok_full = m_full.e_ss <= specs.e_ss_max
    ess_ok_ki0 = m_ki0.e_ss <= specs.e_ss_max

    p = cfg0.plant
    slope = friction_slope_output(p)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()

    cases_path = RESULTS / "m3_stability_study_cases.csv"
    with cases_path.open("w", newline="") as f:
        f.write(f"# commit {commit}, study only\n")
        w = csv.DictWriter(f, fieldnames=list(oracle_rows[0]))
        w.writeheader()
        w.writerows(sorted(oracle_rows, key=lambda r: (r["kind"], r["case"])))

    creep_path = RESULTS / "m3_stability_study_creep.csv"
    with creep_path.open("w", newline="") as f:
        f.write(f"# commit {commit}\n")
        w = csv.DictWriter(f, fieldnames=list(creep_rows[0]))
        w.writeheader()
        w.writerows(creep_rows)

    summary_path = RESULTS / "m3_stability_study_summary.csv"
    fields = ["kind", "n", "feasible", "flips", "flips_gain", "flips_loss",
              "oracle_unstable_frac", "oracle_unstable_among_pass",
              "b2_ref_pass", "b2_ref_n", "b2_unstable_frac", "bins_passed",
              "median_Kp", "median_Ki", "median_Kd", "substeps"]
    with summary_path.open("w", newline="") as f:
        f.write(f"# commit {commit}, tanh slope at output {slope:.4g} N·m·s/rad\n")
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summaries)

    print("\nTanh friction slope at rest, output side:")
    print(f"  N^2 * tau_c / omega_eps = {p.N:.0f}^2 * {p.tau_c} / {p.omega_eps} = {slope:.4g} N·m·s/rad")
    print(f"  (plus N^2 b_m = {p.N**2 * p.b_m:.4g} and b_L = {p.b_L:.4g})")

    print("\nAdvisor summary (study only; defaults unchanged)")
    print(f"{'variant':<16} {'feas%':>6} {'flips':>6} {'B2 ref':>8} {'orb R>=1':>9} {'B2 R>=1':>8} "
          f"{'med Kp':>8} {'med Ki':>8} {'med Kd':>7} {'sub':>4}")
    for s in summaries:
        b2 = f"{s['b2_ref_pass']}/{s['b2_ref_n']}" if s["b2_ref_pass"] is not None else "—"
        b2u = f"{100 * s['b2_unstable_frac']:.0f}%" if s["b2_unstable_frac"] is not None else "—"
        print(f"{s['kind']:<16} {100 * s['feasible']:5.1f}% {s['flips']:6d} {b2:>8} "
              f"{100 * s['oracle_unstable_frac']:8.1f}% {b2u:>8} {s['median_Kp']:8.1f} "
              f"{s['median_Ki']:8.3g} {s['median_Kd']:7.2f} {str(s['substeps']):>4}")

    print("\nLight-load creep (loose spec, retuned per omega_eps). t_1% = time error stays in 1% of A.")
    print(f"{'variant':<16} {'pass':>5} {'med t_1%':>9} {'max t_1%':>9} {'med t_1% Ki=0':>14} {'late>1.7s':>9}")
    for kind in ["default"] + [f"omega_eps_x{f:g}" for f in raw["omega_eps_factors"]]:
        rs = [r for r in creep_rows if r["kind"] == kind]
        t = np.array([r["t_in_band"] for r in rs])
        t0 = np.array([r["t_in_band_Ki0"] for r in rs])
        print(f"{kind:<16} {sum(r['passed'] for r in rs):2d}/{len(rs)} {np.median(t):9.3f} {np.nanmax(t):9.3f} "
              f"{np.median(t0):14.3f} {int(np.sum(t > 1.7)):9d}")

    print("\nDefault B2 on the 50-load reference grid:")
    print(f"  full gains pass {ok_full.sum()}/{len(grid)}; e_ss<=1% {ess_ok_full.sum()}/{len(grid)}")
    print(f"  K_i=0 pass {ok_ki0.sum()}/{len(grid)}; e_ss<=1% {ess_ok_ki0.sum()}/{len(grid)}")
    print(f"  B2 K_i by bin: {np.round(table.gains[:, 1], 4).tolist()}")
    print(f"\n-> {summary_path.relative_to(ROOT)}, {cases_path.relative_to(ROOT)}, {creep_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
