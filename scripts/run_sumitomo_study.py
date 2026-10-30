"""M3/M4 study on configs/plant_sumitomo_ecy.yaml. Does not touch plant.yaml results or splits.

    python scripts/run_sumitomo_study.py [--phase all] [--workers 8] [--allow-dirty]
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PLANT = ROOT / "configs" / "plant_sumitomo_ecy.yaml"
SPLITS = ROOT / "experiments" / "splits" / "sumitomo"
RESULTS = ROOT / "experiments" / "results" / "sumitomo"
TAGS = RESULTS / "oracle_tags"
TRAIN_CFG = ROOT / "configs" / "train_m4_sumitomo.yaml"
PHASES = ("ranges", "splits", "oracle", "zn", "b2", "tag", "val_baselines", "m4", "table")


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["GAINGEN_PLANT_CONFIG"] = str(PLANT)
    env["GAINGEN_SPLITS_DIR"] = str(SPLITS)
    env["GAINGEN_ORACLE_TAGS_DIR"] = str(TAGS)
    env["NUMBA_NUM_THREADS"] = "1"
    return env


def _apply_env() -> None:
    os.environ.update({k: v for k, v in _env().items() if k.startswith("GAINGEN_") or k == "NUMBA_NUM_THREADS"})


def _oracle_job(payload: dict) -> dict:
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    os.environ["GAINGEN_PLANT_CONFIG"] = payload["plant"]
    from gaingen.baselines.oracle import load_oracle_config, tune
    from gaingen.config import load_config
    from gaingen.rewards import load_reward_config
    from gaingen.specs import Specs, load_spec_config
    from gaingen.stability import closed_loop_radii, is_stable

    cfg = load_config()
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    ocfg = load_oracle_config()
    s = Specs(**{k: np.array([v]) for k, v in payload["spec"].items()})
    res = tune(
        s, np.array([payload["J_L"]]), cfg, spec_cfg, rcfg, ocfg.m_cap, ocfg.budget,
        np.random.default_rng(payload["seed"]), require_stability=payload["require_stability"],
    )
    rad = closed_loop_radii(cfg, np.array([payload["J_L"]]), res.gains[None])
    return {
        "case": payload["case"], "J_L": payload["J_L"], **payload["spec"],
        "passed": res.passed, "objective": res.objective,
        "radius": float(rad.full[0]), "stable": bool(is_stable(rad, cfg)[0]),
        "a_K_p": float(res.action[0]), "K_p": float(res.gains[0]),
        "a_K_i": float(res.action[1]), "K_i": float(res.gains[1]),
        "a_K_d": float(res.action[2]), "K_d": float(res.gains[2]),
        "n_evals": res.n_evals,
    }


def _write_csv(path: Path, commit: str, header_note: str, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        fh.write(f"# commit {commit}, {header_note}\n")
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _summarize_oracle(rows: list[dict]) -> dict:
    passed = np.array([r["passed"] is True or r["passed"] == "True" for r in rows])
    gains = np.array([[float(r["K_p"]), float(r["K_i"]), float(r["K_d"])] for r in rows])
    med = np.median(gains[passed], axis=0) if passed.any() else np.full(3, float("nan"))
    return {
        "n": len(rows),
        "feasible": int(passed.sum()),
        "feasible_rate": float(passed.mean()),
        "median_gains": {"K_p": float(med[0]), "K_i": float(med[1]), "K_d": float(med[2])},
    }


def phase_ranges(commit: str) -> Path:
    from gaingen.config import compliance_mode, load_config, summarize
    from gaingen.specs import load_spec_config, summarize as spec_sum

    out = {}
    for name, path in (("current", ROOT / "configs" / "plant.yaml"), ("sumitomo", PLANT)):
        cfg = load_config(path)
        spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
        modes = {}
        for label, J_L in (
            ("min", cfg.load.J_L_train_min),
            ("nominal", cfg.load.J_L_nominal),
            ("max", cfg.load.J_L_train_max),
        ):
            w, z = compliance_mode(cfg.plant, J_L)
            modes[label] = {"J_L": J_L, "omega_n": w, "zeta": z}
        r = spec_cfg.ranges
        out[name] = {
            "compliance": modes,
            "bandwidth_max": cfg.gain_rule.bandwidth_max,
            "lowest_resonance": modes["max"]["omega_n"],
            "gain_ranges": {
                "K_p": [float(cfg.gain_ranges.low[0]), float(cfg.gain_ranges.high[0])],
                "K_i": [float(cfg.gain_ranges.low[1]), float(cfg.gain_ranges.high[1])],
                "K_d": [float(cfg.gain_ranges.low[2]), float(cfg.gain_ranges.high[2])],
            },
            "spec_ranges": {
                "T_r_max": [r.T_r_max_lo, r.T_r_max_hi],
                "T_s_max": [r.T_s_max_lo, r.T_s_max_hi],
                "OS_max": [r.OS_max_lo, r.OS_max_hi],
                "A": [r.A_lo, r.A_hi],
            },
            "printout": summarize(cfg) + "\n" + spec_sum(spec_cfg, cfg),
        }
    dest = RESULTS / "derived_ranges.yaml"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump({"commit": commit, **out}, sort_keys=False))
    print(out["current"]["printout"])
    print("\n--- sumitomo ---\n")
    print(out["sumitomo"]["printout"])
    print(f"-> {dest.relative_to(ROOT)}")
    return dest


def phase_splits(commit: str) -> None:
    from gaingen.config import load_config
    from gaingen.splits import load_split_config, write_splits
    from gaingen.specs import load_spec_config

    existing = ROOT / "experiments" / "splits" / "validation.npz"
    mtime = existing.stat().st_mtime
    cfg = load_config(PLANT)
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    data = write_splits(SPLITS, cfg, spec_cfg, load_split_config())
    if existing.stat().st_mtime != mtime:
        raise RuntimeError("generate_splits wrote through to experiments/splits/")
    print(f"commit {commit} -> {SPLITS.relative_to(ROOT)}")
    for name, arr in data.items():
        print(f"  {name:22s} n={len(arr['J_L'])}  J_L [{arr['J_L'].min():.4g}, {arr['J_L'].max():.4g}]")


def phase_oracle(commit: str, workers: int) -> None:
    from gaingen.config import load_config
    from gaingen.env import log_uniform_loads
    from gaingen.specs import load_spec_config, sample_specs

    cfg = load_config(PLANT)
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rng = np.random.default_rng(0)
    specs = sample_specs(200, spec_cfg, rng)
    loads = log_uniform_loads(cfg)(rng, 200)
    seeds = rng.integers(0, 2**31 - 1, 200)
    base = [
        {
            "case": i,
            "spec": {k: float(v[i]) for k, v in vars(specs).items()},
            "J_L": float(loads[i]),
            "seed": int(seeds[i]),
            "plant": str(PLANT),
        }
        for i in range(200)
    ]
    summary = {"commit": commit}
    t0 = time.perf_counter()
    for name, require in (("constrained", True), ("unconstrained", False)):
        jobs = [{**j, "require_stability": require} for j in base]
        with ProcessPoolExecutor(workers) as ex:
            rows = list(ex.map(_oracle_job, jobs))
        _write_csv(RESULTS / f"oracle_200_{name}.csv", commit, f"n 200 seed 0 {name}", rows)
        summary[name] = _summarize_oracle(rows)
        print(f"{name}: feasible {summary[name]['feasible']}/200 ({summary[name]['feasible_rate']:.1%})")
        print(f"  median Kp/Ki/Kd {summary[name]['median_gains']}")
    summary["elapsed_s"] = time.perf_counter() - t0
    summary["stability_cost"] = summary["unconstrained"]["feasible_rate"] - summary["constrained"]["feasible_rate"]
    print(f"stability cost {summary['stability_cost']:.1%}")
    (RESULTS / "oracle_200_summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))


def phase_zn(commit: str) -> None:
    from gaingen.baselines.zn import linear_zn_config, load_zn_config, sweep_ultimate, ultimate_from_frequency, zn_gains
    from gaingen.config import load_config
    from gaingen.stability import closed_loop_radii, is_stable

    cfg = load_config(PLANT)
    zcfg = load_zn_config()
    lin = linear_zn_config(cfg)
    J = cfg.load.J_L_nominal
    K_f, T_f, crossings = ultimate_from_frequency(lin, J, zcfg.frequency_points)
    K_s, T_s = sweep_ultimate(lin, J, K_f, zcfg)
    gains = zn_gains(K_f, T_f, zcfg)
    loads = np.array([cfg.load.J_L_train_min, J, cfg.load.J_L_train_max])
    R = closed_loop_radii(cfg, loads, np.tile(gains, (3, 1)))
    out = {
        "commit": commit,
        "J_L_nominal": float(J),
        "frequency_response": {"K_u": float(K_f), "T_u": float(T_f), "crossings": [list(c) for c in crossings]},
        "sweep": {"K_u": float(K_s), "T_u": float(T_s)},
        "gains": {"K_p": float(gains[0]), "K_i": float(gains[1]), "K_d": float(gains[2])},
        "R": {
            name: {"J_L": float(j), "radius": float(r), "stable": bool(ok)}
            for name, j, r, ok in zip(("min", "nominal", "max"), loads, R.full, is_stable(R, cfg))
        },
    }
    dest = RESULTS / "m3_zn.yaml"
    dest.write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"ZN Kp/Ki/Kd {gains}; R min/nom/max {[out['R'][k]['radius'] for k in ('min','nominal','max')]}")
    print(f"-> {dest.relative_to(ROOT)}")


def _b2_oracle(args):
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    os.environ["GAINGEN_PLANT_CONFIG"] = args[-1]
    T_r, T_s, J_L, seed = args[:4]
    from gaingen.baselines.gain_table import load_gain_table_config
    from gaingen.baselines.oracle import load_oracle_config, tune
    from gaingen.config import load_config
    from gaingen.rewards import load_reward_config
    from gaingen.specs import Specs, load_spec_config
    from gaingen.stability import closed_loop_radii, is_stable

    cfg = load_config()
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    ocfg = load_oracle_config()
    g = load_gain_table_config()
    s = Specs(
        T_r_max=np.array([T_r]), T_s_max=np.array([T_s]), OS_max=np.array([g.OS_max]),
        A=np.array([g.A]), e_ss_max=np.array([spec_cfg.e_ss_fraction * g.A]),
    )
    res = tune(s, np.array([J_L]), cfg, spec_cfg, rcfg, ocfg.m_cap, ocfg.budget, np.random.default_rng(seed))
    rad = closed_loop_radii(cfg, np.array([J_L]), res.gains[None])
    return {"passed": res.passed, "objective": res.objective, "K_p": float(res.gains[0]),
            "K_i": float(res.gains[1]), "K_d": float(res.gains[2]),
            "radius": float(rad.full[0]), "stable": bool(is_stable(rad, cfg)[0])}


def phase_b2(commit: str, workers: int) -> None:
    from gaingen.baselines.gain_table import (
        bin_loads, bin_tuning_loads, build_table, load_gain_table_config, search_loads, search_reference_rise_time,
    )
    from gaingen.baselines.oracle import load_oracle_config
    from gaingen.config import load_config
    from gaingen.rewards import load_reward_config
    from gaingen.splits import load_split_config
    from gaingen.specs import Specs, load_spec_config

    cfg = load_config(PLANT)
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    split = load_split_config()
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    ocfg = load_oracle_config()
    g = load_gain_table_config()
    chosen = None
    searches = []
    for n_bins in g.n_bins_candidates:
        print(f"\nB2 n_bins={n_bins}", flush=True)
        loads = search_loads(cfg, n_bins, split)
        seed_seq = np.random.SeedSequence(0)
        rows: list[dict] = []
        step = [0]
        ex = ProcessPoolExecutor(workers)

        def feasible(T_r, T_s, loads_):
            seeds = [int(s.generate_state(1)[0]) for s in seed_seq.spawn(len(loads_))]
            jobs = [(T_r, T_s, float(J), sd, str(PLANT)) for J, sd in zip(loads_, seeds)]
            out = list(ex.map(_b2_oracle, jobs))
            for J, o in zip(loads_, out):
                rows.append({"n_bins": n_bins, "step": step[0], "T_r_max": T_r, "T_s_max": T_s, "J_L": J, **o})
            print(f"  step {step[0]}: T_r {T_r:.4f} pass {sum(o['passed'] for o in out)}/{len(out)}", flush=True)
            step[0] += 1
            return np.array([o["passed"] for o in out])

        with ex:
            res = search_reference_rise_time(
                feasible, loads, g.T_r_start, g.T_s_center, spec_cfg.settle_to_rise_ratio,
                g.step_ratio, g.extra_steps, spec_cfg.ranges.T_r_max_hi,
            )
        reference = Specs(
            T_r_max=np.array([res.T_r]), T_s_max=np.array([res.T_s]), OS_max=np.array([g.OS_max]),
            A=np.array([g.A]), e_ss_max=np.array([spec_cfg.e_ss_fraction * g.A]),
        )
        table, results = build_table(
            cfg, spec_cfg, rcfg, ocfg.m_cap, ocfg.budget, reference, n_bins, np.random.default_rng(0), split,
        )
        n_pass = sum(r.passed for r in results)
        print(f"  table {n_pass}/{n_bins} bins passed; T_r {res.T_r:.4f} s", flush=True)
        searches.append({"n_bins": n_bins, "n_pass": n_pass, "T_r": float(res.T_r), "T_s": float(res.T_s)})
        if n_pass == n_bins and chosen is None:
            chosen = {
                "n_bins": n_bins, "reference": res, "reference_specs": reference,
                "table": table, "results": results, "search_rows": rows,
            }
            break
    if chosen is None:
        raise RuntimeError(f"no n_bins in {g.n_bins_candidates} had all bins pass: {searches}")
    n_bins = chosen["n_bins"]
    table, results, res = chosen["table"], chosen["results"], chosen["reference"]
    ref = {"T_r_max": float(res.T_r), "T_s_max": float(res.T_s), "OS_max": g.OS_max, "A": g.A}
    (RESULTS / "m3_b2_reference_spec.yaml").write_text(yaml.safe_dump({
        "commit": commit, "seed": 0, "n_bins": n_bins, "candidates_tried": searches,
        "first_pass_T_r_max": float(res.first_pass_T_r), "binding_loads": list(res.binding_loads),
        "reference_spec": ref,
    }, sort_keys=False))
    bins = []
    tune_pts = bin_tuning_loads(cfg, n_bins, split)
    lo, _, hi = bin_loads(cfg, n_bins)
    for b, r in enumerate(results):
        bins.append({
            "bin": b, "J_L_lo": float(lo[b]), "J_L_hi": float(hi[b]),
            "tuning_loads": tune_pts[b].tolist(), "gains": r.gains.tolist(),
            "objective": r.objective, "passed": r.passed,
        })
        print(f"  bin {b} [{lo[b]:.4g}, {hi[b]:.4g}] Kp {r.gains[0]:.1f} passed {r.passed}")
    table.save(RESULTS / "m3_b2_table.yaml", meta={
        "commit": commit, "seed": 0, "n_bins": n_bins, "reference_spec": ref, "bins": bins,
    })
    _write_csv(RESULTS / "m3_b2_reference_search.csv", commit, f"n_bins {n_bins}", chosen["search_rows"])


def phase_tag(commit: str, workers: int, allow_dirty: bool) -> None:
    cmd = [
        sys.executable, str(ROOT / "scripts" / "tag_oracle_feasible.py"),
        "--workers", str(workers), "--splits", "validation",
    ]
    if allow_dirty:
        cmd.append("--allow-dirty")
    subprocess.run(cmd, check=True, cwd=ROOT, env=_env())


def phase_val_baselines(commit: str) -> None:
    from gaingen.baselines.gain_table import GainTable
    from gaingen.config import load_config
    from gaingen.env import score_gains
    from gaingen.rewards import load_reward_config
    from gaingen.specs import Specs, load_spec_config

    cfg = load_config(PLANT)
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    data = np.load(SPLITS / "validation.npz")
    rows = sorted(
        csv.DictReader(l for l in (TAGS / "validation.csv").open() if not l.startswith("#")),
        key=lambda r: int(r["case"]),
    )
    specs = Specs(**{k: np.asarray(data[k]) for k in ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")})
    J_L = np.asarray(data["J_L"])
    feasible = np.array([str(r["passed"]) == "True" for r in rows])
    n = len(J_L)

    def success(passed):
        passed = np.asarray(passed, dtype=bool)
        return {
            "success_all": float(passed.mean()),
            "n_pass_all": int(passed.sum()),
            "n": n,
            "success_feasible": float(passed[feasible].mean()) if feasible.any() else float("nan"),
            "n_pass_feasible": int(passed[feasible].sum()),
            "n_feasible": int(feasible.sum()),
        }

    zn = yaml.safe_load((RESULTS / "m3_zn.yaml").read_text())["gains"]
    zn_gains = np.tile(np.array([[zn["K_p"], zn["K_i"], zn["K_d"]]], dtype=float), (n, 1))
    _, _, _, _, _, zn_passed, _ = score_gains(cfg, rcfg, specs, J_L, zn_gains)
    raw = yaml.safe_load((RESULTS / "m3_b2_table.yaml").read_text())
    table = GainTable(edges=np.array(raw["edges"]), gains=np.array(raw["gains"]))
    _, _, _, _, _, b2_passed, _ = score_gains(cfg, rcfg, specs, J_L, table.lookup(J_L))
    out = {
        "commit": commit, "split": "validation",
        "B1_ZN": success(zn_passed),
        "B2_table": {"n_bins": raw.get("n_bins"), **success(b2_passed)},
    }
    dest = RESULTS / "val_baselines.yaml"
    dest.write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"B1 all {out['B1_ZN']['success_all']:.3f} feas {out['B1_ZN']['success_feasible']:.3f}")
    print(f"B2 all {out['B2_table']['success_all']:.3f} feas {out['B2_table']['success_feasible']:.3f}")
    print(f"-> {dest.relative_to(ROOT)}")


def phase_m4(allow_dirty: bool) -> None:
    cmd = [sys.executable, str(ROOT / "scripts" / "train_m4.py"), "--config", str(TRAIN_CFG)]
    if allow_dirty:
        cmd.append("--allow-dirty")
    subprocess.run(cmd, check=True, cwd=ROOT, env=_env())


def _current_column() -> dict:
    import csv as csvmod

    rows = list(csvmod.DictReader(
        l for l in (ROOT / "experiments" / "results" / "m3_margin_oracle.csv").open() if not l.startswith("#")
    ))
    passed = np.array([r["passed"] == "True" for r in rows])
    gains = np.array([[float(r[k]) for k in ("K_p", "K_i", "K_d")] for r in rows])
    med = np.median(gains[passed], axis=0)
    val = yaml.safe_load((ROOT / "experiments" / "results" / "m4_val_baselines.yaml").read_text())
    m4 = yaml.safe_load((ROOT / "experiments" / "results" / "m4_3m" / "summary.yaml").read_text())
    return {
        "oracle_200_constrained": 0.675,
        "oracle_200_unconstrained": 0.715,
        "stability_cost": 0.04,
        "median_gains_constrained": {"K_p": float(med[0]), "K_i": float(med[1]), "K_d": float(med[2])},
        "B1_val_all": val["B1_ZN"]["success_all"],
        "B1_val_feasible": val["B1_ZN"]["success_feasible"],
        "B2_val_all": val["B2_table"]["success_all"],
        "B2_val_feasible": val["B2_table"]["success_feasible"],
        "learned_val_feasible": m4["variants"][m4["headline_winner"]]["median_feasible"],
        "learned_val_all": m4["variants"][m4["headline_winner"]]["median_all"],
        "headline": m4["headline_winner"],
        "m4_wall_s": m4["elapsed_s"],
        "sources": {
            "constrained": "experiments/results/m3_margin_oracle.csv",
            "unconstrained": "LOG 2026-10-26 stability study 71.5%",
            "val_baselines": "experiments/results/m4_val_baselines.yaml",
            "m4": "experiments/results/m4_3m/summary.yaml",
        },
    }


def phase_table(commit: str) -> Path:
    oracle = yaml.safe_load((RESULTS / "oracle_200_summary.yaml").read_text())
    val = yaml.safe_load((RESULTS / "val_baselines.yaml").read_text())
    m4_path = ROOT / "experiments" / "results" / "m4_sumitomo" / "summary.yaml"
    m4 = yaml.safe_load(m4_path.read_text()) if m4_path.exists() else {}
    winner = m4.get("headline_winner")
    learned = m4.get("variants", {}).get(winner, {}) if winner else {}
    out = {
        "commit": commit,
        "current": _current_column(),
        "sumitomo": {
            "oracle_200_constrained": oracle["constrained"]["feasible_rate"],
            "oracle_200_unconstrained": oracle["unconstrained"]["feasible_rate"],
            "stability_cost": oracle["stability_cost"],
            "median_gains_constrained": oracle["constrained"]["median_gains"],
            "B1_val_all": val["B1_ZN"]["success_all"],
            "B1_val_feasible": val["B1_ZN"]["success_feasible"],
            "B2_val_all": val["B2_table"]["success_all"],
            "B2_val_feasible": val["B2_table"]["success_feasible"],
            "learned_val_feasible": learned.get("median_feasible"),
            "learned_val_all": learned.get("median_all"),
            "headline": winner,
            "m4_wall_s": m4.get("elapsed_s"),
        },
    }
    dest = RESULTS / "comparison.yaml"
    dest.write_text(yaml.safe_dump(out, sort_keys=False))
    c, s = out["current"], out["sumitomo"]
    keys = (
        "oracle_200_unconstrained", "oracle_200_constrained", "stability_cost",
        "B1_val_all", "B1_val_feasible", "B2_val_all", "B2_val_feasible",
        "learned_val_feasible", "learned_val_all", "m4_wall_s",
    )
    print(f"{'metric':<28} {'current':>12} {'sumitomo':>12}")
    for k in keys:
        cv, sv = c.get(k), s.get(k)
        def fmt(v):
            if v is None:
                return "—"
            if k == "m4_wall_s":
                return f"{v/3600:.2f} h"
            return f"{v:.3f}"
        print(f"{k:<28} {fmt(cv):>12} {fmt(sv):>12}")
    print(f"-> {dest.relative_to(ROOT)}")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", nargs="*", default=["all"], choices=[*PHASES, "all"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    _apply_env()
    RESULTS.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT,
    ).stdout.strip()
    wanted = list(PHASES) if "all" in args.phase else list(args.phase)
    t0 = time.perf_counter()
    for phase in wanted:
        print(f"\n=== {phase} ===", flush=True)
        if phase == "ranges":
            phase_ranges(commit)
        elif phase == "splits":
            phase_splits(commit)
        elif phase == "oracle":
            phase_oracle(commit, args.workers)
        elif phase == "zn":
            phase_zn(commit)
        elif phase == "b2":
            phase_b2(commit, args.workers)
        elif phase == "tag":
            phase_tag(commit, args.workers, args.allow_dirty)
        elif phase == "val_baselines":
            phase_val_baselines(commit)
        elif phase == "m4":
            phase_m4(args.allow_dirty)
        elif phase == "table":
            phase_table(commit)
    print(f"\nwall {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
