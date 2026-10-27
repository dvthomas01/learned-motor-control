"""Study rerun under the 2026-10-27 pass definition (frictionless linear stability required).

Does not overwrite the unconstrained M3 result files. Writes experiments/results/m3_stable_*.

    python scripts/m3_stable_rerun.py [--workers 8] [--seed 0]
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
PY = sys.executable


def run(cmd: list[str]) -> None:
    print("\n+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def zn_radii() -> dict:
    from gaingen.baselines.zn import load_zn_config, ultimate_from_frequency, linear_zn_config, zn_gains
    from gaingen.config import load_config
    from gaingen.stability import closed_loop_radii, is_stable

    cfg = load_config()
    zcfg = load_zn_config()
    gains = zn_gains(*ultimate_from_frequency(linear_zn_config(cfg), cfg.load.J_L_nominal, zcfg.frequency_points)[:2], zcfg)
    loads = np.array([cfg.load.J_L_train_min, cfg.load.J_L_nominal, cfg.load.J_L_train_max])
    R = closed_loop_radii(cfg, loads, np.tile(gains, (3, 1)))
    names = ("min", "nominal", "max")
    out = {"gains": {"K_p": float(gains[0]), "K_i": float(gains[1]), "K_d": float(gains[2])}, "R": {}}
    print("\nZN gains and frictionless linear R:")
    for name, J, r, ok in zip(names, loads, R.full, is_stable(R, cfg)):
        out["R"][name] = {"J_L": float(J), "radius": float(r), "stable": bool(ok)}
        print(f"  {name:8s} J_L {J:g}  R {r:.6f}  stable {bool(ok)}")
    return out


def summarize(zn: dict, prefix: str = "m3_stable") -> None:
    bound = 0.99
    oracle_path = RESULTS / f"{prefix}_oracle.csv"
    rows = list(csv.DictReader(l for l in oracle_path.open() if not l.startswith("#")))
    passed = np.array([r["passed"] == "True" for r in rows])
    gains = np.array([[float(r[k]) for k in ("K_p", "K_i", "K_d")] for r in rows])
    acts = np.array([[float(r[k]) for k in ("a_K_p", "a_K_i", "a_K_d")] for r in rows])
    med = np.median(gains[passed], axis=0) if passed.any() else np.full(3, np.nan)
    n_bound = int(np.any(np.abs(acts) > bound, axis=1).sum())
    n_bound_pass = int(np.any(np.abs(acts[passed]) > bound, axis=1).sum()) if passed.any() else 0

    spec = yaml.safe_load((RESULTS / f"{prefix}_b2_reference_spec.yaml").read_text())
    table = yaml.safe_load((RESULTS / f"{prefix}_b2_table.yaml").read_text())
    check = list(csv.DictReader(l for l in (RESULTS / f"{prefix}_b2_check.csv").open() if not l.startswith("#")))
    ok_b2 = np.array([r["b2_passed"] == "True" for r in check])
    ok_zn = np.array([r["zn_passed"] == "True" for r in check])
    feas = np.array([r["oracle_feasible"] == "True" for r in check])

    light = list(csv.DictReader(l for l in (RESULTS / f"{prefix}_light_load.csv").open() if not l.startswith("#")))

    print("\n=== stability-as-pass study rerun ===")
    print(f"{'method':<22} {'result'}")
    print(f"{'oracle 200 feasible':<22} {passed.mean():.1%} ({passed.sum()}/{len(passed)})")
    print(f"{'oracle median Kp/Ki/Kd':<22} {med[0]:.3g} / {med[1]:.3g} / {med[2]:.3g} (passers)")
    print(f"{'oracle bound hits':<22} {n_bound}/{len(rows)} cases, {n_bound_pass} of them passers (|a|>{bound})")
    print(f"{'B2 reference spec':<22} T_r {spec['reference_spec']['T_r_max']:.4f} s, "
          f"T_s {spec['reference_spec']['T_s_max']:.4f} s, binding {spec['binding_loads']}")
    print(f"{'B2 first-pass T_r':<22} {spec['first_pass_T_r_max']:.4f} s")
    n_bins_pass = sum(1 for b in table["bins"] if b["passed"])
    print(f"{'B2 bins passed':<22} {n_bins_pass}/{len(table['bins'])}")
    print(f"{'ZN R (min/nom/max)':<22} " + " / ".join(f"{zn['R'][k]['radius']:.4f}" for k in ("min", "nominal", "max")))
    print(f"{'ZN stable?':<22} " + " / ".join(str(zn["R"][k]["stable"]) for k in ("min", "nominal", "max")))
    print(f"{'ZN near-ref pass':<22} all {ok_zn.mean():.1%}, oracle-feasible {ok_zn[feas].mean() if feas.any() else float('nan'):.1%}")
    print(f"{'B2 near-ref pass':<22} all {ok_b2.mean():.1%}, oracle-feasible {ok_b2[feas].mean() if feas.any() else float('nan'):.1%}")
    n_ess = sum(r["passed"] == "True" for r in light)
    n_ess_ki0 = sum(r["Ki0_e_ss_ok"] == "True" for r in light)
    n_off_ki0 = sum(r["Ki0_passed"] == "True" for r in light)
    print(f"{'light-load pass':<22} {n_ess}/{len(light)}; e_ss<=1% with Ki=0 {n_ess_ki0}/{len(light)}; "
          f"official pass Ki=0 {n_off_ki0}/{len(light)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prefix", default="m3_stable", help="output filename prefix in experiments/results")
    args = ap.parse_args()
    w, s = str(args.workers), str(args.seed)
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = args.prefix

    run([PY, "scripts/m3_gain_range_check.py", "--seed", s, "--workers", w,
         "--out", str(RESULTS / f"{p}_oracle.csv")])
    run([PY, "scripts/m3_b2_reference_search.py", "--seed", s, "--workers", w,
         "--out-csv", str(RESULTS / f"{p}_b2_reference_search.csv"),
         "--out-yaml", str(RESULTS / f"{p}_b2_reference_spec.yaml")])
    run([PY, "scripts/m3_b2_table.py", "--seed", s, "--workers", w,
         "--ref-file", str(RESULTS / f"{p}_b2_reference_spec.yaml"),
         "--table-out", str(RESULTS / f"{p}_b2_table.yaml"),
         "--check-out", str(RESULTS / f"{p}_b2_check.csv")])
    run([PY, "scripts/m3_light_load_check.py", "--seed", s,
         "--out", str(RESULTS / f"{p}_light_load.csv")])
    zn = zn_radii()
    (RESULTS / f"{p}_zn.yaml").write_text(yaml.safe_dump(zn, sort_keys=False))
    summarize(zn, p)


if __name__ == "__main__":
    main()
