"""M3 gain-range check: do oracle (B4) gains press against the configured gain bounds?

The oracle searches the normalized box [-1, 1]^3, so a bound hit is |action| > BOUND_HIT.
A lower-bound hit on K_i or K_d means "term off" (the low bounds are off_ratio times the
smallest nominal value, by design). Upper-bound hits, or any K_p hit, would mean the ranges
may be cutting off better gains; per Dami these are reported, never fixed by widening.

Same 200 cases and per-case seeds as scripts/m3_oracle_budget_check.py, budget A.
Writes experiments/results/m3_gain_range_check.csv.

    python scripts/m3_gain_range_check.py [--n 200] [--seed 0] [--workers 8]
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

ROOT = Path(__file__).resolve().parents[1]
BOUND_HIT = 0.99
GAIN_NAMES = ("K_p", "K_i", "K_d")


def _case(args):
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    from gaingen.baselines.oracle import load_oracle_config, tune
    from gaingen.config import load_config
    from gaingen.rewards import load_reward_config
    from gaingen.specs import Specs, load_spec_config

    i, spec_row, J_L, seed = args
    cfg = load_config()
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    ocfg = load_oracle_config()
    s = Specs(**{k: np.array([v]) for k, v in spec_row.items()})
    from gaingen.stability import closed_loop_radii, is_stable

    res = tune(s, np.array([J_L]), cfg, spec_cfg, rcfg, ocfg.m_cap, ocfg.budget, np.random.default_rng(seed))
    radius = float(closed_loop_radii(cfg, np.array([J_L]), res.gains[None])[0])
    out = {"case": i, "J_L": J_L, **spec_row, "passed": res.passed, "objective": res.objective,
           "radius": radius, "stable": bool(is_stable(np.array([radius]), cfg)[0])}
    for n, a, g in zip(GAIN_NAMES, res.action, res.gains):
        out |= {f"a_{n}": float(a), n: float(g)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "results" / "m3_gain_range_check.csv")
    args = ap.parse_args()
    os.environ["NUMBA_NUM_THREADS"] = "1"

    from gaingen.config import load_config
    from gaingen.env import log_uniform_loads
    from gaingen.specs import load_spec_config, sample_specs

    cfg = load_config()
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rng = np.random.default_rng(args.seed)
    specs = sample_specs(args.n, spec_cfg, rng)
    loads = log_uniform_loads(cfg)(rng, args.n)
    seeds = rng.integers(0, 2**31 - 1, args.n)
    jobs = [(i, {k: float(v[i]) for k, v in vars(specs).items()}, float(loads[i]), int(seeds[i])) for i in range(args.n)]

    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(_case, jobs))
    elapsed = time.perf_counter() - t0

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        f.write(f"# commit {commit}, seed {args.seed}, n {args.n}, ranges low {cfg.gain_ranges.low} high {cfg.gain_ranges.high}\n")
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    passed = np.array([r["passed"] for r in rows])
    acts = np.array([[r[f"a_{n}"] for n in GAIN_NAMES] for r in rows])
    gains = np.array([[r[n] for n in GAIN_NAMES] for r in rows])
    print(f"{args.n} cases in {elapsed:.0f} s -> {out.relative_to(ROOT)}; passed {passed.sum()}")
    print(f"ranges: low {cfg.gain_ranges.low}, high {cfg.gain_ranges.high}")
    print(f"{'gain':>4} {'group':>7} {'n':>4} {'at low':>7} {'at high':>8} {'min gain':>10} {'max gain':>10} {'min a':>7} {'max a':>7}")
    for j, n in enumerate(GAIN_NAMES):
        for label, mask in (("passed", passed), ("failed", ~passed)):
            if not mask.any():
                continue
            a, g = acts[mask, j], gains[mask, j]
            print(f"{n:>4} {label:>7} {mask.sum():4d} {np.sum(a < -BOUND_HIT):7d} {np.sum(a > BOUND_HIT):8d} "
                  f"{g.min():10.3g} {g.max():10.3g} {a.min():7.3f} {a.max():7.3f}")
    hi = acts > BOUND_HIT
    for r, h in zip(rows, hi):
        if h.any():
            print(f"  upper hit case {r['case']}: {[n for n, x in zip(GAIN_NAMES, h) if x]} passed {r['passed']} "
                  f"J_L {r['J_L']:.4g} T_r {r['T_r_max']:.3g} A {r['A']:.3g}")


if __name__ == "__main__":
    main()
