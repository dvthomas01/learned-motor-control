"""M3 oracle budget check: does the default CMA-ES budget find the same pass/fail verdict
as the larger validation budget? Dami's rule: if < 1% of cases flip, the default is fine.

Cases: specs from sample_specs, loads log-uniform over the training range (the test
splits do not exist yet; this tunes no learned method). Writes
experiments/results/m3_oracle_budget.csv.

    python scripts/m3_oracle_budget_check.py [--n 200] [--seed 0] [--workers 8]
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
    out = {"case": i, "J_L": J_L, **spec_row}
    for name, budget in (("A", ocfg.budget), ("B", ocfg.validation_budget)):
        t0 = time.perf_counter()
        res = tune(s, np.array([J_L]), cfg, spec_cfg, rcfg, ocfg.m_cap, budget, np.random.default_rng(seed))
        out |= {f"passed_{name}": res.passed, f"objective_{name}": res.objective,
                f"evals_{name}": res.n_evals, f"seconds_{name}": time.perf_counter() - t0}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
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
    out = ROOT / "experiments" / "results" / "m3_oracle_budget.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        f.write(f"# commit {commit}, seed {args.seed}, n {args.n}\n")
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    pA = np.array([r["passed_A"] for r in rows])
    pB = np.array([r["passed_B"] for r in rows])
    oA = np.array([r["objective_A"] for r in rows])
    oB = np.array([r["objective_B"] for r in rows])
    flips = pA != pB
    print(f"{args.n} cases in {elapsed:.0f} s -> {out.relative_to(ROOT)}")
    print(f"feasible: A {pA.mean():.1%}, B {pB.mean():.1%}")
    print(f"flips: {flips.sum()} ({flips.mean():.1%}); A-fail/B-pass {np.sum(~pA & pB)}, A-pass/B-fail {np.sum(pA & ~pB)}")
    both = pA & pB
    if both.any():
        d = oB[both] - oA[both]
        print(f"objective gain B - A on cases both pass: median {np.median(d):.4f}, max {d.max():.4f}")
    print(f"mean seconds per case: A {np.mean([r['seconds_A'] for r in rows]):.2f}, "
          f"B {np.mean([r['seconds_B'] for r in rows]):.2f}")
    for r in (r for r, f in zip(rows, flips) if f):
        print(f"  flip case {r['case']}: J_L {r['J_L']:.4g}, T_r {r['T_r_max']:.3g}, T_s {r['T_s_max']:.3g}, "
              f"OS {r['OS_max']:.3g}, A {r['A']:.3g}, obj A {r['objective_A']:.3f}, B {r['objective_B']:.3f}")


if __name__ == "__main__":
    main()
