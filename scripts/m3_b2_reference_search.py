"""M3 B2 reference spec: search the reference T_r_max (procedure in gaingen.baselines.gain_table).

Runs the B4 oracle (budget A) at each training-region tuning load. When load
torque is on, that load is scored by the worst of torque fractions
{-fraction_max, 0, +fraction_max} times rated output torque (N·m). The search
still returns one pass/fail per load. Writes
experiments/results/m3_b2_reference_search.csv (one row per step and load)
and experiments/results/m3_b2_reference_spec.yaml (the spec B2 is built for).

    python scripts/m3_b2_reference_search.py [--seed 0] [--workers 8]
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


def _oracle(args):
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    from gaingen.baselines.gain_table import expand_load_torque_cases, load_gain_table_config
    from gaingen.baselines.oracle import load_oracle_config, tune
    from gaingen.config import load_config
    from gaingen.rewards import load_reward_config
    from gaingen.specs import Specs, load_spec_config

    T_r, T_s, J_L, seed = args
    cfg = load_config()
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    ocfg = load_oracle_config()
    g = load_gain_table_config()
    s = Specs(T_r_max=np.array([T_r]), T_s_max=np.array([T_s]), OS_max=np.array([g.OS_max]),
              A=np.array([g.A]), e_ss_max=np.array([spec_cfg.e_ss_fraction * g.A]))
    from gaingen.stability import closed_loop_radii, is_stable

    loads_i, tau_i = expand_load_torque_cases(cfg, np.array([J_L]))
    res = tune(
        s, loads_i, cfg, spec_cfg, rcfg, ocfg.m_cap, ocfg.budget,
        np.random.default_rng(seed), tau_ext=tau_i,
    )
    k = int(np.argmin(res.per_load_objective))
    m = res.metrics
    rad = closed_loop_radii(cfg, np.array([J_L]), res.gains[None])
    return {"passed": res.passed, "objective": res.objective, "t_r": float(m.t_r[k]), "t_s": float(m.t_s[k]),
            "overshoot": float(m.overshoot[k]), "e_ss_over_A": float(m.e_ss[k] / g.A),
            "K_p": res.gains[0], "K_i": res.gains[1], "K_d": res.gains[2],
            "radius": float(rad.full[0]), "stable": bool(is_stable(rad, cfg)[0])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-csv", type=Path, default=ROOT / "experiments" / "results" / "m3_b2_reference_search.csv")
    ap.add_argument("--out-yaml", type=Path, default=ROOT / "experiments" / "results" / "m3_b2_reference_spec.yaml")
    ap.add_argument("--n-bins", type=int, default=None, help="override gain_table.n_bins")
    args = ap.parse_args()
    os.environ["NUMBA_NUM_THREADS"] = "1"

    from gaingen.baselines.gain_table import bin_loads, load_gain_table_config, search_loads, search_reference_rise_time
    from gaingen.config import load_config
    from gaingen.splits import load_split_config
    from gaingen.specs import load_spec_config

    cfg = load_config()
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    split = load_split_config()
    g = load_gain_table_config()
    n_bins = args.n_bins if args.n_bins is not None else g.n_bins
    lo, _, hi = bin_loads(cfg, n_bins)
    loads = search_loads(cfg, n_bins, split)
    seed_seq = np.random.SeedSequence(args.seed)
    rows: list[dict] = []
    ex = ProcessPoolExecutor(args.workers)
    step = [0]

    def feasible(T_r, T_s, loads_):
        seeds = [int(s.generate_state(1)[0]) for s in seed_seq.spawn(len(loads_))]
        out = list(ex.map(_oracle, [(T_r, T_s, float(J), sd) for J, sd in zip(loads_, seeds)]))
        for J, o in zip(loads_, out):
            rows.append({"step": step[0], "T_r_max": T_r, "T_s_max": T_s, "J_L": J, **o})
        print(f"step {step[0]}: T_r {T_r:.4f} T_s {T_s:.3f}  pass {sum(o['passed'] for o in out)}/{len(out)}  "
              f"failing loads {[f'{J:.4g}' for J, o in zip(loads_, out) if not o['passed']]}", flush=True)
        step[0] += 1
        return np.array([o["passed"] for o in out])

    t0 = time.perf_counter()
    with ex:
        res = search_reference_rise_time(feasible, loads, g.T_r_start, g.T_s_center, spec_cfg.settle_to_rise_ratio,
                                         g.step_ratio, g.extra_steps, spec_cfg.ranges.T_r_max_hi)
    elapsed = time.perf_counter() - t0

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    out = args.out_csv
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        f.write(f"# commit {commit}, seed {args.seed}, reference T_r {res.T_r:.4f} s, T_s {res.T_s:.4f} s\n")
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    spec_out = args.out_yaml
    spec_out.write_text(yaml.safe_dump({
        "commit": commit, "seed": args.seed, "n_bins": n_bins,
        "first_pass_T_r_max": float(res.first_pass_T_r),
        "binding_loads": list(res.binding_loads),
        "reference_spec": {"T_r_max": float(res.T_r), "T_s_max": float(res.T_s), "OS_max": g.OS_max, "A": g.A},
    }, sort_keys=False))
    print(f"\n{len(res.trace)} steps in {elapsed:.0f} s -> {out.resolve().relative_to(ROOT)}")
    print(f"bins (kg·m²): " + ", ".join(f"[{a:.4g}, {b:.4g}]" for a, b in zip(lo, hi)))
    print(f"first all-pass T_r_max {res.first_pass_T_r:.4f} s; binding loads {[f'{J:.4g}' for J in res.binding_loads]}")
    print(f"reference spec: T_r_max {res.T_r:.4f} s, T_s_max {res.T_s:.4f} s, OS_max {g.OS_max}, A {g.A} rad")


if __name__ == "__main__":
    main()
