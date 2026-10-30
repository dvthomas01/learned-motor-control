"""M3 B2 gain table: build it for the searched reference spec, then sanity-check it.

1. Build: each of the n_bins log-spaced bins is tuned by the oracle (budget A), scored
   by its worst training-region load. When load torque is on, that worst case also
   crosses torque fractions {-fraction_max, 0, +fraction_max} of rated output torque
   (N·m). When it is off, the load list is unchanged. Reference spec read from
   experiments/results/m3_b2_reference_spec.yaml.
2. Reference check: the reference spec at log-spaced loads over the training range.
3. Near-reference check (Dami): specs with each of T_r_max, T_s_max, OS_max, A
   log-uniform within a factor of the reference (T_s_max >= settle_to_rise_ratio T_r_max
   enforced by resampling), loads log-uniform over the training range. B2 success is
   reported on all cases and on oracle-feasible cases; B1 (ZN) on the same cases for context.
   The test splits do not exist yet, so this is a sanity check, not the M6 evaluation.

Writes experiments/results/m3_b2_table.yaml and m3_b2_check.csv.

    python scripts/m3_b2_table.py [--seed 0] [--workers 8]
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
RESULTS = ROOT / "experiments" / "results"


def _oracle(args):
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    from gaingen.baselines.oracle import load_oracle_config, tune
    from gaingen.config import load_config
    from gaingen.rewards import load_reward_config
    from gaingen.specs import Specs, load_spec_config

    spec_row, J_L, seed = args
    cfg = load_config()
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    ocfg = load_oracle_config()
    s = Specs(**{k: np.array([v]) for k, v in spec_row.items()})
    return tune(s, np.array([J_L]), cfg, spec_cfg, rcfg, ocfg.m_cap, ocfg.budget, np.random.default_rng(seed)).passed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ref-file", type=Path, default=RESULTS / "m3_b2_reference_spec.yaml")
    ap.add_argument("--table-out", type=Path, default=RESULTS / "m3_b2_table.yaml")
    ap.add_argument("--check-out", type=Path, default=RESULTS / "m3_b2_check.csv")
    ap.add_argument("--n-bins", type=int, default=None, help="override gain_table.n_bins")
    args = ap.parse_args()

    from gaingen.baselines.gain_table import bin_tuning_loads, build_table, load_gain_table_config, training_load_grid
    from gaingen.baselines.oracle import load_oracle_config
    from gaingen.config import load_config
    from gaingen.metrics import metrics_from_response
    from gaingen.rewards import load_reward_config, passes
    from gaingen.sim import simulate_step
    from gaingen.splits import in_heldout_spec_box, load_split_config, sample_train_loads
    from gaingen.specs import Specs, load_spec_config
    from gaingen.stability import closed_loop_radii, is_stable

    cfg = load_config()
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    split = load_split_config()
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    ocfg = load_oracle_config()
    g = load_gain_table_config()
    ref_file = yaml.safe_load(args.ref_file.read_text())
    ref = ref_file["reference_spec"]
    reference = Specs(T_r_max=np.array([ref["T_r_max"]]), T_s_max=np.array([ref["T_s_max"]]),
                      OS_max=np.array([ref["OS_max"]]), A=np.array([ref["A"]]),
                      e_ss_max=np.array([spec_cfg.e_ss_fraction * ref["A"]]))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    ss = np.random.SeedSequence(args.seed)
    build_seq, check_seq = ss.spawn(2)

    # 1. Build
    t0 = time.perf_counter()
    n_bins = args.n_bins if args.n_bins is not None else g.n_bins
    table, results = build_table(cfg, spec_cfg, rcfg, ocfg.m_cap, ocfg.budget, reference, n_bins,
                                 np.random.default_rng(build_seq))
    t_build = time.perf_counter() - t0
    bins = []
    print(f"reference spec {ref} (from m3_b2_reference_spec.yaml, commit {ref_file['commit']})")
    print(f"built {n_bins} bins in {t_build:.0f} s")
    print(f"{'bin':>3} {'J_L range':>18} {'K_p':>8} {'K_i':>9} {'K_d':>7} {'worst obj':>9} {'pass':>5}  per-load obj")
    tune_pts = bin_tuning_loads(cfg, n_bins, split)
    for b, r in enumerate(results):
        bins.append({"bin": b, "J_L_lo": float(table.edges[b]), "J_L_hi": float(table.edges[b + 1]),
                     "tuning_loads": tune_pts[b].tolist(),
                     "gains": r.gains.tolist(), "objective": r.objective, "passed": r.passed,
                     "per_load_objective": r.per_load_objective.tolist()})
        print(f"{b:3d} [{table.edges[b]:.4g}, {table.edges[b + 1]:.4g}] {r.gains[0]:8.1f} {r.gains[1]:9.3g} "
              f"{r.gains[2]:7.2f} {r.objective:9.3f} {str(r.passed):>5}  {np.round(r.per_load_objective, 3)}")
    table.save(args.table_out, meta={
        "commit": commit, "seed": args.seed, "reference_spec": ref, "budget": vars(ocfg.budget), "bins": bins})

    def run(gains, specs, loads):
        r = simulate_step(gains, loads, specs.A, cfg)
        m = metrics_from_response(r, specs.A, cfg)
        return passes(m, specs, rcfg, stable=is_stable(closed_loop_radii(cfg, loads, gains), cfg))

    # 2. Reference spec over a dense training-region load grid
    grid = training_load_grid(cfg, split, g.check_reference_loads)
    ref_rows = Specs(**{k: np.repeat(v, len(grid)) for k, v in vars(reference).items()})
    ok_ref = run(table.lookup(grid), ref_rows, grid)
    print(f"\nreference spec on {len(grid)} training-region loads: B2 passes {ok_ref.sum()}/{len(grid)}"
          + (f"; fails at {np.round(grid[~ok_ref], 4).tolist()}" if (~ok_ref).any() else ""))

    # 3. Near-reference specs
    rng = np.random.default_rng(check_seq)
    f = g.check_near_factor
    n = g.check_near_cases
    keys = ("T_r_max", "T_s_max", "OS_max", "A")
    draws = {k: [] for k in keys}
    while len(draws["A"]) < n:
        d = {k: ref[k] * np.exp(rng.uniform(-np.log(f), np.log(f))) for k in keys}
        if d["T_s_max"] >= spec_cfg.settle_to_rise_ratio * d["T_r_max"] and not in_heldout_spec_box(
                np.array([d["T_r_max"]]), np.array([d["OS_max"]]), split)[0]:
            for k in keys:
                draws[k].append(d[k])
    near = Specs(**{k: np.array(v) for k, v in draws.items()},
                 e_ss_max=spec_cfg.e_ss_fraction * np.array(draws["A"]))
    loads = sample_train_loads(n, cfg, split, rng)
    seeds = rng.integers(0, 2**31 - 1, n)
    ok_b2 = run(table.lookup(loads), near, loads)
    zn = yaml.safe_load((RESULTS / "m3_zn.yaml").read_text())["gains"]
    ok_zn = run(np.tile([zn["K_p"], zn["K_i"], zn["K_d"]], (n, 1)), near, loads)
    os.environ["NUMBA_NUM_THREADS"] = "1"
    jobs = [({k: float(getattr(near, k)[i]) for k in (*keys, "e_ss_max")}, float(loads[i]), int(seeds[i])) for i in range(n)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as ex:
        feasible = np.array(list(ex.map(_oracle, jobs)))
    t_oracle = time.perf_counter() - t0

    args.check_out.parent.mkdir(parents=True, exist_ok=True)
    with args.check_out.open("w", newline="") as fh:
        fh.write(f"# commit {commit}, seed {args.seed}, near_factor {f}, n {n}\n")
        w = csv.writer(fh)
        w.writerow([*keys, "J_L", "bin", "oracle_feasible", "b2_passed", "zn_passed"])
        for i in range(n):
            w.writerow([*(getattr(near, k)[i] for k in keys), loads[i], table.bin_index(loads[i:i + 1])[0],
                        feasible[i], ok_b2[i], ok_zn[i]])

    print(f"\nnear-reference specs (each within x{f}), {n} cases, oracle feasibility in {t_oracle:.0f} s:")
    print(f"  oracle-feasible: {feasible.mean():.1%}")
    print(f"  B2 success: all {ok_b2.mean():.1%}, oracle-feasible {ok_b2[feasible].mean():.1%}")
    print(f"  B1 (ZN) success: all {ok_zn.mean():.1%}, oracle-feasible {ok_zn[feasible].mean():.1%}")
    idx = table.bin_index(loads)
    for b in range(n_bins):
        m = (idx == b) & feasible
        print(f"  bin {b}: {m.sum():3d} feasible cases, B2 {ok_b2[m].mean() if m.any() else np.nan:.1%}")
    if np.any(ok_b2 & ~feasible):
        print(f"  oracle misses (B2 passes, oracle failed): {np.sum(ok_b2 & ~feasible)}")


if __name__ == "__main__":
    main()
