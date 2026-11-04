"""Oracle budget check on primary validation. Does not read a test split.

Sample 100 cases still infeasible after the large-budget retag (seed 201).
Search them with population 64, 200 generations, 8 restarts, and warm starts
from ZN, the 2D schedule, the rigid-body rule, and final B6. If more than 2%
flip, run the same budget on every remaining infeasible validation case and
retag. Otherwise leave the tags as they are.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml
from stable_baselines3 import PPO

from gaingen.baselines.oracle import OracleBudget, load_oracle_config
from gaingen.baselines.pole_placement import pole_placement_gains
from gaingen.config import load_config, rated_output_torque
from gaingen.controller import gains_from_normalized
from gaingen.env import DEFAULT_REWARDS_PATH, normalize_context, score_gains
from gaingen.rewards import load_reward_config
from gaingen.runmeta import git_commit
from gaingen.specs import Specs, load_spec_config
from tag_oracle_protocol import (
    ROOT,
    STUDIES,
    _jobs,
    _read_rows,
    _run_case,
    _table,
    _write_rows,
    _zn_gains,
)

CHECK_POPSIZE = 64
CHECK_GENERATIONS = 200
CHECK_RESTARTS = 8
SAMPLE_N = 100
SAMPLE_SEED = 201
FLIP_RATE_MAX = 0.02
OUT = ROOT / "experiments" / "results" / "sumitomo_final" / "oracle_budget_check"


def _infeasible(path: Path) -> list[int]:
    return [int(r["case"]) for r in _read_rows(path) if str(r["passed"]) != "True"]


def _sample(cases: list[int]) -> np.ndarray:
    rng = np.random.default_rng(SAMPLE_SEED)
    pick = rng.choice(np.asarray(cases, dtype=int), size=SAMPLE_N, replace=False)
    return np.sort(pick)


def _run(jobs: list, workers: int) -> list[dict]:
    rows = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers) as ex:
        for k, row in enumerate(ex.map(_run_case, jobs, chunksize=1), start=1):
            rows.append(row)
            if k % 10 == 0 or k == len(jobs):
                n_pass = sum(bool(r["passed"]) for r in rows)
                print(
                    f"  {k}/{len(jobs)}  flips {n_pass}  {time.perf_counter() - t0:.0f}s",
                    flush=True,
                )
    return rows


def _method_passes(study, infeas: list[int]) -> dict:
    """How many infeasible-tagged validation cases each method passes."""
    cfg = load_config(study.plant)
    spec_cfg = load_spec_config(study.specs, cfg)
    rcfg = load_reward_config(DEFAULT_REWARDS_PATH, spec_cfg)
    data = np.load(study.splits / "validation.npz")
    specs = Specs(**{k: np.asarray(data[k], dtype=float) for k in ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")})
    J = np.asarray(data["J_L"], dtype=float)
    tau = np.asarray(data["tau_ext"], dtype=float)
    idx = np.asarray(infeas, dtype=int)
    sub = Specs(**{k: getattr(specs, k)[idx] for k in ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")})
    rated = rated_output_torque(cfg)
    table = _table(study.table)
    zn = _zn_gains(study.zn)
    chosen = yaml.safe_load(study.pole.read_text())
    b6, _ = pole_placement_gains(
        J[idx], sub.T_r_max, sub.T_s_max, sub.OS_max, cfg,
        float(chosen["alpha"]), float(chosen["margin"]), os_factor=float(chosen["os_factor"]),
    )
    b2 = table.lookup(J[idx], tau[idx], rated)
    b1 = np.repeat(zn[None], len(idx), axis=0)
    out = {}
    union = np.zeros(len(idx), dtype=bool)
    for name, gains in (("B1", b1), ("B2", b2), ("B6", b6)):
        passed = np.asarray(score_gains(cfg, rcfg, sub, J[idx], gains, tau_ext=tau[idx])[5], dtype=bool)
        union |= passed
        out[name] = {"n_pass": int(passed.sum()), "cases": idx[passed].astype(int).tolist()}
        print(f"{name} passes {int(passed.sum())} infeasible-tagged cases", flush=True)
    obs = normalize_context(specs, J, spec_cfg, cfg, tau_ext_hat=tau)
    learned_union = np.zeros(len(idx), dtype=bool)
    learned = {}
    root = ROOT / "experiments" / "results" / "m4_sumitomo_final"
    for variant in ("pass_fail", "graded"):
        for seed in range(5):
            model = PPO.load(str(root / variant / f"seed{seed}" / "best.zip"), device="cpu")
            actions, _ = model.policy.predict(obs, deterministic=True)
            gains = gains_from_normalized(np.asarray(actions, dtype=np.float64), cfg.gain_ranges)[idx]
            passed = np.asarray(score_gains(cfg, rcfg, sub, J[idx], gains, tau_ext=tau[idx])[5], dtype=bool)
            learned_union |= passed
            learned[f"{variant}_seed{seed}"] = int(passed.sum())
            print(f"{variant} seed {seed} passes {int(passed.sum())} infeasible-tagged cases", flush=True)
    union |= learned_union
    out["learned_passes"] = learned
    out["learned_union"] = int(learned_union.sum())
    out["any_method"] = int(union.sum())
    out["n_infeasible"] = int(len(idx))
    return out


def _merge(study, new_rows: list[dict], commit: str) -> None:
    dest = study.out / "validation.csv"
    backup = study.out / "validation_before_budget_check.csv"
    if not backup.is_file():
        backup.write_text(dest.read_text())
    prev = {int(r["case"]): r for r in _read_rows(dest)}
    for row in new_rows:
        prev[int(row["case"])] = row
    rows = [prev[i] for i in sorted(prev)]
    _write_rows(dest, rows, commit, "validation", "budget_check")


def main() -> None:
    os.environ["NUMBA_NUM_THREADS"] = "1"
    ap_workers = int(os.environ.get("GAINGEN_WORKERS", "8"))
    base = STUDIES["sumitomo_final"]
    study = replace(base, pole=ROOT / "experiments" / "results" / "sumitomo_final" / "b6_final.yaml")
    commit = git_commit(allow_dirty=True, cwd=ROOT)
    tags = base.out / "validation.csv"
    infeas = _infeasible(tags)
    print(f"infeasible {len(infeas)}", flush=True)
    methods = _method_passes(study, infeas)
    ocfg = load_oracle_config()
    budget = OracleBudget(CHECK_POPSIZE, CHECK_GENERATIONS, CHECK_RESTARTS, ocfg.budget.sigma0)
    zn = _zn_gains(study.zn)
    table = _table(study.table)
    split_seed = int(yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text())["splits"]["seeds"]["validation"])
    jobs = _jobs(study, "validation", split_seed, budget, ocfg.m_cap, retag=True, zn=zn, table=table)
    by_case = {j[0]: j for j in jobs}
    sample = _sample(infeas)
    sample_jobs = [by_case[int(i)] for i in sample]
    OUT.mkdir(parents=True, exist_ok=True)
    print(
        f"sample {SAMPLE_N} seed {SAMPLE_SEED}: pop {CHECK_POPSIZE} gen {CHECK_GENERATIONS} "
        f"restarts {CHECK_RESTARTS}",
        flush=True,
    )
    t0 = time.perf_counter()
    sample_rows = _run(sample_jobs, ap_workers)
    n_flip = sum(bool(r["passed"]) for r in sample_rows)
    rate = n_flip / SAMPLE_N
    _write_rows(OUT / "sample.csv", sample_rows, commit, "validation", "budget_check_sample")
    expand = rate > FLIP_RATE_MAX
    rest_rows: list[dict] = []
    if expand:
        done = set(int(i) for i in sample)
        rest = [by_case[i] for i in infeas if i not in done]
        print(f"flip rate {rate:.3f} > {FLIP_RATE_MAX}: searching the other {len(rest)}", flush=True)
        rest_rows = _run(rest, ap_workers)
        _merge(study, sample_rows + rest_rows, commit)
    report = {
        "commit": commit,
        "sample_seed": SAMPLE_SEED,
        "n_infeasible": len(infeas),
        "n_sample": SAMPLE_N,
        "n_flip": n_flip,
        "flip_rate": rate,
        "expanded": expand,
        "n_flip_rest": sum(bool(r["passed"]) for r in rest_rows),
        "seconds": time.perf_counter() - t0,
        "budget": {
            "popsize": CHECK_POPSIZE,
            "max_generations": CHECK_GENERATIONS,
            "restarts": CHECK_RESTARTS,
            "warm_starts": ["B1", "B2", "rule_action", "B6"],
            "b6": {"alpha": 4.0, "margin": 2.0, "os_factor": 0.25},
        },
        "methods_on_infeasible_tags": methods,
    }
    (OUT / "report.yaml").write_text(yaml.safe_dump(report, sort_keys=False))
    print(f"flips {n_flip}/{SAMPLE_N} ({rate:.3f}) expanded={expand}", flush=True)


if __name__ == "__main__":
    main()
