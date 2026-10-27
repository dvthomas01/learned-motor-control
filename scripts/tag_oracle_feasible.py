"""Tag every saved split with oracle_feasible. Does not modify the split npz files.

Writes experiments/results/oracle_tags/{split}.csv (full per-case oracle output)
and experiments/results/oracle_tags/summary.yaml. Resumes a partial CSV.

    python scripts/tag_oracle_feasible.py [--workers 8]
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
SPLITS_DIR = ROOT / "experiments" / "splits"
OUT_DIR = ROOT / "experiments" / "results" / "oracle_tags"
SPLIT_NAMES = (
    "validation", "test_id", "heldout_interior",
    "extrapolation_lo", "extrapolation_hi", "heldout_specs",
)
FIELDNAMES = (
    "case", "J_L", "T_r_max", "T_s_max", "OS_max", "A", "e_ss_max",
    "passed", "objective", "radius", "stable",
    "a_K_p", "K_p", "a_K_i", "K_i", "a_K_d", "K_d",
    "t_r", "t_s", "overshoot", "e_ss", "diverged", "unsettled",
    "margin_rise", "margin_settle", "margin_overshoot", "margin_ss",
    "restart_objectives", "restarts_passed", "n_evals",
)


def _case(args):
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    from gaingen.baselines.oracle import load_oracle_config, margins, tune
    from gaingen.config import load_config
    from gaingen.rewards import load_reward_config
    from gaingen.specs import Specs, load_spec_config
    from gaingen.stability import closed_loop_radii, is_stable

    i, spec_row, J_L, seed = args
    cfg = load_config()
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    ocfg = load_oracle_config()
    s = Specs(**{k: np.array([v]) for k, v in spec_row.items()})
    res = tune(s, np.array([J_L]), cfg, spec_cfg, rcfg, ocfg.m_cap, ocfg.budget, np.random.default_rng(seed))
    radius = float(closed_loop_radii(cfg, np.array([J_L]), res.gains[None])[0])
    m = res.metrics
    mg = margins(m, s, rcfg)[0]
    restarts = res.restart_objectives
    return {
        "case": i, "J_L": J_L, **spec_row,
        "passed": res.passed, "objective": res.objective,
        "radius": radius, "stable": bool(is_stable(np.array([radius]), cfg)[0]),
        "a_K_p": float(res.action[0]), "K_p": float(res.gains[0]),
        "a_K_i": float(res.action[1]), "K_i": float(res.gains[1]),
        "a_K_d": float(res.action[2]), "K_d": float(res.gains[2]),
        "t_r": float(m.t_r[0]), "t_s": float(m.t_s[0]),
        "overshoot": float(m.overshoot[0]), "e_ss": float(m.e_ss[0]),
        "diverged": bool(m.diverged[0]), "unsettled": bool(m.unsettled[0]),
        "margin_rise": float(mg[0]), "margin_settle": float(mg[1]),
        "margin_overshoot": float(mg[2]), "margin_ss": float(mg[3]),
        "restart_objectives": ";".join(f"{o:.6g}" for o in restarts),
        "restarts_passed": ";".join(str(int(o >= 1.0)) for o in restarts),
        "n_evals": res.n_evals,
    }


def _done_indices(path: Path) -> set[int]:
    if not path.exists():
        return set()
    rows = list(csv.DictReader(l for l in path.open() if not l.startswith("#")))
    return {int(r["case"]) for r in rows}


def _jobs_for_split(name: str, seed: int) -> list[tuple]:
    data = np.load(SPLITS_DIR / f"{name}.npz")
    n = len(data["J_L"])
    keys = ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")
    seeds = np.random.SeedSequence(seed).generate_state(n)
    return [
        (i, {k: float(data[k][i]) for k in keys}, float(data["J_L"][i]), int(seeds[i] % 2**31) or 1)
        for i in range(n)
    ]


def _write_header(path: Path, commit: str, name: str) -> None:
    new = not path.exists()
    if new:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as fh:
            fh.write(f"# commit {commit}, split {name}, oracle_feasible tagging\n")
            csv.DictWriter(fh, fieldnames=FIELDNAMES).writeheader()


def tag_split(name: str, seed: int, workers: int, commit: str) -> dict:
    out = OUT_DIR / f"{name}.csv"
    _write_header(out, commit, name)
    done = _done_indices(out)
    jobs = [j for j in _jobs_for_split(name, seed) if j[0] not in done]
    print(f"{name}: {len(done)} already tagged, {len(jobs)} remaining", flush=True)
    t0 = time.perf_counter()
    if jobs:
        with ProcessPoolExecutor(workers) as ex, out.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDNAMES)
            for row in ex.map(_case, jobs, chunksize=1):
                w.writerow(row)
                fh.flush()
                if (row["case"] + 1) % 50 == 0:
                    print(f"  {name} case {row['case']}", flush=True)
    elapsed = time.perf_counter() - t0
    rows = list(csv.DictReader(l for l in out.open() if not l.startswith("#")))
    n_pass = sum(r["passed"] == "True" for r in rows)
    print(f"  {name} feasible {n_pass}/{len(rows)} ({n_pass / len(rows):.1%}) in {elapsed:.0f} s", flush=True)
    return {"n": len(rows), "feasible": n_pass, "rate": n_pass / len(rows), "seconds": elapsed}


def feasibility_map(commit: str) -> Path:
    import matplotlib.pyplot as plt

    path = OUT_DIR / "test_id.csv"
    rows = list(csv.DictReader(l for l in path.open() if not l.startswith("#")))
    J = np.array([float(r["J_L"]) for r in rows])
    Tr = np.array([float(r["T_r_max"]) for r in rows])
    ok = np.array([r["passed"] == "True" for r in rows])
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    ax.scatter(J[~ok], Tr[~ok], s=12, c="C3", alpha=0.7, label=f"infeasible ({(~ok).sum()})")
    ax.scatter(J[ok], Tr[ok], s=12, c="C0", alpha=0.7, label=f"feasible ({ok.sum()})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("J_L (kg·m²)")
    ax.set_ylabel("T_r_max (s)")
    ax.set_title("in-distribution test: oracle_feasible")
    ax.legend(frameon=False)
    fig.tight_layout()
    out = ROOT / "figures" / "oracle_feasible_test_id.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--splits", nargs="*", default=list(SPLIT_NAMES))
    args = ap.parse_args()
    os.environ["NUMBA_NUM_THREADS"] = "1"
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    seeds = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text())["splits"]["seeds"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"commit": commit, "splits": {}}
    t0 = time.perf_counter()
    for name in args.splits:
        summary["splits"][name] = tag_split(name, int(seeds[name]), args.workers, commit)
    if "test_id" in args.splits and (OUT_DIR / "test_id.csv").exists():
        fig = feasibility_map(commit)
        summary["feasibility_map"] = str(fig.relative_to(ROOT))
        print(f"map -> {fig.relative_to(ROOT)}")
    summary["elapsed_s"] = time.perf_counter() - t0
    (OUT_DIR / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    print("\nfeasible rates:")
    for name, s in summary["splits"].items():
        print(f"  {name:22s} {s['feasible']}/{s['n']} ({s['rate']:.1%})")


if __name__ == "__main__":
    main()
