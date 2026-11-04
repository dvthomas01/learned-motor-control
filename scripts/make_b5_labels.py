"""Oracle labels for B5: 20k new training-region cases. No validation or test cases."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from tag_oracle_feasible import FIELDNAMES, _case, _done_indices

from gaingen.config import load_config
from gaingen.env import load_torque_params, sample_tau_ext
from gaingen.runmeta import git_commit
from gaingen.specs import load_spec_config
from gaingen.splits import load_split_config, sample_train_loads, sample_train_specs
from gaingen.train import load_train_config

DEFAULT_B5 = ROOT / "configs" / "train_b5.yaml"
DEFAULT_SPECS = ROOT / "configs" / "specs.yaml"


def jobs(n: int, seed: int, specs_path: Path = DEFAULT_SPECS) -> list[tuple]:
    """Training-region cases. Torque is appended only when the plant holds a load."""
    cfg = load_config()
    spec_cfg = load_spec_config(specs_path, cfg)
    split = load_split_config()
    rng = np.random.default_rng(seed)
    J_L = sample_train_loads(n, cfg, split, rng)
    specs = sample_train_specs(n, spec_cfg, split, rng)
    tau = sample_tau_ext(n, cfg, rng) if load_torque_params(cfg) is not None else None
    case_seeds = np.random.SeedSequence(seed).generate_state(n)
    keys = ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")
    rows = []
    for i in range(n):
        item = (
            i,
            {k: float(getattr(specs, k)[i]) for k in keys},
            float(J_L[i]),
            int(case_seeds[i] % 2**31) or 1,
        )
        if tau is not None:
            item = item + (float(tau[i]), str(specs_path))
        rows.append(item)
    return rows


def _write(path: Path, commit: str, updates: dict[int, dict], fields: tuple[str, ...]) -> None:
    rows = {}
    if path.exists():
        rows = {
            int(r["case"]): r
            for r in csv.DictReader(l for l in path.open() if not l.startswith("#"))
        }
    rows.update(updates)
    ordered = [rows[i] for i in sorted(rows)]
    with path.open("w", newline="") as fh:
        fh.write(f"# commit {commit}, split b5_train, oracle labels\n")
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in ordered:
            writer.writerow({k: row[k] for k in fields})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=DEFAULT_B5)
    ap.add_argument("--specs", type=Path, default=DEFAULT_SPECS)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    os.environ["NUMBA_NUM_THREADS"] = "1"
    commit = git_commit(allow_dirty=args.allow_dirty, cwd=ROOT)
    b5 = load_train_config(args.config)
    n = int(b5["n_labels"])
    seed = int(b5["label_seed"])
    workers = int(args.workers or b5["workers"])
    out = ROOT / b5["labels_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    all_jobs = jobs(n, seed, args.specs)
    fields = FIELDNAMES + (("tau_ext",) if all_jobs and len(all_jobs[0]) > 4 else ())
    done = _done_indices(out)
    todo = [j for j in all_jobs if j[0] not in done]
    print(f"B5 labels: {len(done)} done, {len(todo)} remaining, workers {workers}", flush=True)
    t0 = time.perf_counter()
    updates = {}
    if todo:
        with ProcessPoolExecutor(workers) as ex:
            for n_done, row in enumerate(ex.map(_case, todo, chunksize=1), start=1):
                updates[int(row["case"])] = row
                if n_done % 50 == 0:
                    _write(out, commit, updates, fields)
                    updates = {}
                    print(f"  label {row['case']}", flush=True)
        if updates:
            _write(out, commit, updates, fields)
    rows = list(csv.DictReader(l for l in out.open() if not l.startswith("#")))
    n_pass = sum(str(r["passed"]) == "True" for r in rows)
    n_evals = sum(int(r["n_evals"]) for r in rows)
    elapsed = time.perf_counter() - t0
    summary = {
        "commit": commit, "n": len(rows), "feasible": n_pass, "n_evals": n_evals,
        "label_seed": seed, "seconds": elapsed,
    }
    (out.parent / "labels_summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    print(f"B5 labels {n_pass}/{len(rows)} feasible, {n_evals} oracle evals, {elapsed/3600:.2f} h")


if __name__ == "__main__":
    main()
