"""B2 bin-count search for one corrected plant. Smallest candidate whose table all passes.

Uses the torque grid inside the reference search and the table build. Writes under
experiments/results/<name>/ and does not touch the earlier M3 files.

    GAINGEN_PLANT_CONFIG=configs/plant_sumitomo_final.yaml \
        python scripts/run_correction_b2.py --name sumitomo_final --workers 8
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = Path(sys.executable)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--specs", type=Path, default=ROOT / "configs" / "specs.yaml")
    args = ap.parse_args()
    if "GAINGEN_PLANT_CONFIG" not in os.environ:
        raise SystemExit("set GAINGEN_PLANT_CONFIG")
    out = ROOT / "experiments" / "results" / args.name
    out.mkdir(parents=True, exist_ok=True)
    os.environ["NUMBA_NUM_THREADS"] = "1"
    from gaingen.baselines.gain_table import build_table, load_gain_table_config
    from gaingen.baselines.oracle import load_oracle_config
    from gaingen.config import load_config
    from gaingen.rewards import load_reward_config
    from gaingen.specs import Specs, load_spec_config
    from gaingen.splits import load_split_config
    import numpy as np
    import yaml

    cfg = load_config()
    spec_cfg = load_spec_config(args.specs, cfg)
    g = load_gain_table_config()
    ocfg = load_oracle_config()
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    split = load_split_config()
    for n_bins in g.n_bins_candidates:
        csv_path = out / f"m3_b2_reference_search_bins{n_bins}.csv"
        yaml_path = out / f"m3_b2_reference_spec_bins{n_bins}.yaml"
        print(f"\n=== reference search n_bins={n_bins} ===", flush=True)
        proc = subprocess.run(
            [str(PY), str(ROOT / "scripts" / "m3_b2_reference_search.py"),
             "--n-bins", str(n_bins), "--workers", str(args.workers),
             "--out-csv", str(csv_path), "--out-yaml", str(yaml_path)],
            cwd=ROOT, env=os.environ.copy(),
        )
        if proc.returncode != 0:
            print(f"n_bins={n_bins} reference search failed", flush=True)
            continue
        ref = yaml.safe_load(yaml_path.read_text())["reference_spec"]
        reference = Specs(
            T_r_max=np.array([ref["T_r_max"]]), T_s_max=np.array([ref["T_s_max"]]),
            OS_max=np.array([ref["OS_max"]]), A=np.array([ref["A"]]),
            e_ss_max=np.array([spec_cfg.e_ss_fraction * ref["A"]]),
        )
        print(f"=== build table n_bins={n_bins} ===", flush=True)
        table, results = build_table(
            cfg, spec_cfg, rcfg, ocfg.m_cap, ocfg.budget, reference, n_bins,
            np.random.default_rng(0), split,
        )
        n_pass = sum(r.passed for r in results)
        print(f"table {n_pass}/{n_bins} bins passed", flush=True)
        table.save(out / f"m3_b2_table_bins{n_bins}.yaml", meta={
            "n_bins": n_bins, "n_pass": n_pass, "reference_spec": ref,
            "passed": [bool(r.passed) for r in results],
        })
        if n_pass == n_bins:
            (out / "m3_b2_chosen.yaml").write_text(yaml.safe_dump({
                "n_bins": n_bins, "reference_spec": ref, "n_pass": n_pass,
            }, sort_keys=False))
            print(f"chosen n_bins={n_bins}", flush=True)
            return
    raise SystemExit(f"no candidate in {g.n_bins_candidates} had every bin pass")


if __name__ == "__main__":
    main()
