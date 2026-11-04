"""Write the approved evaluation splits. Does not tag oracle_feasible.

    python scripts/generate_splits.py [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from gaingen.config import load_config
from gaingen.splits import DEFAULT_SPLITS_DIR, load_split_config, write_splits
from gaingen.specs import load_spec_config

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    ap.add_argument("--specs", type=Path, default=ROOT / "configs" / "specs.yaml")
    args = ap.parse_args()
    cfg = load_config()
    spec_cfg = load_spec_config(args.specs, cfg)
    split = load_split_config()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    data = write_splits(args.out_dir, cfg, spec_cfg, split)
    print(f"commit {commit} -> {args.out_dir}")
    for name, arr in data.items():
        print(f"  {name:22s} n={len(arr['J_L'])}  J_L [{arr['J_L'].min():.4g}, {arr['J_L'].max():.4g}]")


if __name__ == "__main__":
    main()
