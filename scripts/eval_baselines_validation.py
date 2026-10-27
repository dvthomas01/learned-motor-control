"""B1 (ZN) and B2 (10-bin table) success on the validation split. Not a tuning run."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from gaingen.baselines.gain_table import GainTable
from gaingen.config import load_config
from gaingen.env import DEFAULT_REWARDS_PATH, score_gains
from gaingen.rewards import load_reward_config
from gaingen.specs import Specs, load_spec_config

ROOT = Path(__file__).resolve().parents[1]
VAL_NPZ = ROOT / "experiments" / "splits" / "validation.npz"
VAL_TAGS = ROOT / "experiments" / "results" / "oracle_tags" / "validation.csv"
ZN_PATH = ROOT / "experiments" / "results" / "m3_margin_zn.yaml"
TABLE_PATH = ROOT / "experiments" / "results" / "m3_noleak_b2_table.yaml"
OUT_PATH = ROOT / "experiments" / "results" / "m4_val_baselines.yaml"


def load_validation():
    import csv

    data = np.load(VAL_NPZ)
    rows = sorted(
        csv.DictReader(l for l in VAL_TAGS.open() if not l.startswith("#")),
        key=lambda r: int(r["case"]),
    )
    n = len(data["J_L"])
    if len(rows) != n:
        raise RuntimeError(f"validation tags {len(rows)} != split {n}")
    specs = Specs(**{k: np.asarray(data[k]) for k in ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")})
    J_L = np.asarray(data["J_L"])
    feasible = np.array([str(r["passed"]) == "True" for r in rows])
    return specs, J_L, feasible


def table_from_noleak(path: Path) -> GainTable:
    raw = yaml.safe_load(path.read_text())
    bins = raw["bins"]
    edges = np.array([bins[0]["J_L_lo"]] + [b["J_L_hi"] for b in bins], dtype=float)
    gains = np.array([b["gains"] for b in bins], dtype=float)
    return GainTable(edges=edges, gains=gains)


def success(passed: np.ndarray, feasible: np.ndarray) -> dict:
    return {
        "success_all": float(passed.mean()),
        "n_pass_all": int(passed.sum()),
        "n": int(len(passed)),
        "success_feasible": float(passed[feasible].mean()),
        "n_pass_feasible": int(passed[feasible].sum()),
        "n_feasible": int(feasible.sum()),
    }


def main() -> None:
    cfg = load_config()
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(DEFAULT_REWARDS_PATH, spec_cfg)
    specs, J_L, feasible = load_validation()
    n = len(J_L)

    zn = yaml.safe_load(ZN_PATH.read_text())["gains"]
    zn_gains = np.tile(np.array([[zn["K_p"], zn["K_i"], zn["K_d"]]], dtype=float), (n, 1))
    _, _, _, _, _, zn_passed, _ = score_gains(cfg, rcfg, specs, J_L, zn_gains)

    table = table_from_noleak(TABLE_PATH)
    b2_gains = table.lookup(J_L)
    _, _, _, _, _, b2_passed, _ = score_gains(cfg, rcfg, specs, J_L, b2_gains)

    out = {
        "split": "validation",
        "B1_ZN": {"source": str(ZN_PATH.relative_to(ROOT)), **success(np.asarray(zn_passed, dtype=bool), feasible)},
        "B2_table": {"source": str(TABLE_PATH.relative_to(ROOT)), **success(np.asarray(b2_passed, dtype=bool), feasible)},
    }
    OUT_PATH.write_text(yaml.safe_dump(out, sort_keys=False))
    print(yaml.safe_dump(out, sort_keys=False))


if __name__ == "__main__":
    main()
