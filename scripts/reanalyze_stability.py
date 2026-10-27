"""Recompute the two-part stability check on saved oracle gains. Does not modify split npz files."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from gaingen.config import load_config
from gaingen.env import score_gains
from gaingen.rewards import load_reward_config
from gaingen.specs import Specs, load_spec_config
from gaingen.stability import closed_loop_radii, is_stable

ROOT = Path(__file__).resolve().parents[1]
TAGS = ROOT / "experiments" / "results" / "oracle_tags"
MARGIN = ROOT / "experiments" / "results" / "m3_margin_oracle.csv"
SPLIT_NAMES = (
    "validation", "test_id", "heldout_interior",
    "extrapolation_lo", "extrapolation_hi", "heldout_specs",
)


def _rows(path: Path) -> list[dict]:
    return list(csv.DictReader(l for l in path.open() if not l.startswith("#")))


def _gains(row: dict) -> np.ndarray:
    return np.array([[float(row["K_p"]), float(row["K_i"]), float(row["K_d"])]])


def _spec_ok(row: dict) -> bool:
    if row["diverged"] == "True" or row["unsettled"] == "True":
        return False
    return all(float(row[k]) >= 0.0 for k in
               ("margin_rise", "margin_settle", "margin_overshoot", "margin_ss"))


def reanalyze_tags(cfg) -> list[dict]:
    flips = []
    for name in SPLIT_NAMES:
        rows = _rows(TAGS / f"{name}.csv")
        J = np.array([float(r["J_L"]) for r in rows])
        g = np.array([[float(r["K_p"]), float(r["K_i"]), float(r["K_d"])] for r in rows])
        rad = closed_loop_radii(cfg, J, g)
        new_stable = is_stable(rad, cfg)
        for i, r in enumerate(rows):
            old_stable = r["stable"] == "True"
            old_passed = r["passed"] == "True"
            spec_ok = _spec_ok(r)
            new_passed = bool(spec_ok and new_stable[i])
            if new_stable[i] != old_stable or new_passed != old_passed:
                flips.append({
                    "source": name, "case": int(r["case"]),
                    "old_stable": old_stable, "new_stable": bool(new_stable[i]),
                    "old_passed": old_passed, "new_passed": new_passed,
                    "spec_ok": spec_ok, "J_L": float(r["J_L"]),
                    "K_p": float(r["K_p"]), "K_i": float(r["K_i"]), "K_d": float(r["K_d"]),
                    "R_pd": float(rad.pd[i]), "R_full": float(rad.full[i]),
                })
    return flips


def reanalyze_margin(cfg, spec_cfg, rcfg) -> list[dict]:
    flips = []
    rows = _rows(MARGIN)
    for r in rows:
        s = Specs(**{k: np.array([float(r[k])]) for k in
                     ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")})
        J = np.array([float(r["J_L"])])
        g = _gains(r)
        _, _, stable, _, _, passed, _ = score_gains(cfg, rcfg, s, J, g)
        old_stable = r["stable"] == "True"
        old_passed = r["passed"] == "True"
        if bool(stable[0]) != old_stable or bool(passed[0]) != old_passed:
            rad = closed_loop_radii(cfg, J, g)
            flips.append({
                "source": "m3_margin_oracle", "case": int(r["case"]),
                "old_stable": old_stable, "new_stable": bool(stable[0]),
                "old_passed": old_passed, "new_passed": bool(passed[0]),
                "J_L": float(r["J_L"]),
                "K_p": float(r["K_p"]), "K_i": float(r["K_i"]), "K_d": float(r["K_d"]),
                "R_pd": float(rad.pd[0]), "R_full": float(rad.full[0]),
            })
    return flips


def main() -> None:
    cfg = load_config()
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    tag_flips = reanalyze_tags(cfg)
    margin_flips = reanalyze_margin(cfg, spec_cfg, rcfg)
    out = TAGS / "stability_flips.csv"
    fields = sorted({k for f in tag_flips for k in f})
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(tag_flips)
    print(f"tag flips: {len(tag_flips)} -> {out.relative_to(ROOT)}")
    n_pass = sum(f["old_passed"] != f["new_passed"] for f in tag_flips)
    print(f"  of which passed-tag changes: {n_pass}")
    print(f"200-case flips: {len(margin_flips)}")
    for f in margin_flips:
        print(f)
    if not tag_flips and not margin_flips:
        print("no flips; keep the tags")


if __name__ == "__main__":
    main()
