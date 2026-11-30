"""B1 backlash resolution: does pass/fail depend on the RK4 substep count?

Declared 2026-11-29 (Dami), before running. The main simulator scores the same
cases at 10, 20, and 40 substeps per control period. A flip is a case whose
pass/fail at S substeps differs from its pass/fail at 40.

Case sets (validation split only; no test, held-out, or B4 cases):
  xcheck   the xcheck worker's 500 cases (make_cases(500, CASE_SEED)), backlash as drawn
  wide     200 more cases (seed CASE_SEED + 7) with backlash uniform on [2, 4] arcmin
  part_a   all 700 schedules again with backlash fixed at 1 arcmin, Part A's setting

Rule: if the 10-versus-40 flip rate exceeds 0.5% in any backlash bin inside
Part B's ranges ([0, 2] training, [2, 4] test_dynamics), Part B's substep
default rises to the smallest of 20 and 40 under 0.5% in every bin. The 1
arcmin rate is reported for Part A's limitations only and decides nothing.

Writes experiments/results/part_b/b1_substeps/substeps.yaml. Refuses a dirty tree.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gaingen.runmeta import git_commit  # noqa: E402
from tests.part_b import independent_sim_b as ind  # noqa: E402
from tests.part_b.test_independent_b import _main_outcomes  # noqa: E402

SUBSTEPS = (10, 20, 40)
REFERENCE = 40
FLIP_LIMIT = 0.005
N_XCHECK = 500
N_WIDE = 200
WIDE_SEED_OFFSET = 7
WIDE_ARCMIN = (2.0, 4.0)
PART_A_ARCMIN = 1.0
NOMINAL_ARCMIN = 1.0                     # lost_motion_arcmin in plant_sumitomo_final.yaml
BINS = ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0))   # arcmin; the last bin includes 4.0
OUT = ROOT / "experiments" / "results" / "part_b" / "b1_substeps" / "substeps.yaml"


def _context():
    """Plant, reward, and disturbance configs, the same ones xcheck scores against."""
    from gaingen.adaptive.disturbances import load_disturbance_config
    from gaingen.config import load_config
    from gaingen.rewards import load_reward_config
    from gaingen.specs import load_spec_config

    cfg = load_config(ROOT / "configs" / "plant_sumitomo_final.yaml")
    spec_cfg = load_spec_config(ROOT / "configs" / "specs_sumitomo_final.yaml", cfg)
    reward_cfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    dcfg = load_disturbance_config(str(ROOT / "configs" / "part_b" / "adaptive.yaml"))
    return cfg, reward_cfg, dcfg


def _nominal_draw(cfg) -> dict:
    """A draw that reproduces the nominal plant, so backlash can be set on it."""
    return {
        "tau_c_factor": 1.0, "zeta_s": float(cfg.zeta_s), "k_s_factor": 1.0,
        "backlash_arcmin": NOMINAL_ARCMIN, "current_bw_factor": 1.0,
    }


def _with_backlash(cases, arcmin, cfg):
    draws = []
    for d, a in zip(cases.draws, arcmin):
        base = dict(d) if d is not None else _nominal_draw(cfg)
        base["backlash_arcmin"] = float(a)
        draws.append(base)
    return replace(cases, draws=draws)


def _backlash_of(cases) -> np.ndarray:
    return np.array([NOMINAL_ARCMIN if d is None else float(d["backlash_arcmin"]) for d in cases.draws])


def _score(cases, ctx, substeps):
    cfg, reward_cfg, dcfg = ctx
    cfg_s = replace(cfg, sim=replace(cfg.sim, substeps=substeps))
    t0 = time.perf_counter()
    _, _, passed, _ = _main_outcomes(cases, (cfg_s, reward_cfg, dcfg))
    return passed, (time.perf_counter() - t0) / len(passed)


def _bin_table(arcmin, passed):
    rows = []
    for lo, hi in BINS:
        mask = (arcmin >= lo) & ((arcmin < hi) if hi < BINS[-1][1] else (arcmin <= hi))
        row = {"arcmin": [lo, hi], "n": int(mask.sum())}
        for s in SUBSTEPS:
            if s == REFERENCE:
                continue
            flips = passed[s][mask] != passed[REFERENCE][mask]
            row[f"flips_{s}_vs_{REFERENCE}"] = int(flips.sum())
            row[f"rate_{s}_vs_{REFERENCE}"] = float(flips.mean()) if mask.any() else None
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    commit = git_commit(allow_dirty=args.allow_dirty, cwd=ROOT)
    if OUT.exists():
        raise FileExistsError(f"{OUT} exists; results are never overwritten")
    ctx = _context()
    cfg = ctx[0]

    xcheck = ind.make_cases(N_XCHECK, ind.CASE_SEED)
    wide = ind.make_cases(N_WIDE, ind.CASE_SEED + WIDE_SEED_OFFSET)
    rng = np.random.default_rng(ind.CASE_SEED + WIDE_SEED_OFFSET)
    wide = _with_backlash(wide, rng.uniform(*WIDE_ARCMIN, size=N_WIDE), cfg)
    sets = {"xcheck": xcheck, "wide": wide}
    passed_by_set, arcmin_by_set, timing = {}, {}, {s: [] for s in SUBSTEPS}
    for name in ("xcheck", "wide"):
        cases = sets[name]
        arcmin_by_set[name] = _backlash_of(cases)
        passed_by_set[name] = {}
        for s in SUBSTEPS:
            passed_by_set[name][s], per = _score(cases, ctx, s)
            timing[s].append(per)
            print(f"{name} substeps {s}: pass {passed_by_set[name][s].mean():.3f}, {per * 1e3:.1f} ms/episode", flush=True)
    part_a = {}
    for name in ("xcheck", "wide"):
        cases = _with_backlash(sets[name], np.full(len(sets[name].J_L), PART_A_ARCMIN), cfg)
        part_a[name] = {s: _score(cases, ctx, s)[0] for s in SUBSTEPS}
    pa_passed = {s: np.concatenate([part_a["xcheck"][s], part_a["wide"][s]]) for s in SUBSTEPS}

    arcmin = np.concatenate([arcmin_by_set["xcheck"], arcmin_by_set["wide"]])
    passed = {s: np.concatenate([passed_by_set["xcheck"][s], passed_by_set["wide"][s]]) for s in SUBSTEPS}
    table = _bin_table(arcmin, passed)
    over = [s for s in SUBSTEPS if s != REFERENCE
            and any(r[f"rate_{s}_vs_{REFERENCE}"] is not None and r[f"rate_{s}_vs_{REFERENCE}"] > FLIP_LIMIT
                    for r in table)]
    default_ok = 10 not in over
    choice = 10 if default_ok else next((s for s in (20, 40) if s not in over), 40)
    result = {
        "commit": commit,
        "script": "scripts/part_b/b1_substeps.py",
        "plant": "configs/plant_sumitomo_final.yaml",
        "cases": {"xcheck": N_XCHECK, "wide": N_WIDE, "seed": ind.CASE_SEED, "wide_seed_offset": WIDE_SEED_OFFSET},
        "flip_limit": FLIP_LIMIT,
        "by_backlash_bin": table,
        "overall": {
            f"rate_{s}_vs_{REFERENCE}": float(np.mean(passed[s] != passed[REFERENCE]))
            for s in SUBSTEPS if s != REFERENCE
        },
        "pass_rate": {int(s): float(passed[s].mean()) for s in SUBSTEPS},
        "part_a_1_arcmin": {
            "n": int(len(pa_passed[REFERENCE])),
            **{f"rate_{s}_vs_{REFERENCE}": float(np.mean(pa_passed[s] != pa_passed[REFERENCE]))
               for s in SUBSTEPS if s != REFERENCE},
        },
        "seconds_per_episode": {int(s): float(np.mean(timing[s])) for s in SUBSTEPS},
        "decision": {"part_b_substeps": int(choice), "raise_needed": not default_ok},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(yaml.safe_dump(result, sort_keys=False))
    print(yaml.safe_dump(result["by_backlash_bin"], sort_keys=False))
    print("decision:", result["decision"], "->", OUT, flush=True)


if __name__ == "__main__":
    main()
