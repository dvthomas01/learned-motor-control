"""List oracle misses on validation, then retag infeasible cases with the large budget.

Tagging and evaluation use the same simulate / metrics / closed_loop_radii /
is_stable / passes path (see tests/test_oracle.py::test_evaluate_pass_matches_score_gains).
Misses are therefore a CMA-budget issue. This script does not change plant,
spec, reward, or stability defaults. It does not warm-start from learned gains.

    python scripts/audit_oracle_misses.py --config current --phase list
    python scripts/audit_oracle_misses.py --config current --phase retag --workers 8 --allow-dirty
    python scripts/audit_oracle_misses.py --config current --phase report
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from gaingen.baselines.gain_table import GainTable
from gaingen.baselines.oracle import (
    X0_LIMIT,
    load_oracle_config,
    rule_action,
)
from gaingen.checkpoints import load_manifest, verify_and_path
from gaingen.config import load_config
from gaingen.controller import gains_from_normalized, normalized_from_gains
from gaingen.env import DEFAULT_REWARDS_PATH, normalize_context, score_gains
from gaingen.rewards import load_reward_config
from gaingen.runmeta import git_commit
from gaingen.specs import Specs, load_spec_config

FIELDNAMES = (
    "case", "J_L", "T_r_max", "T_s_max", "OS_max", "A", "e_ss_max",
    "passed", "objective", "radius", "stable",
    "a_K_p", "K_p", "a_K_i", "K_i", "a_K_d", "K_d",
    "t_r", "t_s", "overshoot", "e_ss", "diverged", "unsettled",
    "margin_rise", "margin_settle", "margin_overshoot", "margin_ss",
    "restart_objectives", "restarts_passed", "n_evals",
)

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Study:
    name: str
    plant: Path
    splits: Path
    tags: Path
    zn: Path
    table: Path
    m4: Path
    out: Path


STUDIES = {
    "current": Study(
        name="current",
        plant=ROOT / "configs" / "plant.yaml",
        splits=ROOT / "experiments" / "splits",
        tags=ROOT / "experiments" / "results" / "oracle_tags",
        zn=ROOT / "experiments" / "results" / "m3_margin_zn.yaml",
        table=ROOT / "experiments" / "results" / "m3_noleak_b2_table.yaml",
        m4=ROOT / "experiments" / "results" / "m4_3m",
        out=ROOT / "experiments" / "results" / "oracle_audit",
    ),
    "sumitomo": Study(
        name="sumitomo",
        plant=ROOT / "configs" / "plant_sumitomo_ecy.yaml",
        splits=ROOT / "experiments" / "splits" / "sumitomo",
        tags=ROOT / "experiments" / "results" / "sumitomo" / "oracle_tags",
        zn=ROOT / "experiments" / "results" / "sumitomo" / "m3_zn.yaml",
        table=ROOT / "experiments" / "results" / "sumitomo" / "m3_b2_table.yaml",
        m4=ROOT / "experiments" / "results" / "m4_sumitomo",
        out=ROOT / "experiments" / "results" / "sumitomo" / "oracle_audit",
    ),
}


def _table(path: Path) -> GainTable:
    raw = yaml.safe_load(path.read_text())
    bins = raw["bins"]
    edges = np.array([bins[0]["J_L_lo"]] + [b["J_L_hi"] for b in bins], dtype=float)
    gains = np.array([b["gains"] for b in bins], dtype=float)
    return GainTable(edges=edges, gains=gains)


def _zn_gains(path: Path) -> np.ndarray:
    g = yaml.safe_load(path.read_text())["gains"]
    return np.array([g["K_p"], g["K_i"], g["K_d"]], dtype=float)


def _tag_rows(path: Path) -> list[dict]:
    return sorted(
        csv.DictReader(l for l in path.open() if not l.startswith("#")),
        key=lambda r: int(r["case"]),
    )


def _load_split(study: Study, cfg, spec_cfg):
    data = np.load(study.splits / "validation.npz")
    rows = _tag_rows(study.tags / "validation.csv")
    n = len(data["J_L"])
    if len(rows) != n:
        raise RuntimeError(f"{study.name}: tags {len(rows)} != split {n}")
    specs = Specs(**{k: np.asarray(data[k]) for k in ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")})
    J_L = np.asarray(data["J_L"])
    obs = normalize_context(specs, J_L, spec_cfg, cfg)
    feasible = np.array([str(r["passed"]) == "True" for r in rows])
    return specs, J_L, obs, feasible, rows


def _best_checkpoints(study: Study) -> list[tuple[str, int, Path]]:
    manifest = study.m4 / "MANIFEST.csv"
    out = []
    if manifest.is_file():
        for row in load_manifest(manifest):
            if row["kind"] != "best":
                continue
            out.append((row["variant"], int(row["seed"]), verify_and_path(row, ROOT)))
        return out
    for variant in ("pass_fail", "graded"):
        for seed in range(5):
            z = study.m4 / variant / f"seed{seed}" / "best.zip"
            if not z.is_file():
                raise FileNotFoundError(z)
            out.append((variant, seed, z))
    return out


def _score(cfg, rcfg, specs, J_L, gains) -> np.ndarray:
    _, _, _, _, _, passed, _ = score_gains(cfg, rcfg, specs, J_L, gains)
    return np.asarray(passed, dtype=bool)


def _method_passes(study: Study, cfg, spec_cfg, rcfg, specs, J_L, obs) -> dict[str, np.ndarray]:
    from stable_baselines3 import PPO

    n = len(J_L)
    zn = np.tile(_zn_gains(study.zn), (n, 1))
    b2 = _table(study.table).lookup(J_L)
    out = {
        "B1": _score(cfg, rcfg, specs, J_L, zn),
        "B2": _score(cfg, rcfg, specs, J_L, b2),
    }
    for variant, seed, path in _best_checkpoints(study):
        model = PPO.load(str(path), device="cpu")
        actions, _ = model.policy.predict(obs, deterministic=True)
        gains = gains_from_normalized(np.asarray(actions, dtype=np.float64), cfg.gain_ranges)
        out[f"{variant}/seed{seed}"] = _score(cfg, rcfg, specs, J_L, gains)
        del model
    return out


def _identity_check(cfg, rcfg, specs, J_L, rows) -> dict:
    """Re-score tagged oracle gains with score_gains; compare to the tag passed flag."""
    gains = np.array([[float(r["K_p"]), float(r["K_i"]), float(r["K_d"])] for r in rows])
    m, rad, stable, _, _, passed, _ = score_gains(cfg, rcfg, specs, J_L, gains)
    tag_passed = np.array([str(r["passed"]) == "True" for r in rows])
    tag_stable = np.array([str(r["stable"]) == "True" for r in rows])
    eval_passed = np.asarray(passed, dtype=bool)
    eval_stable = np.asarray(stable, dtype=bool)
    n_pass_mismatch = int((tag_passed != eval_passed).sum())
    n_stable_mismatch = int((tag_stable != eval_stable).sum())
    obj_pass = np.array([float(r["objective"]) >= 1.0 for r in rows])
    return {
        "n": len(rows),
        "tag_passed_vs_score_gains_mismatches": n_pass_mismatch,
        "tag_stable_vs_is_stable_mismatches": n_stable_mismatch,
        "tag_passed_vs_objective_ge_1_mismatches": int((tag_passed != obj_pass).sum()),
        "functions": {
            "tag_tune_passed": "oracle.tune -> evaluate -> objective >= 1 after is_stable replacement",
            "tag_stable": "stability.closed_loop_radii + stability.is_stable on oracle gains",
            "eval_passed": "env.score_gains -> rewards.passes(..., stable=is_stable(closed_loop_radii(...)))",
        },
        "same_stability_function": n_stable_mismatch == 0,
        "same_pass_check": n_pass_mismatch == 0,
        "n_eval_pass_on_oracle_gains": int(eval_passed.sum()),
        "n_tag_pass": int(tag_passed.sum()),
        "mean_abs_radius_diff": float(np.mean(np.abs(rad.full - np.array([float(r["radius"]) for r in rows])))),
        "n_diverged_on_oracle_gains": int(np.asarray(m.diverged).sum()),
    }


def phase_list(study: Study) -> dict:
    cfg = load_config(study.plant)
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(DEFAULT_REWARDS_PATH, spec_cfg)
    specs, J_L, obs, feasible, rows = _load_split(study, cfg, spec_cfg)
    identity = _identity_check(cfg, rcfg, specs, J_L, rows)
    methods = _method_passes(study, cfg, spec_cfg, rcfg, specs, J_L, obs)
    any_pass = np.zeros(len(J_L), dtype=bool)
    for p in methods.values():
        any_pass |= p
    miss = any_pass & ~feasible
    study.out.mkdir(parents=True, exist_ok=True)
    miss_path = study.out / "misses_before.csv"
    method_names = list(methods)
    with miss_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["case", "J_L", "T_r_max", "T_s_max", "OS_max", "A", *method_names])
        w.writeheader()
        for i in np.flatnonzero(miss):
            rec = {
                "case": int(i),
                "J_L": float(J_L[i]),
                "T_r_max": float(specs.T_r_max[i]),
                "T_s_max": float(specs.T_s_max[i]),
                "OS_max": float(specs.OS_max[i]),
                "A": float(specs.A[i]),
            }
            rec.update({k: int(methods[k][i]) for k in method_names})
            w.writerow(rec)
    np.savez(
        study.out / "method_passes_before.npz",
        feasible=feasible,
        **{k.replace("/", "_"): v for k, v in methods.items()},
    )
    per_method = {
        k: {
            "n_pass_all": int(v.sum()),
            "n_pass_feasible": int(v[feasible].sum()),
            "n_pass_infeasible": int(v[~feasible].sum()),
            "n_feasible": int(feasible.sum()),
        }
        for k, v in methods.items()
    }
    summary = {
        "config": study.name,
        "n": int(len(J_L)),
        "n_feasible": int(feasible.sum()),
        "n_infeasible": int((~feasible).sum()),
        "n_any_method_pass_on_infeasible": int(miss.sum()),
        "miss_cases": [int(i) for i in np.flatnonzero(miss)],
        "identity": identity,
        "per_method": per_method,
        "miss_csv": str(miss_path.relative_to(ROOT)),
    }
    (study.out / "misses_before.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    print(yaml.safe_dump(summary, sort_keys=False), flush=True)
    return summary


def _extra_starts(cfg, spec_cfg, J_L: float, T_r_max: float, zn: np.ndarray, b2: np.ndarray) -> np.ndarray:
    bw = float(np.clip(spec_cfg.rise_coeff / T_r_max, cfg.gain_rule.bandwidth_min, cfg.gain_rule.bandwidth_max))
    rule = rule_action(cfg, J_L, bw)
    zn_a = np.clip(normalized_from_gains(zn[None], cfg.gain_ranges)[0], -X0_LIMIT, X0_LIMIT)
    b2_a = np.clip(normalized_from_gains(b2[None], cfg.gain_ranges)[0], -X0_LIMIT, X0_LIMIT)
    return np.stack([zn_a, b2_a, rule])


def _retag_case(args):
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    i, spec_row, J_L, seed, extra, plant_path, m_cap, popsize, max_gen, restarts, sigma0 = args
    from gaingen.baselines.oracle import OracleBudget, margins, tune
    from gaingen.config import load_config
    from gaingen.rewards import load_reward_config
    from gaingen.specs import Specs, load_spec_config
    from gaingen.stability import closed_loop_radii, is_stable

    cfg = load_config(plant_path)
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    s = Specs(**{k: np.array([v]) for k, v in spec_row.items()})
    budget = OracleBudget(popsize=popsize, max_generations=max_gen, restarts=restarts, sigma0=sigma0)
    extra_a = np.clip(np.asarray(extra, dtype=float), -X0_LIMIT, X0_LIMIT)
    from gaingen.baselines.oracle import evaluate
    from gaingen.controller import gains_from_normalized

    def _pack(action, obj, m, rad, n_evals, restart_obj):
        g = gains_from_normalized(np.asarray(action)[None], cfg.gain_ranges)[0]
        mg = margins(m, s, rcfg)[0]
        return {
            "case": i, "J_L": J_L, **spec_row,
            "passed": bool(obj >= 1.0), "objective": float(obj),
            "radius": float(np.asarray(rad.full).reshape(-1)[0]),
            "stable": bool(is_stable(rad, cfg).reshape(-1)[0]),
            "a_K_p": float(action[0]), "K_p": float(g[0]),
            "a_K_i": float(action[1]), "K_i": float(g[1]),
            "a_K_d": float(action[2]), "K_d": float(g[2]),
            "t_r": float(m.t_r[0]), "t_s": float(m.t_s[0]),
            "overshoot": float(m.overshoot[0]), "e_ss": float(m.e_ss[0]),
            "diverged": bool(m.diverged[0]), "unsettled": bool(m.unsettled[0]),
            "margin_rise": float(mg[0]), "margin_settle": float(mg[1]),
            "margin_overshoot": float(mg[2]), "margin_ss": float(mg[3]),
            "restart_objectives": ";".join(f"{o:.6g}" for o in restart_obj),
            "restarts_passed": ";".join(str(int(o >= 1.0)) for o in restart_obj),
            "n_evals": int(n_evals),
        }

    # Score B1 / B2 / rule exactly. If any pass, the case is feasible; skip CMA.
    from gaingen.stability import ClosedLoopRadii
    obj_e, m_e, rad_e = evaluate(extra_a, s, np.array([J_L]), cfg, rcfg, m_cap)
    per = obj_e.min(axis=1)
    k = int(np.argmax(per))
    if per[k] >= 1.0:
        m_k = type(m_e)(**{key: np.asarray(val)[k:k + 1] for key, val in vars(m_e).items()})
        rad_k = ClosedLoopRadii(
            np.asarray(rad_e.pd).reshape(-1)[k:k + 1],
            np.asarray(rad_e.full).reshape(-1)[k:k + 1],
        )
        return _pack(extra_a[k], float(per[k]), m_k, rad_k, len(extra_a), tuple(float(x) for x in per))

    res = tune(
        s, np.array([J_L]), cfg, spec_cfg, rcfg, m_cap, budget,
        np.random.default_rng(seed), extra_starts=extra_a, stop_at_pass=True,
    )
    rad = closed_loop_radii(cfg, np.array([J_L]), res.gains[None])
    return _pack(res.action, res.objective, res.metrics, rad, res.n_evals + len(extra_a), res.restart_objectives)


def _jobs_for_split(study: Study, seed: int) -> list[tuple]:
    data = np.load(study.splits / "validation.npz")
    n = len(data["J_L"])
    keys = ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")
    seeds = np.random.SeedSequence(seed).generate_state(n)
    return [
        (i, {k: float(data[k][i]) for k in keys}, float(data["J_L"][i]), int(seeds[i] % 2**31) or 1)
        for i in range(n)
    ]


def _rewrite_tags(path: Path, commit: str, updates: dict[int, dict]) -> None:
    rows = {int(r["case"]): r for r in csv.DictReader(l for l in path.open() if not l.startswith("#"))}
    rows.update(updates)
    ordered = [rows[i] for i in sorted(rows)]
    with path.open("w", newline="") as fh:
        fh.write(f"# commit {commit}, split validation, oracle_feasible retag (large budget + B1/B2/rule warmstarts)\n")
        w = csv.DictWriter(fh, fieldnames=list(FIELDNAMES))
        w.writeheader()
        for r in ordered:
            w.writerow({k: r[k] for k in FIELDNAMES})


def phase_retag(study: Study, workers: int, commit: str) -> dict:

    cfg = load_config(study.plant)
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    ocfg = load_oracle_config()
    rows = _tag_rows(study.tags / "validation.csv")
    infeas = [int(r["case"]) for r in rows if str(r["passed"]) != "True"]
    src = study.tags / "validation.csv"
    backup = study.tags / "validation.csv.before_audit"
    if not backup.exists():
        shutil.copy2(src, backup)
    seeds = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text())["splits"]["seeds"]
    os.environ["GAINGEN_SPLITS_DIR"] = str(study.splits)
    os.environ["GAINGEN_ORACLE_TAGS_DIR"] = str(study.tags)
    jobs_all = _jobs_for_split(study, int(seeds["validation"]))
    zn = _zn_gains(study.zn)
    table = _table(study.table)
    b = ocfg.validation_budget
    packed = []
    for i, spec_row, J_L, seed in jobs_all:
        if i not in infeas:
            continue
        extra = _extra_starts(cfg, spec_cfg, float(J_L), float(spec_row["T_r_max"]), zn, table.lookup(np.array([J_L]))[0])
        packed.append((
            i, spec_row, float(J_L), int(seed), extra.tolist(), str(study.plant),
            float(ocfg.m_cap), int(b.popsize), int(b.max_generations), int(b.restarts), float(b.sigma0),
        ))
    print(
        f"{study.name}: retag {len(packed)} infeasible with pop={b.popsize} "
        f"gen={b.max_generations} restarts={b.restarts}+3 warmstarts, workers={workers}",
        flush=True,
    )
    t0 = time.perf_counter()
    updates: dict[int, dict] = {}
    done_path = study.out / "retag_partial.csv"
    study.out.mkdir(parents=True, exist_ok=True)
    already = set()
    if done_path.exists():
        already = {int(r["case"]) for r in csv.DictReader(done_path.open())}
        packed = [p for p in packed if p[0] not in already]
        print(f"  resume: {len(already)} done, {len(packed)} remaining", flush=True)
    write_header = not done_path.exists()
    with done_path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(FIELDNAMES))
        if write_header:
            w.writeheader()
        if packed:
            with ProcessPoolExecutor(workers) as ex:
                for n_done, row in enumerate(ex.map(_retag_case, packed, chunksize=1), start=1):
                    updates[int(row["case"])] = row
                    w.writerow({k: row[k] for k in FIELDNAMES})
                    fh.flush()
                    if n_done % 10 == 0 or n_done == len(packed):
                        print(f"  {study.name} retag {n_done}/{len(packed)} case {row['case']}", flush=True)
    if already:
        for r in csv.DictReader(done_path.open()):
            updates.setdefault(int(r["case"]), r)
    _rewrite_tags(src, commit, updates)
    flipped = []
    still = []
    old = {int(r["case"]): r for r in csv.DictReader(l for l in backup.open() if not l.startswith("#"))}
    new_rows = _tag_rows(src)
    for r in new_rows:
        i = int(r["case"])
        if str(old[i]["passed"]) == "True":
            continue
        if str(r["passed"]) == "True":
            flipped.append(i)
        else:
            still.append(i)
    elapsed = time.perf_counter() - t0
    summary = {
        "config": study.name,
        "commit": commit,
        "n_infeasible_before": len(infeas),
        "n_flipped_to_feasible": len(flipped),
        "n_still_infeasible": len(still),
        "flipped_cases": flipped,
        "budget": {
            "popsize": b.popsize,
            "max_generations": b.max_generations,
            "restarts": b.restarts,
            "extra_warmstarts": ["B1", "B2", "rigid_body_rule"],
            "not_used": "learned policy outputs",
        },
        "seconds": elapsed,
        "n_feasible_after": sum(str(r["passed"]) == "True" for r in new_rows),
        "n": len(new_rows),
    }
    study.out.mkdir(parents=True, exist_ok=True)
    (study.out / "retag.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    print(yaml.safe_dump(summary, sort_keys=False), flush=True)
    return summary


def phase_report(study: Study) -> dict:
    cfg = load_config(study.plant)
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(DEFAULT_REWARDS_PATH, spec_cfg)
    specs, J_L, obs, feasible, rows = _load_split(study, cfg, spec_cfg)
    methods = _method_passes(study, cfg, spec_cfg, rcfg, specs, J_L, obs)
    any_pass = np.zeros(len(J_L), dtype=bool)
    for p in methods.values():
        any_pass |= p
    miss = any_pass & ~feasible
    miss_path = study.out / "misses_after.csv"
    method_names = list(methods)
    study.out.mkdir(parents=True, exist_ok=True)
    with miss_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["case", "J_L", "T_r_max", "T_s_max", "OS_max", "A", *method_names])
        w.writeheader()
        for i in np.flatnonzero(miss):
            rec = {
                "case": int(i),
                "J_L": float(J_L[i]),
                "T_r_max": float(specs.T_r_max[i]),
                "T_s_max": float(specs.T_s_max[i]),
                "OS_max": float(specs.OS_max[i]),
                "A": float(specs.A[i]),
            }
            rec.update({k: int(methods[k][i]) for k in method_names})
            w.writerow(rec)
    per_method = {}
    for k, v in methods.items():
        per_method[k] = {
            "success_all": float(v.mean()),
            "n_pass_all": int(v.sum()),
            "success_feasible": float(v[feasible].mean()) if feasible.any() else float("nan"),
            "n_pass_feasible": int(v[feasible].sum()),
            "n_pass_infeasible": int(v[~feasible].sum()),
            "n_feasible": int(feasible.sum()),
        }
    summary = {
        "config": study.name,
        "n": int(len(J_L)),
        "n_feasible": int(feasible.sum()),
        "n_infeasible": int((~feasible).sum()),
        "n_any_method_pass_on_infeasible": int(miss.sum()),
        "miss_cases": [int(i) for i in np.flatnonzero(miss)],
        "per_method": per_method,
        "miss_csv": str(miss_path.relative_to(ROOT)),
    }
    (study.out / "misses_after.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    print(yaml.safe_dump(summary, sort_keys=False), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=("current", "sumitomo", "both"), default="both")
    ap.add_argument("--phase", choices=("list", "retag", "report"), required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    os.environ["NUMBA_NUM_THREADS"] = "1"
    names = ("current", "sumitomo") if args.config == "both" else (args.config,)
    commit = git_commit(allow_dirty=args.allow_dirty, cwd=ROOT) if args.phase == "retag" else ""
    for name in names:
        study = STUDIES[name]
        os.environ["GAINGEN_PLANT_CONFIG"] = str(study.plant)
        os.environ["GAINGEN_SPLITS_DIR"] = str(study.splits)
        os.environ["GAINGEN_ORACLE_TAGS_DIR"] = str(study.tags)
        if args.phase == "list":
            phase_list(study)
        elif args.phase == "retag":
            phase_retag(study, args.workers, commit)
        else:
            phase_report(study)


if __name__ == "__main__":
    main()
