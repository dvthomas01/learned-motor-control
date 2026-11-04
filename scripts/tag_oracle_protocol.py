"""Oracle feasibility protocol.

1. Default oracle budget on every case.
2. Every case still infeasible: population 32, 100 generations, 5 restarts,
   plus extra restarts warm-started from B1, B2, rule_action, and B6.
   Never from learned outputs. The default-budget pass does not use warm starts.

Writes under experiments/results/oracle_protocol/. Do not point it at the
committed splits during development, and do not run it on the full splits
from this change.

    python scripts/tag_oracle_protocol.py --config current --phase tag
    python scripts/tag_oracle_protocol.py --config current --phase retag
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from gaingen.baselines.gain_table import GainSchedule, GainTable
from gaingen.baselines.oracle import OracleBudget, X0_LIMIT, rule_action
from gaingen.controller import gains_from_normalized, normalized_from_gains
from gaingen.runmeta import git_commit

LARGE_POPSIZE = 32
LARGE_MAX_GENERATIONS = 100
LARGE_RESTARTS = 5
WARM_STARTS = ("B1", "B2", "rule_action", "B6")

ROOT = Path(__file__).resolve().parents[1]
SPLIT_NAMES = (
    "validation", "test_id", "heldout_interior",
    "extrapolation_lo", "extrapolation_hi", "heldout_specs",
)
FIELDNAMES = (
    "case", "J_L", "tau_ext", "T_r_max", "T_s_max", "OS_max", "A", "e_ss_max",
    "passed", "objective", "radius", "stable",
    "a_K_p", "K_p", "a_K_i", "K_i", "a_K_d", "K_d",
    "t_r", "t_s", "overshoot", "e_ss", "diverged", "unsettled",
    "margin_rise", "margin_settle", "margin_overshoot", "margin_ss",
    "restart_objectives", "restarts_passed", "n_evals",
)
SPEC_KEYS = ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")


@dataclass(frozen=True)
class Study:
    name: str
    plant: Path
    splits: Path
    zn: Path
    table: Path
    out: Path
    specs: Path = ROOT / "configs" / "specs.yaml"
    pole: Path | None = None


STUDIES = {
    "current": Study(
        name="current",
        plant=ROOT / "configs" / "plant.yaml",
        splits=ROOT / "experiments" / "splits",
        zn=ROOT / "experiments" / "results" / "m3_margin_zn.yaml",
        table=ROOT / "experiments" / "results" / "m3_noleak_b2_table.yaml",
        out=ROOT / "experiments" / "results" / "oracle_protocol" / "current",
    ),
    "sumitomo": Study(
        name="sumitomo",
        plant=ROOT / "configs" / "plant_sumitomo_ecy.yaml",
        splits=ROOT / "experiments" / "splits" / "sumitomo",
        zn=ROOT / "experiments" / "results" / "sumitomo" / "m3_zn.yaml",
        table=ROOT / "experiments" / "results" / "sumitomo" / "m3_b2_table.yaml",
        out=ROOT / "experiments" / "results" / "oracle_protocol" / "sumitomo",
    ),
    "sumitomo_final": Study(
        name="sumitomo_final",
        plant=ROOT / "configs" / "plant_sumitomo_final.yaml",
        splits=ROOT / "experiments" / "splits" / "sumitomo_final",
        zn=ROOT / "experiments" / "results" / "sumitomo_final" / "m3_zn.yaml",
        table=ROOT / "experiments" / "results" / "sumitomo_final" / "b2_2d" / "m3_b2_schedule.yaml",
        out=ROOT / "experiments" / "results" / "oracle_tags_sumitomo_final",
        specs=ROOT / "configs" / "specs_sumitomo_final.yaml",
        pole=ROOT / "experiments" / "results" / "sumitomo_final" / "b6.yaml",
    ),
    "current_torque": Study(
        name="current_torque",
        plant=ROOT / "configs" / "plant_current_torque.yaml",
        splits=ROOT / "experiments" / "splits" / "current_torque",
        zn=ROOT / "experiments" / "results" / "current_torque" / "m3_zn.yaml",
        table=ROOT / "experiments" / "results" / "current_torque" / "b2_2d" / "m3_b2_schedule.yaml",
        out=ROOT / "experiments" / "results" / "oracle_tags_current_torque",
        pole=ROOT / "experiments" / "results" / "current_torque" / "b6.yaml",
    ),
}


def large_oracle_budget(sigma0: float) -> OracleBudget:
    """CMA budget for cases the default budget called infeasible. sigma0 is action units."""
    return OracleBudget(
        popsize=LARGE_POPSIZE,
        max_generations=LARGE_MAX_GENERATIONS,
        restarts=LARGE_RESTARTS,
        sigma0=float(sigma0),
    )


def case_budgets(ocfg) -> tuple[OracleBudget, OracleBudget]:
    """Default budget for every case, then the large budget for cases still infeasible."""
    return ocfg.budget, large_oracle_budget(ocfg.budget.sigma0)


def warm_start_actions(
    cfg,
    spec_cfg,
    J_L: float,
    T_r_max: float,
    zn_gains: np.ndarray,
    b2_gains: np.ndarray,
    b6_gains: np.ndarray,
) -> np.ndarray:
    """Normalized actions, shape (4, 3), in order B1, B2, rule_action, B6.

    Rows are clipped into the open action box. Learned outputs are not read.
    B6 is pole placement on this case. It does not use the load torque.
    """
    bw = float(np.clip(
        spec_cfg.rise_coeff / T_r_max,
        cfg.gain_rule.bandwidth_min,
        cfg.gain_rule.bandwidth_max,
    ))
    rule = rule_action(cfg, float(J_L), bw)
    zn_a = np.clip(normalized_from_gains(np.asarray(zn_gains, dtype=float)[None], cfg.gain_ranges)[0], -X0_LIMIT, X0_LIMIT)
    b2_a = np.clip(normalized_from_gains(np.asarray(b2_gains, dtype=float)[None], cfg.gain_ranges)[0], -X0_LIMIT, X0_LIMIT)
    b6_a = np.clip(normalized_from_gains(np.asarray(b6_gains, dtype=float)[None], cfg.gain_ranges)[0], -X0_LIMIT, X0_LIMIT)
    return np.stack([zn_a, b2_a, rule, b6_a])


def case_tau_ext(data, i: int) -> np.ndarray | None:
    """tau_ext for one case, N·m, shape (1,), or None when the split has no torque column.

    None means zero torque and must be passed through as None so the default
    tagging random-number order is unchanged.
    """
    files = data.files if hasattr(data, "files") else data
    if "tau_ext" not in files:
        return None
    return np.array([float(data["tau_ext"][i])], dtype=float)


def _table(path: Path) -> GainTable | GainSchedule:
    raw = yaml.safe_load(path.read_text())
    if "inertia_edges" in raw:
        return GainSchedule.load(path)
    bins = raw["bins"]
    edges = np.array([bins[0]["J_L_lo"]] + [b["J_L_hi"] for b in bins], dtype=float)
    gains = np.array([b["gains"] for b in bins], dtype=float)
    return GainTable(edges=edges, gains=gains)


def b2_case_gains(table: GainTable | GainSchedule, J_L: float, tau: float | None, rated: float) -> np.ndarray:
    """Gains for one case. A schedule uses J_L and tau (N·m); a 1D table uses J_L only."""
    if isinstance(table, GainSchedule):
        if tau is None:
            raise ValueError("a 2D schedule needs tau_ext (N·m) for the torque bin")
        return table.lookup(np.array([float(J_L)]), np.array([float(tau)]), float(rated))[0]
    return table.lookup(np.array([float(J_L)]))[0]


def _zn_gains(path: Path) -> np.ndarray:
    g = yaml.safe_load(path.read_text())["gains"]
    return np.array([g["K_p"], g["K_i"], g["K_d"]], dtype=float)


def _run_case(args):
    """One oracle case. extra is None on the default-budget pass."""
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    (
        i, spec_row, J_L, seed, tau, plant_path, specs_path, m_cap,
        popsize, max_gen, restarts, sigma0, extra, stop_at_pass,
    ) = args
    from gaingen.baselines.oracle import OracleBudget, evaluate, margins, tune
    from gaingen.config import load_config
    from gaingen.rewards import load_reward_config
    from gaingen.specs import Specs, load_spec_config
    from gaingen.stability import ClosedLoopRadii, closed_loop_radii, is_stable

    cfg = load_config(plant_path)
    spec_cfg = load_spec_config(specs_path, cfg)
    rcfg = load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg)
    s = Specs(**{k: np.array([v]) for k, v in spec_row.items()})
    budget = OracleBudget(popsize=popsize, max_generations=max_gen, restarts=restarts, sigma0=sigma0)
    tau_ext = None if tau is None else np.array([float(tau)], dtype=float)
    loads = np.array([J_L])

    def _pack(action, obj, m, rad, n_evals, restart_obj):
        g = gains_from_normalized(np.asarray(action, dtype=float)[None], cfg.gain_ranges)[0]
        mg = margins(m, s, rcfg)[0]
        return {
            "case": i, "J_L": J_L, "tau_ext": 0.0 if tau is None else float(tau), **spec_row,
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

    if extra is not None:
        extra_a = np.asarray(extra, dtype=float)
        obj_e, m_e, rad_e = evaluate(extra_a, s, loads, cfg, rcfg, m_cap, tau_ext=tau_ext)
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
            s, loads, cfg, spec_cfg, rcfg, m_cap, budget, np.random.default_rng(seed),
            extra_starts=extra_a, stop_at_pass=bool(stop_at_pass), tau_ext=tau_ext,
        )
        rad = closed_loop_radii(cfg, loads, res.gains[None])
        return _pack(res.action, res.objective, res.metrics, rad, res.n_evals + len(extra_a), res.restart_objectives)

    res = tune(
        s, loads, cfg, spec_cfg, rcfg, m_cap, budget, np.random.default_rng(seed), tau_ext=tau_ext,
    )
    rad = closed_loop_radii(cfg, loads, res.gains[None])
    return _pack(res.action, res.objective, res.metrics, rad, res.n_evals, res.restart_objectives)


def _jobs(study: Study, name: str, seed: int, budget: OracleBudget, m_cap: float, *, retag: bool, zn, table):
    data = np.load(study.splits / f"{name}.npz")
    n = len(data["J_L"])
    seeds = np.random.SeedSequence(seed).generate_state(n)
    cfg = spec_cfg = None
    if retag:
        from gaingen.config import load_config
        from gaingen.specs import load_spec_config
        cfg = load_config(study.plant)
        spec_cfg = load_spec_config(study.specs, cfg)
    rated = 1.0
    alpha = margin = None
    if retag:
        if study.pole is None or not study.pole.is_file():
            raise FileNotFoundError(f"B6 tune file is required for the large-budget pass: {study.pole}")
        from gaingen.baselines.pole_placement import pole_placement_gains
        chosen = yaml.safe_load(study.pole.read_text())
        alpha, margin = float(chosen["alpha"]), float(chosen["margin"])
        os_factor = float(chosen.get("os_factor", 1.0))
        if isinstance(table, GainSchedule):
            from gaingen.config import rated_output_torque
            rated = rated_output_torque(cfg)
    jobs = []
    for i in range(n):
        spec_row = {k: float(data[k][i]) for k in SPEC_KEYS}
        tau = case_tau_ext(data, i)
        tau_value = None if tau is None else float(tau[0])
        extra = None
        if retag:
            b2 = b2_case_gains(table, float(data["J_L"][i]), tau_value, rated)
            b6, _clip = pole_placement_gains(
                np.array([float(data["J_L"][i])]),
                np.array([spec_row["T_r_max"]]),
                np.array([spec_row["T_s_max"]]),
                np.array([spec_row["OS_max"]]),
                cfg, alpha, margin, os_factor=os_factor,
            )
            extra = warm_start_actions(
                cfg, spec_cfg, float(data["J_L"][i]), spec_row["T_r_max"], zn, b2, b6[0],
            ).tolist()
        jobs.append((
            i, spec_row, float(data["J_L"][i]), int(seeds[i] % 2**31) or 1, tau_value,
            str(study.plant), str(study.specs), float(m_cap), int(budget.popsize), int(budget.max_generations),
            int(budget.restarts), float(budget.sigma0), extra, retag,
        ))
    return jobs


def _write_rows(path: Path, rows: list[dict], commit: str, name: str, phase: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        fh.write(f"# commit {commit}, split {name}, oracle protocol phase {phase}\n")
        w = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in FIELDNAMES})


def _read_rows(path: Path) -> list[dict]:
    return list(csv.DictReader(l for l in path.open() if not l.startswith("#")))


def run_phase(study: Study, phase: str, split_names: list[str], workers: int, commit: str) -> dict:
    from gaingen.baselines.oracle import load_oracle_config

    ocfg = load_oracle_config()
    default, large = case_budgets(ocfg)
    budget = large if phase == "retag" else default
    zn = _zn_gains(study.zn) if phase == "retag" else None
    table = _table(study.table) if phase == "retag" else None
    seeds = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text())["splits"]["seeds"]
    summary = {"phase": phase, "commit": commit, "splits": {}}
    for name in split_names:
        jobs = _jobs(study, name, int(seeds[name]), budget, ocfg.m_cap, retag=(phase == "retag"), zn=zn, table=table)
        if phase == "retag":
            tagged = study.out / f"{name}.csv"
            if not tagged.is_file():
                raise FileNotFoundError(f"{tagged} is missing; run --phase tag first")
            infeas = {int(r["case"]) for r in _read_rows(tagged) if str(r["passed"]) != "True"}
            jobs = [j for j in jobs if j[0] in infeas]
        print(
            f"{study.name} {name}: {phase} {len(jobs)} cases, pop={budget.popsize} "
            f"gen={budget.max_generations} restarts={budget.restarts}",
            flush=True,
        )
        t0 = time.perf_counter()
        rows = []
        if jobs:
            with ProcessPoolExecutor(workers) as ex:
                for row in ex.map(_run_case, jobs, chunksize=1):
                    rows.append(row)
        if phase == "retag":
            prev = {int(r["case"]): r for r in _read_rows(study.out / f"{name}.csv")}
            for row in rows:
                prev[int(row["case"])] = row
            rows = [prev[i] for i in sorted(prev)]
        else:
            rows = sorted(rows, key=lambda r: int(r["case"]))
        _write_rows(study.out / f"{name}.csv", rows, commit, name, phase)
        n_pass = sum(str(r["passed"]) == "True" for r in rows)
        summary["splits"][name] = {
            "n": len(rows), "feasible": n_pass,
            "rate": n_pass / len(rows) if rows else float("nan"),
            "seconds": time.perf_counter() - t0,
            "budget": {
                "popsize": budget.popsize,
                "max_generations": budget.max_generations,
                "restarts": budget.restarts,
            },
        }
        if phase == "retag":
            summary["splits"][name]["warm_starts"] = list(WARM_STARTS)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", choices=tuple(STUDIES), default="current")
    ap.add_argument("--phase", choices=("tag", "retag"), required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--splits", nargs="*", default=list(SPLIT_NAMES))
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    os.environ["NUMBA_NUM_THREADS"] = "1"
    study = STUDIES[args.config]
    commit = git_commit(allow_dirty=args.allow_dirty, cwd=ROOT)
    summary = run_phase(study, args.phase, list(args.splits), args.workers, commit)
    study.out.mkdir(parents=True, exist_ok=True)
    (study.out / f"{args.phase}.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    print(yaml.safe_dump(summary, sort_keys=False), flush=True)


if __name__ == "__main__":
    main()
