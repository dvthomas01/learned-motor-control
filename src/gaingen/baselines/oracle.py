"""B4 per-case oracle: CMA-ES on the true load and spec.

Searches the policy's normalized action box [-1, 1]^3, so its gains are always
inside the configured ranges and a bound hit shows up as |action| = 1.

Objective (maximized, oracle only; the RL rewards are untouched):
    graded envelope reward                    if the run fails the spec
    1 + min(min_i margin_i, m_cap)            if it passes
with margin_i = (T_i - m_i) / T_i using the same normalization as the violations.
Every passing run scores >= 1 and every failing run < 1 (graded rewards of
failing runs are negative), so "passed" is objective >= 1. The margin term
pushes passing gains away from the spec edges, toward robust gains.
Frictionless-linear-unstable candidates (oracle/B2 search only) score
r_fail - min(R - 1, 1) so CMA can climb toward the unit circle. They cannot
pass (the score is below 1). RL rewards stay a flat r_fail for unstable gains.

With several loads (B2 bins), a candidate scores its worst load.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import cma
import numpy as np
import yaml

from gaingen.config import Config, _get, _positive
from gaingen.controller import gains_from_normalized, normalized_from_gains
from gaingen.env import call_simulate_step
from gaingen.metrics import StepMetrics, metrics_from_response
from gaingen.rewards import RewardConfig, passes, r_fail, spec_reward
from gaingen.specs import SpecConfig, Specs
from gaingen.stability import ClosedLoopRadii, closed_loop_radii, is_stable

DEFAULT_BASELINES_PATH = Path(__file__).resolve().parents[3] / "configs" / "baselines.yaml"
X0_LIMIT = 0.999  # keep start points strictly inside the CMA-ES bounds


@dataclass(frozen=True)
class OracleBudget:
    popsize: int
    max_generations: int
    restarts: int
    sigma0: float  # action units


@dataclass(frozen=True)
class OracleConfig:
    budget: OracleBudget
    validation_budget: OracleBudget
    m_cap: float


@dataclass(frozen=True)
class OracleResult:
    action: np.ndarray              # (3,) normalized
    gains: np.ndarray               # (3,) physical (K_p, K_i, K_d)
    objective: float                # worst case over loads
    passed: bool                    # passes at every load
    per_load_objective: np.ndarray  # (n_loads,)
    metrics: StepMetrics            # at the best action, one row per load
    restart_objectives: tuple[float, ...]
    n_evals: int                    # candidate evaluations (each covers every load)


def load_oracle_config(path: str | Path = DEFAULT_BASELINES_PATH) -> OracleConfig:
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping at top level")
    block = _get(raw, "oracle", "validation_budget")
    if not isinstance(block, dict):
        raise ValueError("oracle.validation_budget must be a mapping")
    sigma0 = _positive(raw, "oracle", "sigma0")
    return OracleConfig(
        budget=_budget(raw["oracle"], "oracle", sigma0),
        validation_budget=_budget(block, "oracle.validation_budget", sigma0),
        m_cap=_positive(raw, "oracle", "m_cap"),
    )


def _budget(block: dict, name: str, sigma0: float) -> OracleBudget:
    vals = {}
    for key in ("popsize", "max_generations", "restarts"):
        v = _get({name: block}, name, key)
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise ValueError(f"{name}.{key} must be a positive integer, got {v!r}")
        vals[key] = v
    return OracleBudget(sigma0=sigma0, **vals)


def margins(m: StepMetrics, specs: Specs, rcfg: RewardConfig) -> np.ndarray:
    """Normalized margins (batch, 4), order VIOLATION_NAMES. Positive means inside the spec."""
    return np.column_stack([
        (specs.T_r_max - m.t_r) / specs.T_r_max,
        (specs.T_s_max - m.t_s) / specs.T_s_max,
        (specs.OS_max - m.overshoot) / np.maximum(specs.OS_max, rcfg.os_floor),
        (specs.e_ss_max - m.e_ss) / specs.e_ss_max,
    ])


def unstable_search_score(radii: np.ndarray, rcfg: RewardConfig) -> np.ndarray:
    """Oracle/B2 search score for unstable gains: r_fail - min(R - 1, 1).

    Uses the graded r_fail (the oracle spec objective is graded). Closer to the
    unit circle scores higher. RL rewards do not use this.
    """
    return r_fail(replace(rcfg, variant="graded")) - np.minimum(np.asarray(radii, dtype=float) - 1.0, 1.0)


def oracle_objective(m: StepMetrics, specs: Specs, rcfg: RewardConfig, m_cap: float) -> np.ndarray:
    """Oracle spec objective, shape (batch,). evaluate() then replaces unstable rows."""
    obj = spec_reward(m, specs, replace(rcfg, variant="graded"))
    ok = passes(m, specs, rcfg)
    if np.any(ok):
        mg = margins(m, specs, rcfg)[ok]
        obj[ok] = 1.0 + np.minimum(mg.min(axis=1), m_cap)
    return obj


def rule_action(cfg: Config, J_L: float, bandwidth: float) -> np.ndarray:
    """Normalized action for the rigid-body rule gains at J_L and bandwidth (rad/s), inside the box."""
    rule = cfg.gain_rule
    J = J_L + cfg.plant.J_m_reflected
    k_a = cfg.plant.torque_per_amp
    K_p = J * bandwidth**2 / k_a
    gains = np.array([[K_p, K_p * bandwidth / rule.integral_ratio, 2.0 * rule.damping_ratio * J * bandwidth / k_a]])
    return np.clip(normalized_from_gains(gains, cfg.gain_ranges)[0], -X0_LIMIT, X0_LIMIT)


def evaluate(
    actions: np.ndarray, specs: Specs, loads: np.ndarray, cfg: Config, rcfg: RewardConfig, m_cap: float,
    rng: np.random.Generator | None = None,
    require_stability: bool = True,
    tau_ext: np.ndarray | None = None,
) -> tuple[np.ndarray, StepMetrics, np.ndarray]:
    """Objective (n_actions, n_loads), metrics (action-major), and radii (action-major).

    tau_ext is N·m on the output side, aligned with loads. None means zeros and
    does not pass a torque argument into simulate_step, so the default-tagging
    random-number order is unchanged. Stability radii ignore torque.

    require_stability False is a study-only unconstrained search: spec pass can
    score above 1 even if the frictionless linear loop is unstable.
    """
    n_a, n_l = len(actions), len(loads)
    gains = np.repeat(gains_from_normalized(actions, cfg.gain_ranges), n_l, axis=0)
    J_L = np.tile(loads, n_a)
    rows = specs_repeat(specs, n_a * n_l)
    if tau_ext is not None:
        tau_ext = np.asarray(tau_ext, dtype=float)
        if tau_ext.shape != (n_l,):
            raise ValueError(f"tau_ext must align with loads, shape ({n_l},), got {tau_ext.shape}")
        tau_batch = np.tile(tau_ext, n_a)
    else:
        tau_batch = None
    resp = call_simulate_step(gains, J_L, rows.A, cfg, rng, tau_batch)
    m = metrics_from_response(resp, rows.A, cfg)
    rad = closed_loop_radii(cfg, J_L, gains)
    pd = rad.pd.reshape(n_a, n_l)
    full = rad.full.reshape(n_a, n_l)
    obj = oracle_objective(m, rows, rcfg, m_cap).reshape(n_a, n_l)
    if require_stability:
        stable = is_stable(rad, cfg).reshape(n_a, n_l)
        obj = np.where(stable, obj, unstable_search_score(np.maximum(pd, full), rcfg))
    return obj, m, ClosedLoopRadii(pd, full)


def specs_repeat(specs: Specs, n: int) -> Specs:
    """A single-row Specs repeated n times."""
    if len(specs.A) != 1:
        raise ValueError(f"expected one spec, got {len(specs.A)}")
    return Specs(**{k: np.repeat(v, n) for k, v in vars(specs).items()})


def restart_starts(
    budget: OracleBudget,
    x0_rule: np.ndarray,
    rng: np.random.Generator,
    extra_starts: np.ndarray | None = None,
) -> list[np.ndarray]:
    """CMA start points: rule, then random to fill `budget.restarts`, then extras.

    extra_starts is (n, 3) in the normalized action box. Each row is clipped
    into (-1, 1) and appended *after* the budget starts. Default tagging does
    not pass extras; the infeasible retag uses B1, B2, and the rigid-body rule.
    """
    starts = [np.asarray(x0_rule, dtype=float).copy()]
    for _ in range(budget.restarts - 1):
        starts.append(rng.uniform(-X0_LIMIT, X0_LIMIT, 3))
    if extra_starts is None:
        return starts
    extra = np.asarray(extra_starts, dtype=float)
    if extra.ndim != 2 or extra.shape[1] != 3:
        raise ValueError(f"extra_starts must have shape (n, 3), got {extra.shape}")
    for row in extra:
        starts.append(np.clip(np.asarray(row, dtype=float), -X0_LIMIT, X0_LIMIT))
    return starts


def tune(
    specs: Specs,
    loads: np.ndarray,
    cfg: Config,
    spec_cfg: SpecConfig,
    rcfg: RewardConfig,
    m_cap: float,
    budget: OracleBudget,
    rng: np.random.Generator,
    require_stability: bool = True,
    extra_starts: np.ndarray | None = None,
    stop_at_pass: bool = False,
    tau_ext: np.ndarray | None = None,
) -> OracleResult:
    """Best gains for one spec, scored by the worst of `loads` (kg·m²).

    tau_ext is N·m on the output side, aligned with loads. None means zeros and
    does not change the random-number order of a default tagging run.

    Restart 0 starts at the rule gains for the geometric-mean load at bandwidth
    rise_coeff / T_r_max (clipped to the rule range); the others start uniformly
    at random in the box. A restart stops early once it reaches 1 + m_cap.
    extra_starts are additional CMA means (B1/B2/rule on a retag). They run
    before the budget restarts. stop_at_pass ends the search once any candidate
    scores >= 1 (used by the infeasible retag; default oracle still hunts margin).
    """
    loads = np.asarray(loads, dtype=float)
    if loads.ndim != 1 or len(loads) == 0:
        raise ValueError("loads must be a non-empty 1-D array")
    if tau_ext is not None:
        tau_ext = np.asarray(tau_ext, dtype=float)
        if tau_ext.shape != loads.shape:
            raise ValueError(f"tau_ext must align with loads, shape {loads.shape}, got {tau_ext.shape}")
    rule = cfg.gain_rule
    bw = float(np.clip(spec_cfg.rise_coeff / specs.T_r_max[0], rule.bandwidth_min, rule.bandwidth_max))
    x0_rule = rule_action(cfg, float(np.exp(np.mean(np.log(loads)))), bw)
    extra_arr = None
    if extra_starts is not None:
        extra_arr = np.asarray(extra_starts, dtype=float)
        if extra_arr.ndim != 2 or extra_arr.shape[1] != 3:
            raise ValueError(f"extra_starts must have shape (n, 3), got {extra_arr.shape}")
    best_obj, best_a = -np.inf, None
    restart_best: list[float] = []
    n_evals = 0
    target = 1.0 if stop_at_pass else 1.0 + m_cap

    def _one(x0: np.ndarray) -> float:
        nonlocal best_obj, best_a, n_evals
        es = cma.CMAEvolutionStrategy(x0, budget.sigma0, {
            "popsize": budget.popsize, "bounds": [-1.0, 1.0], "maxiter": budget.max_generations,
            "seed": int(rng.integers(1, 2**31 - 1)), "verbose": -9,
        })
        r_best = -np.inf
        while not es.stop():
            X = np.clip(np.asarray(es.ask()), -1.0, 1.0)
            obj = evaluate(
                X, specs, loads, cfg, rcfg, m_cap, rng if cfg.sensor.noise else None,
                require_stability=require_stability, tau_ext=tau_ext,
            )[0].min(axis=1)
            n_evals += len(X)
            es.tell(list(X), list(-obj))
            i = int(np.argmax(obj))
            if obj[i] > r_best:
                r_best = float(obj[i])
            if obj[i] > best_obj:
                best_obj, best_a = float(obj[i]), X[i].copy()
            if r_best >= target:
                break
        return r_best

    # Extra warm-starts first (retag only). Budget restarts keep the original
    # rng order so default tagging is unchanged when extra_starts is None.
    if extra_arr is not None:
        for row in extra_arr:
            restart_best.append(_one(np.clip(row, -X0_LIMIT, X0_LIMIT)))
            if stop_at_pass and best_obj >= 1.0:
                break
    if not (stop_at_pass and best_obj >= 1.0):
        for k in range(budget.restarts):
            x0 = x0_rule if k == 0 else rng.uniform(-X0_LIMIT, X0_LIMIT, 3)
            restart_best.append(_one(x0))
            if stop_at_pass and best_obj >= 1.0:
                break
    per_load, m, rad = evaluate(
        best_a[None], specs, loads, cfg, rcfg, m_cap,
        rng if cfg.sensor.noise else None, require_stability=require_stability,
        tau_ext=tau_ext,
    )
    per_load = per_load[0]
    return OracleResult(
        action=best_a,
        gains=gains_from_normalized(best_a[None], cfg.gain_ranges)[0],
        objective=float(per_load.min()),
        passed=bool(per_load.min() >= 1.0),
        per_load_objective=per_load,
        metrics=m,
        restart_objectives=tuple(restart_best),
        n_evals=n_evals,
    )
