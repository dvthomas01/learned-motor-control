"""Where Sumitomo step-response time goes. Does not change any default or result.

    python scripts/profile_sumitomo_sim.py
"""

from __future__ import annotations

import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from gaingen.config import load_config
from gaingen.env import DEFAULT_REWARDS_PATH, normalize_context, score_gains
from gaingen.rewards import load_reward_config
from gaingen.sim import simulate_step
from gaingen.specs import Specs, load_spec_config
from gaingen.stability import closed_loop_radii

ROOT = Path(__file__).resolve().parents[1]
N_WARM = 2
N_REP = 12
BATCH = 64


def _bench(fn, n_rep: int = N_REP) -> float:
    for _ in range(N_WARM):
        fn()
    t0 = time.perf_counter()
    for _ in range(n_rep):
        fn()
    return (time.perf_counter() - t0) / n_rep


def main() -> None:
    os.environ["NUMBA_NUM_THREADS"] = "1"
    os.environ["GAINGEN_PLANT_CONFIG"] = str(ROOT / "configs" / "plant_sumitomo_ecy.yaml")
    cfg = load_config(ROOT / "configs" / "plant_sumitomo_ecy.yaml")
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(DEFAULT_REWARDS_PATH, spec_cfg)
    rng = np.random.default_rng(0)
    J_L = np.exp(rng.uniform(np.log(cfg.load.J_L_train_min), np.log(cfg.load.J_L_train_max), BATCH))
    gains = np.column_stack([
        np.full(BATCH, 18.1),
        np.full(BATCH, 0.0035),
        np.full(BATCH, 0.431),
    ])
    A = np.full(BATCH, 0.57)

    def sim(c=cfg):
        return simulate_step(gains, J_L, A, c)

    t_full = _bench(sim)
    t_no_lag = _bench(lambda: sim(replace(cfg, plant=replace(cfg.plant, current_lag=False))))
    t_no_back = _bench(lambda: sim(replace(cfg, plant=replace(cfg.plant, backlash=False))))
    t_no_volt = _bench(lambda: sim(replace(cfg, plant=replace(cfg.plant, voltage_limit=False))))
    t_no_feat = _bench(lambda: sim(replace(cfg, plant=replace(
        cfg.plant, current_lag=False, backlash=False, voltage_limit=False,
    ))))
    t_stab = _bench(lambda: closed_loop_radii(cfg, J_L, gains))
    specs = Specs(
        T_r_max=np.full(BATCH, 0.15), T_s_max=np.full(BATCH, 0.4),
        OS_max=np.full(BATCH, 0.13), A=A, e_ss_max=0.01 * A,
    )
    t_score = _bench(lambda: score_gains(cfg, rcfg, specs, J_L, gains))

    t_ppo = float("nan")
    ppo_note = "no checkpoint"
    z = ROOT / "experiments" / "results" / "m4_sumitomo" / "pass_fail" / "seed1" / "best.zip"
    if z.is_file():
        from stable_baselines3 import PPO
        model = PPO.load(str(z), device="cpu")
        obs = normalize_context(specs, J_L, spec_cfg, cfg)
        t_ppo = _bench(lambda: model.policy.predict(obs, deterministic=True), n_rep=50)
        ppo_note = str(z.relative_to(ROOT))

    cfg_cur = load_config(ROOT / "configs" / "plant.yaml")
    t_current_plant = _bench(lambda: simulate_step(gains, J_L, A, cfg_cur))

    per_env_ms = {
        "sumitomo_full_sim": 1e3 * t_full / BATCH,
        "no_current_lag": 1e3 * t_no_lag / BATCH,
        "no_backlash": 1e3 * t_no_back / BATCH,
        "no_voltage_limit": 1e3 * t_no_volt / BATCH,
        "features_off": 1e3 * t_no_feat / BATCH,
        "current_plant_yaml": 1e3 * t_current_plant / BATCH,
        "closed_loop_radii": 1e3 * t_stab / BATCH,
        "score_gains_sim_plus_stab": 1e3 * t_score / BATCH,
        "ppo_predict": 1e3 * t_ppo / BATCH if np.isfinite(t_ppo) else float("nan"),
    }
    lag_cost = t_full - t_no_lag
    back_cost = t_full - t_no_back
    volt_cost = t_full - t_no_volt
    stab_share = t_stab / t_score if t_score > 0 else float("nan")
    sim_share = t_full / t_score if t_score > 0 else float("nan")
    proposed = {
        "do_not_apply": True,
        "cheap_identical": (
            "Hoist math.exp(-p.current_bw * dt_sub) and clip_current(u, p) out of the "
            "RK4 substep loop in sim._simulate_kernel. Both are constant over substeps "
            "(and the exp is constant over the whole episode). Bitwise-identical output; "
            "confirm with tests/test_plant_features.py STEP_* hashes and a Sumitomo "
            "simulate_step y fingerprint before landing."
        ),
        "not_cheap_or_changes_search": [
            "Dropping substeps, lag, backlash, or the eigenvalue check would change results.",
            "Skipping stability inside CMA until the elite is kept would change the oracle path.",
        ],
        "expected_gain": "saves one exp and one clip per substep per env when current_lag is on "
                         f"(Sumitomo substeps={cfg.sim.substeps}, n_steps={cfg.sim.n_steps}). "
                         f"Lag currently costs ~{100 * lag_cost / t_full:.1f}% of sim time vs lag off.",
    }
    out = {
        "batch": BATCH,
        "repeats": N_REP,
        "seconds_per_batch": {
            "sumitomo_full_sim": t_full,
            "no_current_lag": t_no_lag,
            "no_backlash": t_no_back,
            "no_voltage_limit": t_no_volt,
            "features_off": t_no_feat,
            "current_plant_yaml": t_current_plant,
            "closed_loop_radii": t_stab,
            "score_gains": t_score,
            "ppo_predict": t_ppo,
        },
        "ms_per_env": per_env_ms,
        "shares_of_score_gains": {"simulate_step": sim_share, "closed_loop_radii": stab_share},
        "feature_cost_fraction_of_full_sim": {
            "current_lag": lag_cost / t_full,
            "backlash": back_cost / t_full,
            "voltage_limit": volt_cost / t_full,
        },
        "ppo_checkpoint": ppo_note,
        "proposed_speedup": proposed,
        "sim": {"dt_control": cfg.sim.dt_control, "substeps": cfg.sim.substeps, "n_steps": cfg.sim.n_steps},
    }
    dest = ROOT / "experiments" / "results" / "sumitomo" / "oracle_audit" / "sim_profile.yaml"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(out, sort_keys=False))
    print(yaml.safe_dump(out, sort_keys=False), flush=True)


if __name__ == "__main__":
    main()
