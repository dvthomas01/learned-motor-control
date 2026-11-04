"""Score B3-fixed once, and build the post-hoc paired statistics.

Refuses a dirty worktree. Does not replace the primary M6 report. Graded, B5,
and B2 are scored only to recover per-case passes; their feasible counts must
match the saved primary report or this script stops.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_m6
from gaingen.config import load_config
from gaingen.env import DEFAULT_REWARDS_PATH, normalize_context
from gaingen.m6 import BOOT_SEED, N_BOOT, NOISE_LEVELS, NOISE_SEED, median_seed
from gaingen.posthoc import SPLIT_ORDER, hierarchical_bootstrap, holm_adjust, mcnemar_exact_p
from gaingen.reporting import b2_envelope_mask, load_b2_envelope
from gaingen.rewards import load_reward_config
from gaingen.runmeta import git_commit
from gaingen.specs import load_spec_config

PRIMARY = ROOT / "experiments" / "results" / "m6_sumitomo_final" / "report.yaml"
OUT = ROOT / "experiments" / "results" / "m6_b3_fixed"
COMPARISONS = ("graded_vs_b3_fixed", "graded_vs_b2", "graded_vs_b5")


def _published_ok(split: str, method: str, passes: list[np.ndarray], feasible: np.ndarray, primary: dict):
    block = primary["splits"][split][method]
    for seed, flags in enumerate(passes):
        got_f = int(flags[feasible].sum())
        got_a = int(flags.sum())
        expected = block["seeds"][seed]
        if got_f != expected["n_pass_feasible"] or got_a != expected["n_pass_all"]:
            return {
                "split": split, "method": method, "seed": seed,
                "got_feasible": got_f, "expected_feasible": expected["n_pass_feasible"],
                "got_all": got_a, "expected_all": expected["n_pass_all"],
            }
    return None


def _score_learned(kind, directory, obs, cfg, rcfg, specs, J, tau, feasible):
    passes, gains = [], []
    for seed in range(5):
        g = eval_m6.learned_gains(kind, directory, seed, obs, cfg)
        passed, _, _ = eval_m6.score(cfg, rcfg, specs, J, tau, g)
        passes.append(passed)
        gains.append(g)
        print(f"  {kind} seed {seed} feas {int(passed[feasible].sum())}", flush=True)
    return passes, gains


def _pairs(left: np.ndarray, right: np.ndarray) -> list[dict]:
    rows = []
    for seed in range(left.shape[0]):
        other = right[seed] if right.ndim == 2 else right
        rows.append({
            "seed": seed,
            "diff": float(left[seed].mean() - other.mean()),
            "only_left": int((left[seed] & ~other).sum()),
            "only_right": int((other & ~left[seed]).sum()),
            "left_passes": int(left[seed].sum()),
            "right_passes": int(other.sum()),
        })
    return rows


def _median_flags(passes: np.ndarray, feasible: np.ndarray) -> np.ndarray:
    rates = passes[:, feasible].mean(axis=1) if feasible is not None else passes.mean(axis=1)
    return passes[median_seed(rates)]


def run() -> None:
    commit = git_commit(cwd=ROOT)
    if any((OUT / name).exists() for name in ("report.yaml", "mismatch.yaml", "started.yaml")):
        raise RuntimeError(f"{OUT} already has a B3-fixed evaluation; it runs once")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "started.yaml").write_text(yaml.safe_dump({"commit": commit}, sort_keys=False))
    os_plant = "configs/plant_sumitomo_final.yaml"
    import os
    os.environ["GAINGEN_PLANT_CONFIG"] = str(ROOT / os_plant)
    cfg = load_config()
    spec_cfg = load_spec_config(ROOT / "configs" / "specs_sumitomo_final.yaml", cfg)
    rcfg = load_reward_config(DEFAULT_REWARDS_PATH, spec_cfg)
    primary = yaml.safe_load(PRIMARY.read_text())
    tune = yaml.safe_load((ROOT / "experiments" / "results" / "b3_fixed_tune_sumitomo_final" / "summary.yaml").read_text())
    winner = tune["winner"]
    fixed_dir = ROOT / "experiments" / "results" / "b3_fixed_sumitomo_final" / winner
    split_dir = ROOT / "experiments" / "splits" / "sumitomo_final"
    tag_dir = ROOT / "experiments" / "results" / "oracle_tags_sumitomo_final"
    envelope_limits = load_b2_envelope()
    report = {
        "commit": commit,
        "label": "post-hoc",
        "b3_fixed_weights": winner,
        "defect": (
            "Recorded B3 pays a fixed -10 for unstable or diverged gains. "
            "That value sits above about 69% of stable-but-poor responses, so the reward "
            "favors unstable gains on hard cases. B3 also has no steady-state term. "
            "B3-fixed caps four dense terms at 10, adds steady-state error, and puts "
            "failed runs one below every settled reward. It replaces B3 as the headline "
            "hand-shaped comparison. The recorded B3 numbers stay in the primary M6 report."
        ),
        "splits": {},
    }
    stored = {}
    for split in SPLIT_ORDER:
        print(f"\n=== b3-fixed {split} ===", flush=True)
        specs, J, tau, feasible, _ = eval_m6.load_cases(split_dir, tag_dir, split)
        envelope = b2_envelope_mask(specs.T_r_max, specs.T_s_max, specs.OS_max, envelope_limits)
        obs = normalize_context(specs, J, spec_cfg, cfg, tau_ext_hat=tau)
        graded, graded_gains = _score_learned(
            "graded", ROOT / "experiments" / "results" / "m4_sumitomo_final" / "graded",
            obs, cfg, rcfg, specs, J, tau, feasible)
        b5, _ = _score_learned(
            "b5", ROOT / "experiments" / "results" / "b5_sumitomo_final" / "n20000",
            obs, cfg, rcfg, specs, J, tau, feasible)
        fixed, fixed_gains = _score_learned("b3_fixed", fixed_dir, obs, cfg, rcfg, specs, J, tau, feasible)
        b2 = eval_m6.classical_gains("b2", eval_m6.STUDIES["primary"], specs, J, tau, cfg)
        b2_pass, _, _ = eval_m6.score(cfg, rcfg, specs, J, tau, b2)
        mismatch = []
        for method, passes in (("graded", graded), ("b5", b5)):
            bad = _published_ok(split, method, passes, feasible, primary)
            if bad:
                mismatch.append(bad)
        published_b2 = primary["splits"][split]["b2"]["n_pass_feasible"]
        if int(b2_pass[feasible].sum()) != published_b2:
            mismatch.append({"split": split, "method": "b2", "got_feasible": int(b2_pass[feasible].sum()), "expected_feasible": published_b2})
        if mismatch:
            (OUT / "mismatch.yaml").write_text(yaml.safe_dump({"commit": commit, "mismatch": mismatch}, sort_keys=False))
            raise SystemExit(f"saved primary counts do not match a rescore on {split}")
        graded_a = np.stack(graded)
        b5_a = np.stack(b5)
        fixed_a = np.stack(fixed)
        summary = eval_m6._summarize_learned(list(fixed_a), feasible, envelope)
        chosen = summary["median_seed"]
        _, metrics, stable = eval_m6.score(cfg, rcfg, specs, J, tau, fixed_gains[chosen])
        summary["breakdown_median_seed"] = eval_m6._breakdown(metrics, stable, specs)
        summary["integral_median_seed"] = eval_m6._integral(
            cfg, rcfg, specs, J, tau, fixed_gains[chosen], feasible, fixed_a[chosen])
        feas_mask = feasible
        g_med = _median_flags(graded_a, feas_mask)
        f_med = _median_flags(fixed_a, feas_mask)
        b5_med = _median_flags(b5_a, feas_mask)
        g_f = graded_a[:, feas_mask]
        f_f = fixed_a[:, feas_mask]
        b5_f = b5_a[:, feas_mask]
        b2_f = b2_pass[feas_mask]
        stats = {}
        for name, left, right in (
            ("graded_vs_b3_fixed", g_f, f_f),
            ("graded_vs_b2", g_f, b2_f),
            ("graded_vs_b5", g_f, b5_f),
        ):
            point, lo, hi = hierarchical_bootstrap(left, right, np.random.default_rng(BOOT_SEED), N_BOOT)
            med_left = {"graded_vs_b3_fixed": g_med, "graded_vs_b2": g_med, "graded_vs_b5": g_med}[name]
            med_right = {"graded_vs_b3_fixed": f_med, "graded_vs_b2": b2_pass, "graded_vs_b5": b5_med}[name]
            med_left_f = med_left[feas_mask]
            med_right_f = med_right[feas_mask]
            only_l = int((med_left_f & ~med_right_f).sum())
            only_r = int((med_right_f & ~med_left_f).sum())
            stats[name] = {
                "post_hoc": True,
                "matched_seeds": _pairs(left, right),
                "hierarchical": {"point": point, "lo": lo, "hi": hi, "n_boot": N_BOOT, "seed": BOOT_SEED},
                "median_only_left": only_l,
                "median_only_right": only_r,
                "median_mcnemar_p": mcnemar_exact_p(only_l, only_r),
            }
        np.savez_compressed(
            OUT / f"{split}_passes.npz",
            feasible=feasible, graded=graded_a, b5=b5_a, b3_fixed=fixed_a, b2=b2_pass,
        )
        report["splits"][split] = {"b3_fixed": summary, "paired_post_hoc": stats}
        print(f"  b3-fixed median feas {summary['median_feasible']:.4f}", flush=True)
        stored[split] = (specs, J, tau, feasible)
    family = [
        report["splits"][split]["paired_post_hoc"][name]["median_mcnemar_p"]
        for split in SPLIT_ORDER for name in COMPARISONS
    ]
    adjusted = holm_adjust(family)
    cursor = 0
    for split in SPLIT_ORDER:
        for name in COMPARISONS:
            block = report["splits"][split]["paired_post_hoc"][name]
            block["median_holm_p"] = adjusted[cursor]
            block["holm_family"] = "five splits by graded vs B3-fixed, B2, and B5; median seeds"
            cursor += 1
    specs, J, tau, feasible = stored["test_id"]
    noise_rng = np.random.default_rng(NOISE_SEED)
    noise = {}
    for std in NOISE_LEVELS:
        j_hat, t_hat = eval_m6._hats(J, tau, std, noise_rng)
        obs = normalize_context(specs, j_hat, spec_cfg, cfg, tau_ext_hat=t_hat)
        rates = []
        for seed in range(5):
            gains = eval_m6.learned_gains("b3_fixed", fixed_dir, seed, obs, cfg)
            passed, _, _ = eval_m6.score(cfg, rcfg, specs, J, tau, gains)
            rates.append(float(passed[feasible].mean()))
        noise[str(std)] = {"b3_fixed_median": float(np.median(rates)), "seeds": rates}
        print(f"noise {std}: {noise[str(std)]['b3_fixed_median']}", flush=True)
    report["noise"] = noise
    (OUT / "report.yaml").write_text(yaml.safe_dump(report, sort_keys=False))
    _log(commit, winner)
    print(f"wrote {OUT / 'report.yaml'}", flush=True)


def _log(commit: str, winner: str) -> None:
    path = ROOT / "experiments" / "LOG.md"
    marker = "## 2026-11-04  B3-fixed test evaluation"
    text = path.read_text()
    if marker in text:
        return
    entry = (
        f"\n{marker}\n"
        f"- Commit: {commit}. Baseline correction from external review. Post-hoc paired statistics.\n"
        f"- Config: configs/train_b3_fixed_sumitomo_final.yaml, winner {winner}. "
        "Primary plant, five test splits, integral diagnostic, noise sweep.\n"
        "- Question: After the failure reward is below every settled run, how does B3-fixed compare with graded?\n"
        f"- Result: {OUT / 'report.yaml'}. Recorded B3 stays in the primary M6 report.\n"
        "- Next step: Stop.\n"
    )
    needle = "\n## 2026-11-04  M6 primary post-hoc"
    if needle not in text:
        text = entry + text
    else:
        text = text.replace(needle, entry + needle, 1)
    path.write_text(text)


if __name__ == "__main__":
    run()
