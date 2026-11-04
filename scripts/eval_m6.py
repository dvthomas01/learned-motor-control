"""M6 test evaluation. Refuses a dirty worktree. Runs once per study."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from stable_baselines3 import PPO

from gaingen.baselines.amortized import GainMLP, predict_actions
from gaingen.baselines.gain_table import GainSchedule
from gaingen.baselines.pole_placement import pole_placement_gains
from gaingen.config import load_config, rated_output_torque
from gaingen.controller import gains_from_normalized
from gaingen.diagnostics import load_band
from gaingen.env import DEFAULT_REWARDS_PATH, MIN_LOAD_ESTIMATE_RATIO, normalize_context, score_gains
from gaingen.m6 import (
    BOOT_SEED,
    N_BOOT,
    NOISE_LEVELS,
    NOISE_SEED,
    bootstrap_median_ci,
    median_seed,
    paired_bootstrap,
    select_example_cases,
)
from gaingen.reporting import b2_envelope_mask, load_b2_envelope
from gaingen.rewards import load_reward_config
from gaingen.runmeta import git_commit
from gaingen.sim import simulate_step
from gaingen.specs import Specs, load_spec_config

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("test_id", "heldout_interior", "extrapolation_lo", "extrapolation_hi", "heldout_specs")
LEARNED = ("graded", "pass_fail", "b3", "b5")
CLASSICAL = ("b1", "b2", "b6", "oracle")
B6_ALPHA = 4.0
B6_MARGIN = 2.0
B6_OS_FACTOR = 0.25
HELD_OUT = ((0.0135, 0.0186), (0.0849, 0.117))

STUDIES = {
    "primary": {
        "plant": "configs/plant_sumitomo_final.yaml",
        "specs": "configs/specs_sumitomo_final.yaml",
        "splits": "experiments/splits/sumitomo_final",
        "tags": "experiments/results/oracle_tags_sumitomo_final",
        "b2": "experiments/results/sumitomo_final/b2_2d/m3_b2_schedule.yaml",
        "zn": "experiments/results/sumitomo_final/m3_zn.yaml",
        "graded": "experiments/results/m4_sumitomo_final/graded",
        "pass_fail": "experiments/results/m4_sumitomo_final/pass_fail",
        "b3": "experiments/results/b3_sumitomo_final/default",
        "b5": "experiments/results/b5_sumitomo_final/n20000",
        "out": "experiments/results/m6_sumitomo_final",
        "learned": ("graded", "pass_fail", "b3", "b5"),
        "noise": True,
        "integral": ("graded", "b3"),
        "curves": ("graded", "pass_fail", "b3"),
    },
    "replication": {
        "plant": "configs/plant_current_torque.yaml",
        "specs": "configs/specs.yaml",
        "splits": "experiments/splits/current_torque",
        "tags": "experiments/results/oracle_tags_current_torque",
        "b2": "experiments/results/current_torque/b2_2d/m3_b2_schedule.yaml",
        "zn": "experiments/results/current_torque/m3_zn.yaml",
        "graded": "experiments/results/m4_current_torque/graded",
        "pass_fail": "experiments/results/m4_current_torque/pass_fail",
        "out": "experiments/results/m6_current_torque",
        "learned": ("graded", "pass_fail"),
        "noise": False,
        "integral": ("graded",),
        "curves": ("graded", "pass_fail"),
    },
}


def load_cases(split_dir: Path, tag_dir: Path, name: str):
    data = np.load(split_dir / f"{name}.npz")
    rows = sorted(
        csv.DictReader(l for l in (tag_dir / f"{name}.csv").open() if not l.startswith("#")),
        key=lambda r: int(r["case"]),
    )
    if len(rows) != len(data["J_L"]):
        raise RuntimeError(f"{name}: tags {len(rows)} != split {len(data['J_L'])}")
    specs = Specs(**{k: np.asarray(data[k], dtype=float) for k in ("T_r_max", "T_s_max", "OS_max", "A", "e_ss_max")})
    J = np.asarray(data["J_L"], dtype=float)
    tau = np.asarray(data["tau_ext"], dtype=float)
    feasible = np.array([str(r["passed"]) == "True" for r in rows])
    oracle = np.column_stack([np.array([float(r[k]) for r in rows]) for k in ("K_p", "K_i", "K_d")])
    return specs, J, tau, feasible, oracle


def _counts(passed, feasible, envelope):
    passed = np.asarray(passed, dtype=bool)
    return {
        "n": int(len(passed)),
        "n_pass_all": int(passed.sum()),
        "success_all": float(passed.mean()),
        "n_feasible": int(feasible.sum()),
        "n_pass_feasible": int(passed[feasible].sum()),
        "success_feasible": float(passed[feasible].mean()) if feasible.any() else float("nan"),
        "n_envelope": int(envelope.sum()),
        "n_pass_envelope": int(passed[envelope].sum()),
        "success_envelope": float(passed[envelope].mean()) if envelope.any() else float("nan"),
        "n_infeasible_passed": int((passed & ~feasible).sum()),
    }


def _breakdown(metrics, stable, specs):
    div = np.asarray(metrics.diverged, dtype=bool)
    keep = ~div
    n_keep = int(keep.sum())

    def rate(mask):
        if n_keep == 0:
            return float("nan")
        return float(np.asarray(mask, dtype=bool)[keep].mean())

    return {
        "diverged_rate": float(div.mean()),
        "unsettled_rate": float(np.asarray(metrics.unsettled).mean()),
        "n_nondiverged": n_keep,
        "rise": rate(metrics.t_r > specs.T_r_max),
        "settle": rate(metrics.t_s > specs.T_s_max),
        "overshoot": rate(metrics.overshoot > specs.OS_max),
        "steady_state": rate(metrics.e_ss > specs.e_ss_max),
        "stability": rate(~np.asarray(stable, dtype=bool)),
    }


def score(cfg, rcfg, specs, J, tau, gains):
    metrics, _, stable, _, _, passed, _ = score_gains(cfg, rcfg, specs, J, gains, tau_ext=tau)
    return np.asarray(passed, dtype=bool), metrics, np.asarray(stable, dtype=bool)


def _ppo_actions(path, obs):
    model = PPO.load(str(path), device="cpu")
    actions, _ = model.policy.predict(obs, deterministic=True)
    return np.asarray(actions, dtype=np.float64)


def _b5_actions(path, obs):
    model = GainMLP([64, 64], in_dim=int(obs.shape[1]))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return predict_actions(model, obs)


def learned_gains(kind, directory, seed, obs, cfg):
    path = Path(directory) / f"seed{seed}" / ("best.pt" if kind == "b5" else "best.zip")
    actions = _b5_actions(path, obs) if kind == "b5" else _ppo_actions(path, obs)
    return gains_from_normalized(actions, cfg.gain_ranges)


def classical_gains(kind, study, specs, J_hat, tau_hat, cfg):
    n = len(J_hat)
    if kind == "b1":
        zn = yaml.safe_load(Path(study["zn"]).read_text())["gains"]
        return np.tile(np.array([[zn["K_p"], zn["K_i"], zn["K_d"]]], dtype=float), (n, 1))
    if kind == "b2":
        table = GainSchedule.load(study["b2"])
        return table.lookup(J_hat, tau_hat, rated_output_torque(cfg))
    if kind == "b6":
        gains, _ = pole_placement_gains(
            J_hat, specs.T_r_max, specs.T_s_max, specs.OS_max, cfg,
            B6_ALPHA, B6_MARGIN, os_factor=B6_OS_FACTOR,
        )
        return gains
    raise ValueError(kind)


def _hats(J, tau, std, rng):
    if std == 0.0:
        return J.copy(), tau.copy()
    z_j = rng.standard_normal(len(J))
    z_t = rng.standard_normal(len(tau))
    j_hat = J * np.maximum(1.0 + std * z_j, MIN_LOAD_ESTIMATE_RATIO)
    t_hat = tau * np.maximum(1.0 + std * z_t, MIN_LOAD_ESTIMATE_RATIO)
    return j_hat, t_hat


def _summarize_learned(passed_by_seed, feasible, envelope):
    per_seed = [_counts(p, feasible, envelope) for p in passed_by_seed]
    feas = np.array([r["success_feasible"] for r in per_seed])
    chosen = median_seed(feas)
    point, lo, hi = bootstrap_median_ci(
        np.stack(passed_by_seed)[:, feasible], np.random.default_rng(BOOT_SEED), N_BOOT)
    all_point, all_lo, all_hi = bootstrap_median_ci(
        np.stack(passed_by_seed), np.random.default_rng(BOOT_SEED), N_BOOT)
    return {
        "seeds": per_seed,
        "median_seed": int(chosen),
        "median_feasible": float(np.median(feas)),
        "feasible_range": [float(feas.min()), float(feas.max())],
        "median_all": float(np.median([r["success_all"] for r in per_seed])),
        "all_range": [float(min(r["success_all"] for r in per_seed)), float(max(r["success_all"] for r in per_seed))],
        "median_envelope": float(np.median([r["success_envelope"] for r in per_seed])),
        "ci_feasible": {"point": point, "lo": lo, "hi": hi},
        "ci_all": {"point": all_point, "lo": all_lo, "hi": all_hi},
    }


def _integral(cfg, rcfg, specs, J, tau, gains, feasible, passed):
    floor = float(cfg.gain_ranges.low[1])
    ki = gains[:, 1]
    floored = gains.copy()
    floored[:, 1] = floor
    passed_off, _, _ = score(cfg, rcfg, specs, J, tau, floored)
    kept = int((passed & passed_off).sum())
    n_pass = int(passed.sum())
    rated = rated_output_torque(cfg)
    frac = np.abs(tau) / rated
    fmax = float(cfg.load_torque.fraction_max)
    bands = {
        "load": load_band(J, cfg.load.J_L_train_min, cfg.load.J_L_train_max),
        "torque": np.where(frac < fmax / 3, "small", np.where(frac < 2 * fmax / 3, "medium", "large")),
    }
    by = {}
    for kind, labels in bands.items():
        by[kind] = {}
        names = ("light", "medium", "heavy") if kind == "load" else ("small", "medium", "large")
        for name in names:
            m = labels == name
            n_band = int((passed & m).sum())
            by[kind][name] = {
                "n": int(m.sum()),
                "ki_p50": float(np.quantile(ki[m], 0.5)) if m.any() else None,
                "n_pass": n_band,
                "frac_passes_kept": float((passed & passed_off & m).sum() / n_band) if n_band else None,
            }
    return {
        "ki_p10": float(np.quantile(ki, 0.10)),
        "ki_p50": float(np.quantile(ki, 0.50)),
        "ki_p90": float(np.quantile(ki, 0.90)),
        "frac_at_floor": float(np.mean(ki <= floor * (1.0 + 1e-6))),
        "frac_passes_kept": float(kept / n_pass) if n_pass else None,
        "n_pass": n_pass,
        "by": by,
    }


def _plot_load(study_name, store, J_by_split, train_min, train_max, path):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for lo, hi in HELD_OUT:
        ax.axvspan(lo, hi, color="0.85", zorder=0)
    ax.axvspan(train_min / 3, train_min, color="C1", alpha=0.12, zorder=0)
    ax.axvspan(train_max, train_max * 3, color="C1", alpha=0.12, zorder=0)
    edges = np.geomspace(train_min, train_max, 11)
    for method, color in zip(("graded", "pass_fail", "b3", "b5", "b2", "b6", "b1", "oracle"), [f"C{i}" for i in range(8)]):
        if method not in store["test_id"]:
            continue
        passed = store["test_id"][method]["passed_plot"]
        J = J_by_split["test_id"]
        centers, rates = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (J >= lo) & (J < hi if hi < edges[-1] else J <= hi)
            if not np.any(m):
                continue
            centers.append(np.sqrt(lo * hi))
            rates.append(passed[m].mean())
        ax.plot(centers, rates, color=color, lw=1.8, label=method)
    ax.set_xscale("log")
    ax.set_xlabel("load inertia (kg·m²)")
    ax.set_ylabel("success, all cases")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, ncol=2, fontsize=8)
    ax.set_title(study_name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_violations(rows, path):
    keys = ("rise", "settle", "overshoot", "steady_state", "stability")
    methods = list(rows)
    x = np.arange(len(keys))
    width = 0.8 / max(len(methods), 1)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for i, method in enumerate(methods):
        ax.bar(x + (i - len(methods) / 2) * width, [rows[method][k] for k in keys], width, label=method)
    ax.set_xticks(x, ["rise", "settle", "overshoot", "e_ss", "stability"])
    ax.set_ylabel("fraction of non-diverged cases")
    ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_noise(noise_rows, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for method, series in noise_rows.items():
        ax.plot([100 * s["std"] for s in series], [s["success_feasible"] for s in series], marker="o", label=method)
    ax.set_xlabel("estimate noise (%)")
    ax.set_ylabel("oracle-feasible success")
    ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_curves(study, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    colors = {"graded": "C1", "pass_fail": "C0", "b3": "C2"}
    for method in study["curves"]:
        directory = Path(study[method])
        series = []
        for seed in range(5):
            csv_path = directory / f"seed{seed}" / "eval.csv"
            rows = list(csv.DictReader(l for l in csv_path.open() if not l.startswith("#")))
            t = np.array([float(r["timestep"]) for r in rows])
            y = np.array([float(r["success_feasible"]) for r in rows])
            series.append((t, y))
            ax.plot(t, y, color=colors[method], alpha=0.3, lw=1)
        grid = series[0][0]
        mean = np.mean([np.interp(grid, t, y) for t, y in series], axis=0)
        ax.plot(grid, mean, color=colors[method], lw=2, label=method)
    ax.set_xlabel("episodes")
    ax.set_ylabel("validation success (oracle-feasible)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_examples(cfg, rcfg, cases, methods, gains_of, path):
    fig, axes = plt.subplots(3, 2, figsize=(9.0, 8.0), sharex=True)
    order = [("easy", "aiding"), ("easy", "opposing"), ("medium", "aiding"), ("medium", "opposing"), ("hard", "aiding"), ("hard", "opposing")]
    for ax, (level, sign) in zip(axes.ravel(), order):
        i = cases[level][sign]
        spec = cases["specs"]
        A = float(spec.A[i])
        band = 0.02 * abs(A)
        ax.axhspan(A - band, A + band, color="0.85", zorder=0)
        ax.axhline(A * (1.0 + float(spec.OS_max[i])), color="0.4", lw=0.8, ls="--")
        for method, gains in gains_of.items():
            resp = simulate_step(gains[i:i + 1], cases["J"][i:i + 1], A, cfg, tau_ext=cases["tau"][i:i + 1])
            ax.plot(resp.t, resp.y[0], lw=1.0, label=method)
        ax.set_title(f"{level}, {sign}")
    axes[0, 0].legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_study(name: str) -> None:
    commit = git_commit(cwd=ROOT)
    study = STUDIES[name]
    os.environ["GAINGEN_PLANT_CONFIG"] = str(ROOT / study["plant"])
    cfg = load_config()
    spec_cfg = load_spec_config(ROOT / study["specs"], cfg)
    rcfg = load_reward_config(DEFAULT_REWARDS_PATH, spec_cfg)
    out = ROOT / study["out"]
    if any((out / name).exists() for name in ("report.yaml", "oracle_mismatch.yaml", "started.yaml")):
        raise RuntimeError(f"{out} already has an M6 result; M6 runs once")
    out.mkdir(parents=True, exist_ok=True)
    (out / "started.yaml").write_text(yaml.safe_dump({"commit": commit, "study": name}, sort_keys=False))
    split_dir = ROOT / study["splits"]
    tag_dir = ROOT / study["tags"]
    envelope_limits = load_b2_envelope()
    learned = study["learned"]
    report = {"commit": commit, "study": name, "plant": study["plant"], "splits": {}}
    plot_pass = {s: {} for s in SPLITS}
    J_by = {}
    for split in SPLITS:
        print(f"\n=== {name} {split} ===", flush=True)
        specs, J, tau, feasible, oracle_gains = load_cases(split_dir, tag_dir, split)
        envelope = b2_envelope_mask(specs.T_r_max, specs.T_s_max, specs.OS_max, envelope_limits)
        obs = normalize_context(specs, J, spec_cfg, cfg, tau_ext_hat=tau)
        J_by[split] = J
        split_report = {"n_envelope": int(envelope.sum())}
        passed_methods = {}
        breakdown_plot = {}
        # Oracle first, so a tag mismatch stops the study before the other methods are treated as results.
        passed, metrics, stable = score(cfg, rcfg, specs, J, tau, oracle_gains)
        disagree = int((passed != feasible).sum())
        if disagree:
            (out / "oracle_mismatch.yaml").write_text(yaml.safe_dump(
                {"commit": commit, "split": split, "n_disagree": disagree}, sort_keys=False))
            raise SystemExit(f"oracle gains do not reproduce the tags on {split}: {disagree} cases")
        split_report["oracle"] = {**_counts(passed, feasible, envelope), **_breakdown(metrics, stable, specs)}
        passed_methods["oracle"] = passed
        plot_pass[split]["oracle"] = {"passed_plot": passed}
        breakdown_plot["oracle"] = split_report["oracle"]
        for kind in ("b1", "b2", "b6"):
            gains = classical_gains(kind, study, specs, J, tau, cfg)
            passed, metrics, stable = score(cfg, rcfg, specs, J, tau, gains)
            split_report[kind] = {**_counts(passed, feasible, envelope), **_breakdown(metrics, stable, specs)}
            passed_methods[kind] = passed
            plot_pass[split][kind] = {"passed_plot": passed}
            breakdown_plot[kind] = split_report[kind]
            print(f"  {kind} feas {split_report[kind]['n_pass_feasible']}/{int(feasible.sum())}", flush=True)
        for kind in learned:
            by_seed = []
            seed_pass = []
            seed_break = []
            seed_gains = []
            for seed in range(5):
                gains = learned_gains(kind, ROOT / study[kind], seed, obs, cfg)
                passed, metrics, stable = score(cfg, rcfg, specs, J, tau, gains)
                seed_pass.append(passed)
                seed_gains.append(gains)
                seed_break.append(_breakdown(metrics, stable, specs))
                print(f"  {kind} seed {seed} feas {int(passed[feasible].sum())}", flush=True)
            summary = _summarize_learned(seed_pass, feasible, envelope)
            chosen = summary["median_seed"]
            summary["breakdown_median_seed"] = seed_break[chosen]
            if kind in study["integral"]:
                summary["integral_median_seed"] = _integral(
                    cfg, rcfg, specs, J, tau, seed_gains[chosen], feasible, seed_pass[chosen])
            split_report[kind] = summary
            passed_methods[kind] = seed_pass[chosen]
            plot_pass[split][kind] = {"passed_plot": seed_pass[chosen]}
            breakdown_plot[kind] = seed_break[chosen]
        any_pass = np.zeros(len(J), dtype=bool)
        for flags in passed_methods.values():
            any_pass |= flags
        split_report["infeasible_passed_by_any"] = int((any_pass & ~feasible).sum())
        pairs = []
        if "b3" in passed_methods:
            pairs.append(("graded", "b3"))
        pairs.append(("graded", "b2"))
        if "b5" in passed_methods:
            pairs.append(("graded", "b5"))
        split_report["paired"] = {}
        for left, right in pairs:
            diff, lo, hi, only_l, only_r = paired_bootstrap(
                passed_methods[left][feasible], passed_methods[right][feasible],
                np.random.default_rng(BOOT_SEED), N_BOOT)
            split_report["paired"][f"{left}_vs_{right}"] = {
                "diff": diff, "lo": lo, "hi": hi,
                "only_left": only_l, "only_right": only_r,
                "left_seed": split_report[left].get("median_seed"),
            }
        if split == "test_id":
            examples = select_example_cases(J, specs.A, tau, specs.T_r_max)
            gain_map = {}
            for kind in ("b1", "b2", "b6"):
                gain_map[kind] = classical_gains(kind, study, specs, J, tau, cfg)
            gain_map["oracle"] = oracle_gains
            for kind in learned:
                gain_map[kind] = learned_gains(
                    kind, ROOT / study[kind], split_report[kind]["median_seed"], obs, cfg)
            fig_dir = ROOT / "figures"
            fig_dir.mkdir(parents=True, exist_ok=True)
            _plot_examples(cfg, rcfg, {"specs": specs, "J": J, "tau": tau, **examples}, learned, gain_map,
                           fig_dir / f"m6_{name}_examples.png")
            _plot_violations(breakdown_plot, fig_dir / f"m6_{name}_violations.png")
            report["examples"] = examples
        report["splits"][split] = split_report
    if study["noise"]:
        specs, J, tau, feasible, _ = load_cases(split_dir, tag_dir, "test_id")
        noise_rng = np.random.default_rng(NOISE_SEED)
        noise_report = {}
        for std in NOISE_LEVELS:
            j_hat, t_hat = _hats(J, tau, std, noise_rng)
            obs = normalize_context(specs, j_hat, spec_cfg, cfg, tau_ext_hat=t_hat)
            level = {}
            for kind in learned:
                seed_rates = []
                for seed in range(5):
                    gains = learned_gains(kind, ROOT / study[kind], seed, obs, cfg)
                    passed, _, _ = score(cfg, rcfg, specs, J, tau, gains)
                    seed_rates.append(float(passed[feasible].mean()))
                level[kind] = float(np.median(seed_rates))
            for kind in ("b2", "b6"):
                gains = classical_gains(kind, study, specs, j_hat, t_hat, cfg)
                passed, _, _ = score(cfg, rcfg, specs, J, tau, gains)
                level[kind] = float(passed[feasible].mean())
            noise_report[str(std)] = level
            print(f"noise {std}: {level}", flush=True)
        report["noise"] = noise_report
        series = {
            method: [{"std": std, "success_feasible": noise_report[str(std)][method]} for std in NOISE_LEVELS]
            for method in list(learned) + ["b2", "b6"]
        }
        _plot_noise(series, ROOT / "figures" / f"m6_{name}_noise.png")
    _plot_load(name, plot_pass, J_by, cfg.load.J_L_train_min, cfg.load.J_L_train_max, ROOT / "figures" / f"m6_{name}_success_vs_load.png")
    _plot_curves(study, ROOT / "figures" / f"m6_{name}_learning_curves.png")
    (out / "report.yaml").write_text(yaml.safe_dump(report, sort_keys=False))
    log_path = ROOT / "experiments" / "LOG.md"
    entry = (
        f"\n## 2026-11-04  M6 {name}\n"
        f"- Commit: {commit}\n"
        f"- Config: {study['plant']}, splits {study['splits']}, tags {study['tags']}\n"
        f"- Question: How do the frozen methods score on the test splits?\n"
        f"- Result: {out / 'report.yaml'}\n"
        f"- Next step: See the M6 report.\n"
    )
    existing = log_path.read_text()
    insert_at = existing.find("\n## ")
    log_path.write_text(existing[:insert_at] + entry + existing[insert_at:])
    print(f"wrote {out / 'report.yaml'}", flush=True)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", choices=tuple(STUDIES), required=True)
    args = ap.parse_args()
    run_study(args.study)


if __name__ == "__main__":
    main()
