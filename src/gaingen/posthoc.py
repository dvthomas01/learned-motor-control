"""Post-hoc summaries from saved M6 counts. No simulation and no rescoring."""

from __future__ import annotations

from math import comb

import numpy as np

SPLIT_ORDER = (
    "test_id",
    "heldout_interior",
    "extrapolation_lo",
    "extrapolation_hi",
    "heldout_specs",
)
COMPARISONS = ("graded_vs_b3", "graded_vs_b2", "graded_vs_b5")

SPLIT_NAME = {
    "test_id": "In-distribution",
    "heldout_interior": "Held-out interior",
    "extrapolation_lo": "Extrapolation low",
    "extrapolation_hi": "Extrapolation high",
    "heldout_specs": "Held-out specs",
}
METHOD_NAME = {
    "oracle": "Oracle",
    "b1": "reference: ultimate-gain method, not applicable to positioning servos",
    "b2": "B2",
    "b6": "B6",
    "graded": "Graded",
    "pass_fail": "Pass/fail",
    "b3": "B3",
    "b3_fixed": "B3-fixed",
    "b5": "B5",
}
METHOD_COLOR = {
    "graded": "#0072B2",
    "pass_fail": "#E69F00",
    "b3": "#009E73",
    "b3_fixed": "#009E73",
    "b5": "#D55E00",
    "b2": "#CC79A7",
    "b6": "#56B4E9",
    "b1": "#000000",
    "oracle": "#7F7F7F",
}
NOT_COMPUTED = (
    "Two-panel success-versus-load figure. Per-case pass vectors were not saved.",
    "Oracle-feasible success by torque direction, torque size, and rise-time tertile for graded, B3, and B2. Per-case pass vectors were not saved.",
    "Heavy-extrapolation comparison of graded seed 0 with seeds 1-4. Per-case gains and violation flags were not saved.",
)


def mcnemar_exact_p(only_left: int, only_right: int) -> float:
    """Two-sided exact McNemar p-value from the exclusive-pass counts.

    Under the null, the count for one method is Binomial(n, 1/2) with
    n = only_left + only_right. The p-value sums the outcomes whose
    probability is at most that of the observed count.
    """
    if only_left < 0 or only_right < 0:
        raise ValueError("exclusive-pass counts must be non-negative")
    n = only_left + only_right
    if n == 0:
        return 1.0
    weights = [comb(n, i) for i in range(n + 1)]
    threshold = weights[only_left]
    return sum(weight for weight in weights if weight <= threshold) / 2**n


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: (p_values[i], i))
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def paired_rows(report: dict) -> list[dict]:
    """One row per saved paired comparison, with exact and Holm p-values.

    The report's paired block is not modified. p-values use only the saved
    exclusive-pass counts.
    """
    splits = report["splits"]
    names = [name for name in SPLIT_ORDER if name in splits]
    names += [name for name in splits if name not in names]
    raw: list[dict] = []
    for split in names:
        paired = splits[split].get("paired", {})
        for comparison in COMPARISONS:
            if comparison not in paired:
                continue
            item = paired[comparison]
            raw.append(
                {
                    "split": split,
                    "comparison": comparison,
                    "diff": item["diff"],
                    "lo": item.get("lo"),
                    "hi": item.get("hi"),
                    "only_left": int(item["only_left"]),
                    "only_right": int(item["only_right"]),
                    "left_seed": item.get("left_seed"),
                }
            )
    p_values = [mcnemar_exact_p(row["only_left"], row["only_right"]) for row in raw]
    for row, p_value, holm in zip(raw, p_values, holm_adjust(p_values)):
        row["mcnemar_p"] = p_value
        row["holm_p"] = holm
        row["post_hoc"] = True
    return raw


def hierarchical_bootstrap(
    left: np.ndarray,
    right: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 1000,
) -> tuple[float, float, float]:
    """Mean matched-seed success difference and a 95 percent interval.

    ``left`` is (n_seeds, n_cases). ``right`` is the same shape, or (n_cases,)
    when the comparison has one gain vector. Each resample draws seeds with
    replacement and then cases with replacement. Both methods see the same cases.
    The point is the mean over seeds of the per-seed difference on the original cases.
    """
    a = np.asarray(left, dtype=bool)
    b = np.asarray(right, dtype=bool)
    if a.ndim != 2:
        raise ValueError("left must have shape (n_seeds, n_cases)")
    if b.ndim == 1:
        b = np.broadcast_to(b, a.shape)
    if b.shape != a.shape:
        raise ValueError("right must match left or be one case vector")
    n_seeds, n_cases = a.shape
    point = float((a.mean(axis=1) - b.mean(axis=1)).mean())
    seed_draw = rng.integers(0, n_seeds, size=(int(n_boot), n_seeds))
    case_draw = rng.integers(0, n_cases, size=(int(n_boot), n_cases))
    a_sel = a[seed_draw[:, :, None], case_draw[:, None, :]]
    b_sel = b[seed_draw[:, :, None], case_draw[:, None, :]]
    samples = (a_sel.mean(axis=2) - b_sel.mean(axis=2)).mean(axis=1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return point, float(lo), float(hi)


def posthoc_block(rows: list[dict]) -> dict:
    """The block appended to report.yaml. It is not part of the declared protocol."""
    return {
        "label": "post-hoc",
        "in_predeclared_protocol": False,
        "source": (
            "exclusive-pass counts only_left and only_right in "
            "experiments/results/m6_sumitomo_final/report.yaml"
        ),
        "mcnemar": "two-sided exact test, Binomial(n, 1/2) on the exclusive-pass counts",
        "holm": (
            "step-down Holm across every paired comparison in split order, "
            "then graded vs B3, graded vs B2, graded vs B5"
        ),
        "paired": rows,
        "not_computed": list(NOT_COMPUTED),
    }


def _passes(block: dict, kind: str) -> str:
    if "seeds" in block:
        seed = int(block["median_seed"])
        chosen = block["seeds"][seed]
        if kind == "feasible":
            return f"{chosen['n_pass_feasible']}/{chosen['n_feasible']}"
        return f"{chosen['n_pass_all']}/{chosen['n']}"
    if kind == "feasible":
        return f"{block['n_pass_feasible']}/{block['n_feasible']}"
    return f"{block['n_pass_all']}/{block['n']}"


def _b3_fixed_lines(report: dict, fixed: dict) -> list[str]:
    """Headline hand-shaped comparison, from the saved B3-fixed report."""
    lines = [
        "",
        "## B3-fixed",
        "",
        "B3-fixed replaces recorded B3 as the hand-shaped comparison. "
        "Recorded B3 paid a fixed -10 for an unstable or diverged gain. "
        "That value sits above about 69% of stable-but-poor responses, and B3 has no steady-state term. "
        "B3-fixed caps four dense terms at 10, adds steady-state error, and scores a failed run at -(4*10)-1. "
        "The winner is the default setting, every weight 1. "
        f"The report is `experiments/results/m6_b3_fixed/report.yaml`, commit `{fixed['commit']}`.",
        "",
        "On the median seed, the unstable share is zero on every test split. "
        "Recorded B3's median seed was unstable on 4.5% of in-distribution cases, "
        "3.6% of held-out interior cases, 6.0% of heavy-extrapolation cases, and 9.2% of held-out-spec cases. "
        "Oracle-feasible success stayed within 0.02 of recorded B3 on four splits. "
        "On the held-out interior it rose from 0.831 to 0.850. "
        "The correction removed the instability and did not close the gap with graded.",
        "",
        "Steady-state misses on non-diverged runs, recorded B3 then B3-fixed: "
        "in-distribution 0.081 to 0.031, held-out interior 0.061 to 0.015, "
        "extrapolation low 0 to 0, extrapolation high 0.167 to 0.028, held-out specs 0.127 to 0.017.",
        "",
        "Graded minus B3-fixed, oracle-feasible cases. "
        "Each matched line is one seed index. "
        "The hierarchical interval resamples seeds and then cases, 1,000 times, seed 401. "
        "McNemar and Holm use the median-performing seed. "
        "This Holm family is these 15 comparisons. The recorded-B3 family is unchanged.",
        "",
    ]
    for split in SPLIT_ORDER:
        stats = fixed["splits"][split]["paired_post_hoc"]["graded_vs_b3_fixed"]
        matched = ", ".join(f"{row['diff']:+.3f}" for row in stats["matched_seeds"])
        hier = stats["hierarchical"]
        lines.append(
            f"- {SPLIT_NAME[split]}: seeds {matched}. "
            f"Hierarchical {hier['point']:+.3f} ({hier['lo']:+.3f} to {hier['hi']:+.3f}). "
            f"Median-seed McNemar {stats['median_mcnemar_p']:.3g}, Holm {stats['median_holm_p']:.3g}."
        )
    lines.append("")
    return lines


def results_markdown(report: dict, rows: list[dict], fixed: dict | None = None) -> str:
    """One-page summary. Every headline count is taken from the saved report."""
    methods = ("graded", "pass_fail", "b3_fixed" if fixed else "b3", "b5", "b2", "b6", "b1", "oracle")

    def block(split: str, method: str) -> dict:
        if method == "b3_fixed":
            return fixed["splits"][split]["b3_fixed"]
        return report["splits"][split][method]
    graded = report["splits"]["test_id"]["graded"]
    seed = int(graded["median_seed"])
    chosen = graded["seeds"][seed]
    lines = [
        "# Primary M6",
        "",
        "Every count below is copied from `experiments/results/m6_sumitomo_final/report.yaml`. "
        f"That file records commit `{report['commit']}`, the code that ran the evaluation. "
        "Tag `m6-primary` is the commit that stores the report. "
        "A learned cell is the median seed's `n_pass_feasible/n_feasible`. "
        "A classical or oracle cell is `n_pass_feasible/n_feasible`. "
        "The same fields are exported to `paper/tables/feasible_success.csv`.",
        "",
        "| Method | In-distribution | Held-out interior | Extrap. low | Extrap. high | Held-out specs |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        cells = [_passes(block(split, method), "feasible") for split in SPLIT_ORDER]
        lines.append("| " + METHOD_NAME[method] + " | " + " | ".join(cells) + " |")
    lines.extend([
        "",
        f"Graded's in-distribution median seed is {seed}: "
        f"{chosen['n_pass_feasible']} of {chosen['n_feasible']}, "
        f"saved median_feasible {graded['median_feasible']}, "
        f"case-bootstrap interval {graded['ci_feasible']['lo']} to {graded['ci_feasible']['hi']}. "
        f"All-cases median_all is {graded['median_all']} "
        f"({chosen['n_pass_all']}/{chosen['n']}). "
        "The oracle passes every tagged-feasible case. "
        "All-cases, envelope, violations, integral action, noise, and infeasible-tag passes "
        "are in `paper/tables/`, from the fields of the same report. "
        "Declared paired differences are `splits.<split>.paired`.",
        "",
        "Vector figures drawn from saved series, without scoring: "
        "`paper/figures/m6_violations.pdf` (in-distribution `breakdown_median_seed`), "
        "`paper/figures/m6_noise.pdf` (`noise`), "
        "`paper/figures/m6_learning_curves.pdf` (the saved `eval.csv` files). "
        "Approved PNGs stay in `figures/`.",
        "",
        "## Post-hoc",
        "",
        "Exact McNemar p-values use `only_left` and `only_right`. "
        "Holm uses all 15 comparisons. These post-hoc tests were not in the pre-declared protocol. "
        "The same rows are `post_hoc.paired` in the report and `paper/tables/paired.csv`.",
        "",
        "| Split | Comparison | Only graded | Only other | McNemar p | Holm p |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in rows:
        lines.append(
            f"| {SPLIT_NAME.get(row['split'], row['split'])} | {row['comparison']} | "
            f"{row['only_left']} | {row['only_right']} | "
            f"{row['mcnemar_p']:.3g} | {row['holm_p']:.3g} |"
        )
    if fixed is not None:
        lines.extend(_b3_fixed_lines(report, fixed))
    lines.extend([
        "",
        "B1 is a reference from the ultimate-gain method. It is not applicable to positioning servos. "
        "On the ideal linear plant at nominal load, those gains give 82% overshoot and never settle within 2 s, "
        "and they are unstable at the maximum load. The B1 counts above are unchanged.",
        "",
        "## Limitations",
        "",
        "- Bit-exact reproducibility is per machine.",
        "- The simulator's current-lag discretization differs slightly from the stability model. "
        "An independent check found 0.07% pass/fail flips.",
        "- i_applied ignores the lag and the voltage limit.",
        "- The voltage limit is an on/off cutoff.",
        "- The held-out load gaps are narrow, and the held-out spec box lies inside the training ranges.",
        "",
        "Not computed, because the per-case results were not saved:",
        "",
    ])
    for item in NOT_COMPUTED:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)
