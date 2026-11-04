"""Post-hoc M6 summaries. They read saved counts and do not score a plant."""

from __future__ import annotations

from math import comb
from pathlib import Path

import numpy as np
import pytest
import yaml

from gaingen.posthoc import hierarchical_bootstrap, holm_adjust, mcnemar_exact_p, paired_rows


def _direct_mcnemar(only_left: int, only_right: int) -> float:
    n = only_left + only_right
    if n == 0:
        return 1.0
    weights = [comb(n, i) for i in range(n + 1)]
    threshold = weights[only_left]
    return sum(w for w in weights if w <= threshold) / 2**n


def test_mcnemar_matches_the_binomial_tail_on_a_small_table():
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(3, 0) == pytest.approx(_direct_mcnemar(3, 0))
    assert mcnemar_exact_p(43, 10) == pytest.approx(_direct_mcnemar(43, 10))
    assert mcnemar_exact_p(10, 43) == pytest.approx(mcnemar_exact_p(43, 10))


def test_mcnemar_rejects_negative_counts():
    with pytest.raises(ValueError):
        mcnemar_exact_p(-1, 2)


def test_hierarchical_bootstrap_matches_seeds_then_resamples_cases():
    left = np.array([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=bool)
    right = np.array([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=bool)
    point, lo, hi = hierarchical_bootstrap(left, right, np.random.default_rng(401), n_boot=1000)
    # Seed differences are 0.25 and 0. The mean is 0.125.
    assert point == pytest.approx(0.125)
    assert lo <= point <= hi
    shared = np.array([1, 0, 0, 0], dtype=bool)
    point_b, lo_b, hi_b = hierarchical_bootstrap(left, shared, np.random.default_rng(401), n_boot=200)
    assert point_b == pytest.approx(0.125)
    assert lo_b <= point_b <= hi_b


def test_holm_is_monotone_after_sorting_and_keeps_input_order():
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjust([]) == []
    assert holm_adjust([0.2]) == pytest.approx([0.2])


def test_paired_rows_use_saved_exclusive_counts_and_do_not_change_them():
    report = {
        "splits": {
            "test_id": {
                "paired": {
                    "graded_vs_b3": {"diff": 0.05, "only_left": 3, "only_right": 0, "left_seed": 1},
                    "graded_vs_b2": {"diff": 0.2, "only_left": 4, "only_right": 1, "left_seed": 1},
                    "graded_vs_b5": {"diff": 0.1, "only_left": 0, "only_right": 0, "left_seed": 1},
                }
            }
        }
    }
    rows = paired_rows(report)
    assert [r["comparison"] for r in rows] == ["graded_vs_b3", "graded_vs_b2", "graded_vs_b5"]
    assert rows[0]["only_left"] == 3 and rows[0]["only_right"] == 0
    assert rows[0]["mcnemar_p"] == pytest.approx(mcnemar_exact_p(3, 0))
    assert rows[2]["mcnemar_p"] == 1.0
    assert rows[0]["holm_p"] <= rows[1]["holm_p"] or rows[0]["mcnemar_p"] >= rows[1]["mcnemar_p"]
    assert report["splits"]["test_id"]["paired"]["graded_vs_b3"]["diff"] == 0.05
    assert "mcnemar_p" not in report["splits"]["test_id"]["paired"]["graded_vs_b3"]


def test_b3_fixed_eval_refuses_a_dirty_tree():
    text = (Path(__file__).resolve().parents[1] / "scripts" / "eval_b3_fixed.py").read_text()
    assert "git_commit(" in text
    assert "allow_dirty" not in text


def test_export_script_does_not_score():
    text = (Path(__file__).resolve().parents[1] / "scripts" / "export_m6_paper.py").read_text()
    assert "score_gains" not in text
    assert "simulate_step" not in text
    assert "PPO.load" not in text


def test_results_page_cites_the_report_and_marks_post_hoc(tmp_path):
    report = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "experiments" / "results" / "m6_sumitomo_final" / "report.yaml").read_text()
    )
    from gaingen.posthoc import results_markdown

    text = results_markdown(report, paired_rows(report))
    assert "report.yaml" in text
    assert "post-hoc" in text
    assert "0.8668885191347754" in text or "521" in text
    assert "per-case" in text
