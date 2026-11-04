"""M6 statistics. These do not simulate and do not read a test split."""

from __future__ import annotations

import numpy as np
import pytest

from gaingen.m6 import (
    bootstrap_median_ci,
    median_seed,
    paired_bootstrap,
    select_example_cases,
)


def test_median_seed_is_the_middle_after_sorting_by_success_then_index():
    # successes 0.1, 0.4, 0.4, 0.2, 0.9 -> order seeds 0, 3, 1, 2, 4
    assert median_seed(np.array([0.1, 0.4, 0.4, 0.2, 0.9])) == 1


def test_bootstrap_median_ci_resamples_cases_and_keeps_the_seed_median():
    passed = np.array([
        [1, 1, 0, 0],
        [1, 0, 0, 0],
        [1, 1, 1, 0],
    ], dtype=bool)
    point, lo, hi = bootstrap_median_ci(passed, np.random.default_rng(401), n_boot=1000)
    assert point == 0.5  # seed successes 0.5, 0.25, 0.75; median 0.5
    assert 0.0 <= lo <= point <= hi <= 1.0


def test_paired_bootstrap_counts_exclusive_passes():
    a = np.array([1, 1, 0, 0, 1], dtype=bool)
    b = np.array([1, 0, 1, 0, 0], dtype=bool)
    diff, lo, hi, only_a, only_b = paired_bootstrap(a, b, np.random.default_rng(401), n_boot=1000)
    assert diff == pytest.approx(0.2)
    assert only_a == 2
    assert only_b == 1
    assert lo <= diff <= hi


def test_example_cases_follow_the_declared_rise_percentiles():
    T_r = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.15, 0.25, 0.35, 0.45, 0.55])
    A = np.ones(10)
    tau = np.array([1, 1, 1, 1, 1, -1, -1, -1, -1, -1], dtype=float)
    J = np.linspace(0.01, 0.1, 10)
    picked = select_example_cases(J, A, tau, T_r)
    # Aiding T_r is 0.10..0.50. 10th/50th/90th percentiles, closest index.
    assert picked["hard"]["aiding"] == 0
    assert picked["medium"]["aiding"] == 2
    assert picked["easy"]["aiding"] == 4
    assert picked["hard"]["opposing"] == 5
    assert picked["medium"]["opposing"] == 7
    assert picked["easy"]["opposing"] == 9
    assert len({picked[d][s] for d in picked for s in picked[d]}) == 6


def test_m6_script_refuses_a_dirty_tree():
    text = ( __import__("pathlib").Path(__file__).resolve().parents[1] / "scripts" / "eval_m6.py").read_text()
    assert "git_commit(" in text
    assert "allow_dirty" not in text
