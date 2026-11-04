"""B2 reference envelope used in validation reports. Declared before test evaluation."""

import numpy as np
import pytest

from gaingen.reporting import b2_envelope_mask, load_b2_envelope, subset_success
from tests.conftest import REPO_ROOT


def test_shipped_envelope_is_the_declared_spec():
    lim = load_b2_envelope(REPO_ROOT / "configs" / "baselines.yaml")
    assert lim == pytest.approx((0.370, 0.40, 0.13))


def test_mask_keeps_specs_at_least_as_loose_as_the_reference():
    T_r = np.array([0.369, 0.370, 0.50])
    T_s = np.array([0.50, 0.39, 0.40])
    OS = np.array([0.20, 0.13, 0.12])
    mask = b2_envelope_mask(T_r, T_s, OS, (0.370, 0.40, 0.13))
    assert mask.tolist() == [False, False, False]
    loose = b2_envelope_mask(
        np.array([0.370, 0.370]),
        np.array([0.40, 0.80]),
        np.array([0.13, 0.20]),
        (0.370, 0.40, 0.13),
    )
    assert loose.tolist() == [True, True]


def test_m4_logs_the_envelope_and_still_selects_on_feasible():
    text = (REPO_ROOT / "scripts" / "train_m4.py").read_text()
    assert "success_envelope" in text
    assert "if success_feasible > self.best_feasible" in text
    assert "success_envelope >" not in text


def test_subset_success_reports_the_count():
    passed = np.array([True, False, True, True])
    mask = np.array([True, True, False, True])
    out = subset_success(passed, mask)
    assert out["n"] == 3
    assert out["n_pass"] == 2
    assert out["rate"] == pytest.approx(2 / 3)
    empty = subset_success(passed, np.zeros(4, dtype=bool))
    assert empty["n"] == 0
    assert empty["n_pass"] == 0
    assert np.isnan(empty["rate"])
