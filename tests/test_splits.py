from pathlib import Path

import numpy as np
import pytest
import yaml

from gaingen.baselines.gain_table import load_gain_table_config
from gaingen.splits import (
    DEFAULT_EVAL_PATH,
    in_heldout_loads,
    in_heldout_spec_box,
    load_split_config,
    sample_train_loads,
    sample_train_specs,
    write_splits,
)
from gaingen.specs import load_spec_config
from tests.conftest import REPO_ROOT


@pytest.fixture
def split_cfg():
    return load_split_config(DEFAULT_EVAL_PATH)


def test_b2_reference_spec_is_outside_the_heldout_box(split_cfg):
    g = load_gain_table_config(REPO_ROOT / "configs" / "baselines.yaml")
    assert not in_heldout_spec_box(
        np.array([g.T_r_start]), np.array([g.OS_max]), split_cfg)[0]
    # Searched reference T_r is ~0.133 s, also outside.
    searched = REPO_ROOT / "experiments" / "results" / "m3_b2_reference_spec.yaml"
    if searched.exists():
        ref = yaml.safe_load(searched.read_text())["reference_spec"]
        assert not in_heldout_spec_box(
            np.array([ref["T_r_max"]]), np.array([ref["OS_max"]]), split_cfg)[0]


def test_heldout_load_intervals_are_inside_single_bins(cfg, split_cfg):
    from gaingen.baselines.gain_table import bin_loads
    n = load_gain_table_config(REPO_ROOT / "configs" / "baselines.yaml").n_bins
    lo, _, hi = bin_loads(cfg, n)
    for a, b in split_cfg.heldout_loads:
        inside = (lo <= a) & (b <= hi)
        assert inside.sum() == 1, f"[{a}, {b}] must sit inside one bin, away from edges"


def test_train_and_validation_do_not_leak_into_heldout(cfg, split_cfg):
    spec_cfg = load_spec_config(REPO_ROOT / "configs" / "specs.yaml", cfg)
    rng = np.random.default_rng(0)
    n = 5000
    J = sample_train_loads(n, cfg, split_cfg, rng)
    s = sample_train_specs(n, spec_cfg, split_cfg, rng)
    assert not np.any(in_heldout_loads(J, split_cfg))
    assert not np.any(in_heldout_spec_box(s.T_r_max, s.OS_max, split_cfg))
    assert np.all((J >= cfg.load.J_L_train_min) & (J <= cfg.load.J_L_train_max))


def test_write_splits_is_seeded_and_sized(cfg, split_cfg, tmp_path):
    spec_cfg = load_spec_config(REPO_ROOT / "configs" / "specs.yaml", cfg)
    a = write_splits(tmp_path, cfg, spec_cfg, split_cfg)
    b = write_splits(tmp_path / "again", cfg, spec_cfg, split_cfg)
    for name, n in split_cfg.n.items():
        da, db = a[name], b[name]
        assert len(da["J_L"]) == n
        np.testing.assert_array_equal(da["J_L"], db["J_L"])
    val = a["validation"]
    assert not np.any(in_heldout_spec_box(val["T_r_max"], val["OS_max"], split_cfg))
    assert not np.any(in_heldout_loads(val["J_L"], split_cfg))
    test_id = a["test_id"]
    assert not np.any(in_heldout_spec_box(test_id["T_r_max"], test_id["OS_max"], split_cfg))
    assert not np.any(in_heldout_loads(test_id["J_L"], split_cfg))
    interior = a["heldout_interior"]
    assert np.all(in_heldout_loads(interior["J_L"], split_cfg))
    specs = a["heldout_specs"]
    assert np.all(in_heldout_spec_box(specs["T_r_max"], specs["OS_max"], split_cfg))
    assert not np.any(in_heldout_loads(specs["J_L"], split_cfg))
    lo, hi = a["extrapolation_lo"]["J_L"], a["extrapolation_hi"]["J_L"]
    assert np.all((lo >= split_cfg.extra_lo[0]) & (lo < split_cfg.extra_lo[1]))
    assert np.all((hi > split_cfg.extra_hi[0]) & (hi <= split_cfg.extra_hi[1]))
