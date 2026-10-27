"""Baseline tuning loads and specs must stay in the training region (Dami 2026-10-27)."""

import numpy as np
import yaml

from gaingen.baselines.gain_table import (
    bin_loads,
    bin_tuning_loads,
    load_gain_table_config,
    search_loads,
    training_load_grid,
)
from gaingen.splits import (
    DEFAULT_EVAL_PATH,
    in_extrapolation,
    in_heldout_load_interior,
    in_heldout_loads,
    in_heldout_spec_box,
    load_split_config,
)
from tests.conftest import REPO_ROOT


def test_heldout_bin_replaces_center_with_interval_endpoints(cfg):
    split = load_split_config()
    n = load_gain_table_config().n_bins
    lo, center, hi = bin_loads(cfg, n)
    loads = bin_tuning_loads(cfg, n, split)
    overlapped = 0
    for b, pts in enumerate(loads):
        hits = [iv for iv in split.heldout_loads if lo[b] <= iv[1] and iv[0] <= hi[b]]
        if hits:
            overlapped += 1
            for hlo, hhi in hits:
                assert hlo in pts and hhi in pts
            assert center[b] not in pts
            assert lo[b] in pts and hi[b] in pts
            assert len(pts) == 2 + 2 * len(hits)
        else:
            np.testing.assert_allclose(pts, [lo[b], center[b], hi[b]])
    assert overlapped == len(split.heldout_loads)


def test_no_baseline_tuning_or_search_load_is_held_out_or_extrapolated(cfg):
    split = load_split_config()
    g = load_gain_table_config()
    loads = np.concatenate([
        np.concatenate(bin_tuning_loads(cfg, g.n_bins, split)),
        search_loads(cfg, g.n_bins, split),
        np.array([cfg.load.J_L_nominal]),
        training_load_grid(cfg, split, g.check_reference_loads),
    ])
    assert not np.any(in_heldout_load_interior(loads, split))
    assert not np.any(in_extrapolation(loads, split))
    assert np.all((loads >= cfg.load.J_L_train_min) & (loads <= cfg.load.J_L_train_max))


def test_no_baseline_tuning_spec_is_in_the_heldout_box():
    split_cfg = load_split_config()
    g = load_gain_table_config()
    assert not in_heldout_spec_box(np.array([g.T_r_start]), np.array([g.OS_max]), split_cfg)[0]
    searched = REPO_ROOT / "experiments" / "results" / "m3_b2_reference_spec.yaml"
    if searched.exists():
        ref = yaml.safe_load(searched.read_text())["reference_spec"]
        assert not in_heldout_spec_box(np.array([ref["T_r_max"]]), np.array([ref["OS_max"]]), split_cfg)[0]


def test_training_load_grid_stays_in_the_training_region(cfg):
    split = load_split_config(DEFAULT_EVAL_PATH)
    grid = training_load_grid(cfg, split, 50)
    assert len(grid) == 50
    assert np.all(np.diff(grid) > 0)
    assert not np.any(in_heldout_loads(grid, split))
    assert not np.any(in_extrapolation(grid, split))
