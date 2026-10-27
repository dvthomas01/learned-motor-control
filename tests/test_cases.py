import numpy as np
import pytest

from gaingen.cases import band_entry_time, near_reference_cases, random_cases
from gaingen.specs import Specs, is_feasible, load_spec_config
from tests.conftest import REPO_ROOT


@pytest.fixture
def spec_cfg(cfg):
    return load_spec_config(REPO_ROOT / "configs" / "specs.yaml", cfg)


def test_random_cases_are_seeded_and_feasible(cfg, spec_cfg):
    a = random_cases(cfg, spec_cfg, 50, seed=0)
    b = random_cases(cfg, spec_cfg, 50, seed=0)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x if not isinstance(x, Specs) else x.A, y if not isinstance(y, Specs) else y.A)
    specs, loads, seeds = a
    assert np.all(is_feasible(specs, spec_cfg))
    assert np.all((loads >= cfg.load.J_L_train_min) & (loads <= cfg.load.J_L_train_max))
    assert seeds.shape == (50,)


def test_near_reference_cases_stay_within_factor(cfg, spec_cfg):
    ref = {"T_r_max": 0.133, "T_s_max": 0.4, "OS_max": 0.13, "A": 0.57}
    specs, loads, _ = near_reference_cases(ref, cfg, spec_cfg, 100, 1.25, np.random.default_rng(0))
    for k, v in ref.items():
        x = getattr(specs, k)
        assert np.all((x >= v / 1.25 - 1e-12) & (x <= v * 1.25 + 1e-12))
    assert np.all(specs.T_s_max >= spec_cfg.settle_to_rise_ratio * specs.T_r_max)
    np.testing.assert_allclose(specs.e_ss_max, spec_cfg.e_ss_fraction * specs.A)


def test_band_entry_time():
    t = np.arange(6) * 0.1
    y = np.array([0.0, 0.5, 1.2, 0.995, 1.001, 1.0])
    assert band_entry_time(t, y, 1.0, 0.01) == pytest.approx(0.3)
    assert band_entry_time(t, np.ones(6), 1.0, 0.01) == 0.0
    assert band_entry_time(t, np.full(6, 0.5), 1.0, 0.01) == np.inf
