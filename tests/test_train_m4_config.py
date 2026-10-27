from pathlib import Path

import yaml

from tests.conftest import REPO_ROOT


def test_m4_config_is_the_approved_budget():
    raw = yaml.safe_load((REPO_ROOT / "configs" / "train_m4.yaml").read_text())
    assert raw["seeds"] == [0, 1, 2, 3, 4]
    assert raw["variants"] == ["pass_fail", "graded"]
    assert raw["n_envs"] == 64
    assert raw["n_steps"] == 8
    assert raw["n_envs"] * raw["n_steps"] == 512
    assert raw["total_timesteps"] == 250000
    assert raw["eval_every"] == 10000
    assert raw["ent_coef"] == 0.01
    assert raw["net_arch"] == [64, 64]
    assert Path(raw["out_dir"]).parts[0] == "experiments"
