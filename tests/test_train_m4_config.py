from pathlib import Path

import yaml

from tests.conftest import REPO_ROOT


SHARED_PPO_KEYS = (
    "seeds", "variants", "n_envs", "n_steps", "batch_size", "n_epochs",
    "learning_rate", "gamma", "gae_lambda", "ent_coef", "vf_coef",
    "max_grad_norm", "clip_range", "policy", "net_arch", "reward",
)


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


def test_m4_3m_config_scales_eval_and_early_stop_only():
    m4 = yaml.safe_load((REPO_ROOT / "configs" / "train_m4.yaml").read_text())
    m3m = yaml.safe_load((REPO_ROOT / "configs" / "train_m4_3m.yaml").read_text())
    for k in SHARED_PPO_KEYS:
        assert m3m[k] == m4[k], k
    assert m3m["total_timesteps"] == 3_000_000
    assert m3m["eval_every"] == 50_000
    assert m3m["min_timesteps"] == 1_000_000
    assert m3m["early_stop_patience"] == 600_000
    assert Path(m3m["out_dir"]).parts[-1] == "m4_3m"
    assert float(m3m["log_std_init"]) == -1.0


def test_m4_sumitomo_config_matches_3m_except_out_dir():
    m3m = yaml.safe_load((REPO_ROOT / "configs" / "train_m4_3m.yaml").read_text())
    su = yaml.safe_load((REPO_ROOT / "configs" / "train_m4_sumitomo.yaml").read_text())
    skip = {"out_dir", "tensorboard_log"}
    for k, v in m3m.items():
        if k in skip:
            continue
        assert su[k] == v, k
    assert Path(su["out_dir"]).parts[-1] == "m4_sumitomo"


def test_torque_rerun_configs_match_3m_except_out_dir():
    m3m = yaml.safe_load((REPO_ROOT / "configs" / "train_m4_3m.yaml").read_text())
    expected = {
        "train_m4_sumitomo_final.yaml": "m4_sumitomo_final",
        "train_m4_current_torque.yaml": "m4_current_torque",
    }
    for name, out in expected.items():
        raw = yaml.safe_load((REPO_ROOT / "configs" / name).read_text())
        for k, v in m3m.items():
            if k == "out_dir":
                continue
            assert raw[k] == v, (name, k)
        assert Path(raw["out_dir"]).parts[-1] == out


def test_b3_config_matches_3m_ppo_and_declares_six_settings():
    m3m = yaml.safe_load((REPO_ROOT / "configs" / "train_m4_3m.yaml").read_text())
    b3 = yaml.safe_load((REPO_ROOT / "configs" / "train_b3.yaml").read_text())
    for k in SHARED_PPO_KEYS:
        if k in ("variants", "reward"):
            continue
        assert b3[k] == m3m[k], k
    assert b3["log_std_init"] == m3m["log_std_init"]
    assert b3["reward"] == "hand_shaped"
    assert len(b3["weight_grid"]) <= 6
    assert b3["tune_timesteps"] == 1_000_000
    names = [s["name"] for s in b3["weight_grid"]]
    assert names[0] == "default"
    assert len(names) == len(set(names))


def test_primary_b3_config_keeps_the_declared_grid():
    b3 = yaml.safe_load((REPO_ROOT / "configs" / "train_b3.yaml").read_text())
    primary = yaml.safe_load((REPO_ROOT / "configs" / "train_b3_sumitomo_final.yaml").read_text())
    assert primary["weight_grid"] == b3["weight_grid"]
    assert primary["tune_timesteps"] == b3["tune_timesteps"]
    assert primary["reward"] == "hand_shaped"
    assert Path(primary["out_dir"]).parts[-1] == "b3_sumitomo_final"
    assert Path(primary["tune_out_dir"]).parts[-1] == "b3_tune_sumitomo_final"


def test_b3_fixed_grid_adds_unit_steady_state_weight_and_keeps_b3():
    b3 = yaml.safe_load((REPO_ROOT / "configs" / "train_b3_sumitomo_final.yaml").read_text())
    fixed = yaml.safe_load((REPO_ROOT / "configs" / "train_b3_fixed_sumitomo_final.yaml").read_text())
    assert b3["reward"] == "hand_shaped"
    assert fixed["reward"] == "hand_shaped_fixed"
    assert len(fixed["weight_grid"]) == len(b3["weight_grid"]) == 6
    for old, new in zip(b3["weight_grid"], fixed["weight_grid"]):
        assert new["name"] == old["name"]
        assert new["w_ss"] == 1.0
        assert {k: new[k] for k in ("w_iae", "w_os", "w_ts")} == {k: old[k] for k in ("w_iae", "w_os", "w_ts")}
    assert fixed["log_std_init"] == -1.0
    assert fixed["tune_timesteps"] == 1_000_000
    assert fixed["total_timesteps"] == 3_000_000
    assert Path(fixed["out_dir"]).parts[-1] == "b3_fixed_sumitomo_final"
