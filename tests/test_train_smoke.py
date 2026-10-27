import numpy as np
import pytest

import platform

from gaingen.train import load_train_config, smoke


def _torch_accepts_numpy2() -> bool:
    # x86_64 torch 2.2.2 aborts on import against NumPy 2; don't even import it.
    if platform.machine() != "arm64":
        return False
    try:
        import torch
        torch.as_tensor(np.zeros(1, dtype=np.float32))
        return True
    except Exception:
        return False


def test_train_config_is_a_smoke_budget():
    t = load_train_config()
    assert t["total_timesteps"] == 64
    assert t["n_steps"] * t["n_envs"] > 1
    assert t["reward"] == "spec"


@pytest.mark.skipif(
    not _torch_accepts_numpy2(),
    reason="torch on this Python is built against NumPy 1.x; plant stack needs NumPy 2.3",
)
def test_ppo_smoke_completes_one_update(cfg, tmp_path):
    t = dict(load_train_config())
    t["tensorboard_log"] = None
    t["n_steps"] = 64
    t["batch_size"] = 64
    t["total_timesteps"] = 2048
    out = smoke(t, cfg, save_path=tmp_path / "ppo_smoke")
    assert out["total_timesteps"] == 2048
    assert out["n_envs"] == t["n_envs"]
    assert (tmp_path / "ppo_smoke.zip").exists()
