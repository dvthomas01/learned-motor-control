import numpy as np
import platform
import pytest
import torch

from gaingen.baselines.amortized import GainMLP, predict_actions


def _torch_ok() -> bool:
    if platform.machine() != "arm64":
        return False
    try:
        torch.as_tensor(np.zeros(1, dtype=np.float32))
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _torch_ok(), reason="arm64 torch required")
def test_gain_mlp_output_in_unit_box():
    torch.manual_seed(0)
    m = GainMLP([64, 64])
    obs = np.zeros((8, 5), dtype=np.float32)
    a = predict_actions(m, obs)
    assert a.shape == (8, 3)
    assert np.all(np.abs(a) <= 1.0)
