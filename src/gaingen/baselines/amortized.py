"""B5 amortized oracle: MLP that maps context to normalized PID actions."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class GainMLP(nn.Module):
    """Same width as the PPO policy MLP. Output is tanh, so actions sit in (-1, 1)."""

    def __init__(self, net_arch: list[int] | tuple[int, ...] = (64, 64), in_dim: int = 5, out_dim: int = 3):
        super().__init__()
        layers: list[nn.Module] = []
        last = in_dim
        for h in net_arch:
            layers.extend([nn.Linear(last, int(h)), nn.Tanh()])
            last = int(h)
        layers.extend([nn.Linear(last, out_dim), nn.Tanh()])
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def predict_actions(model: GainMLP, obs: np.ndarray) -> np.ndarray:
    """Deterministic actions (n, 3) in (-1, 1)."""
    model.eval()
    with torch.no_grad():
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32))
        return model(x).cpu().numpy().astype(np.float64)
