"""Pass rule for a batch that shares one disturbance event.

Thin wrapper over ``gaingen.adaptive.metrics.episode_outcome``, which holds the
section 5.1 rule. The 2026-11-06 pilot used the earlier version of this file
at commit 416d571, where the caller's stability flag could be the certificate.
"""

from __future__ import annotations

import numpy as np

from gaingen.rewards import RewardConfig
from gaingen.sim import StepResponse
from gaingen.specs import Specs

from gaingen.adaptive.disturbances import DisturbanceConfig, DisturbanceEvent
from gaingen.adaptive.metrics import episode_outcome


def disturbance_pass(
    resp: StepResponse,
    specs: Specs,
    event: DisturbanceEvent | None,
    reward_cfg: RewardConfig,
    dcfg: DisturbanceConfig,
    stable: np.ndarray,
    i_max: float,
) -> np.ndarray:
    """Boolean pass flags, shape (batch,). stable: per-segment frozen check per row."""
    events = [event] * len(resp.y)
    return episode_outcome(resp, specs, events, reward_cfg, dcfg, stable, i_max).passed
