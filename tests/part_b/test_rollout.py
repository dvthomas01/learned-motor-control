"""A constant error-law matches one fixed-gain rollout, including the controller state."""

from __future__ import annotations

import numpy as np

from gaingen.adaptive.certificate import load_certificate_config
from gaingen.adaptive.disturbances import DURING_MOVE, TORQUE_STEP, DisturbanceEvent, load_disturbance_config
from gaingen.adaptive.rollout import rollout_fixed, rollout_law
from gaingen.config import load_config
from gaingen.controller import normalized_from_gains
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_zero_slope_law_matches_fixed_gains(cfg):
    gains = np.array([32.0, 95.0, 2.1])
    action = np.concatenate([
        normalized_from_gains(gains.reshape(1, 3), cfg.gain_ranges)[0],
        np.zeros(2),
    ])
    event = DisturbanceEvent(TORQUE_STEP, 0.3, DURING_MOVE, 0.0, 1.0, 0.0, 0.0)
    dcfg = load_disturbance_config(ROOT / "configs" / "part_b" / "adaptive.yaml")
    cert = load_certificate_config(ROOT / "configs" / "part_b" / "adaptive.yaml")
    fixed = rollout_fixed(gains, 0.05, 0.4, 0.0, event, cfg)
    law, _, intervened = rollout_law(
        action, 0.05, 0.4, 0.2, 0.0, event, cfg,
        dcfg.decision_period, 1.5, project=True, cert=cert,
    )
    np.testing.assert_allclose(law.y, fixed.y, rtol=0.0, atol=1e-9)
    assert intervened == 0
