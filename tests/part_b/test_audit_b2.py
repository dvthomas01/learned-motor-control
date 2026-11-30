"""Audit of the B2 required tests (CLAUDE_PART_B.md section 11). See docs/agents/b1_b2_audit.md.

The existing divergence test turns warnings into errors, but the holding-event
helpers run under np.errstate(all="ignore"), so a diverged holding row would
pass that test even if its peak and recovery were computed. These check that
diverged rows never reach the holding-event arithmetic and that unsettled rows
fail whatever the other flags say.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from gaingen.adaptive.criteria import disturbance_pass
from gaingen.adaptive.disturbances import HOLDING, PAYLOAD, TORQUE_STEP, DisturbanceEvent, load_disturbance_config
from gaingen.adaptive.metrics import episode_outcome
from gaingen.config import load_config
from gaingen.metrics import SETTLING_BAND
from gaingen.rewards import load_reward_config
from gaingen.sim import StepResponse
from gaingen.specs import Specs, load_spec_config

ROOT = Path(__file__).resolve().parents[2]
ADAPTIVE_YAML = ROOT / "configs" / "part_b" / "adaptive.yaml"
N = 800  # samples at 1 ms


def _response(y, dt=0.001):
    t = np.arange(y.shape[1]) * dt
    zeros = np.zeros_like(y)
    return StepResponse(t=t, y=y, y_meas=y.copy(), i_cmd=zeros, i_applied=zeros, x_final=np.zeros((len(y), 4)))


def _specs(n):
    return Specs(
        T_r_max=np.full(n, 0.2), T_s_max=np.full(n, 0.1), OS_max=np.full(n, 0.2),
        A=np.full(n, 1.0), e_ss_max=np.full(n, 0.01),
    )


def _configs():
    cfg = load_config(ROOT / "configs" / "plant.yaml")
    spec_cfg = load_spec_config(ROOT / "configs" / "specs.yaml", cfg)
    return load_reward_config(ROOT / "configs" / "rewards.yaml", spec_cfg), load_disturbance_config(ADAPTIVE_YAML)


def _clean():
    y = np.ones(N)
    y[:40] = np.linspace(0.0, 1.0, 40)
    return y


HOLD = DisturbanceEvent(TORQUE_STEP, 0.5, HOLDING, 0.0, 1.0, 0.0, 0.0)


def test_diverged_holding_rows_skip_the_post_event_arithmetic():
    reward, dcfg = _configs()
    y = np.tile(_clean(), (4, 1))
    y[0, 600:] = np.nan        # non-finite after the event
    y[1, 650:] = np.inf
    y[2, 520:] = 50.0          # beyond 10 A
    # Row 3 is a clean holding row, the control: its peak and recovery are computed.
    events = [HOLD, HOLD, DisturbanceEvent(PAYLOAD, 0.5, HOLDING, 0.0, 2.0, 0.0, 0.0), HOLD]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = episode_outcome(_response(y), _specs(4), events, reward, dcfg, np.ones(4, dtype=bool), np.inf)
    np.testing.assert_array_equal(out.diverged, [True, True, True, False])
    np.testing.assert_array_equal(out.passed, [False, False, False, True])
    assert np.all(np.isnan(out.peak_deviation[:3])) and np.all(np.isnan(out.recovery_time[:3]))
    assert out.peak_deviation[3] == 0.0 and np.isfinite(out.recovery_time[3])
    for flag in ("rise_ok", "settle_ok", "overshoot_ok", "e_ss_ok", "peak_ok", "recovery_ok"):
        assert not np.any(getattr(out, flag)[:3]), flag


def test_a_row_diverged_before_the_event_fails_even_though_the_pre_event_record_is_finite():
    reward, dcfg = _configs()
    y = _clean()[None].copy()
    y[0, 100:] = np.nan  # diverged at 0.1 s, before the 0.5 s holding event
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = episode_outcome(_response(y), _specs(1), [HOLD], reward, dcfg, np.ones(1, dtype=bool), np.inf)
    assert out.diverged[0] and not out.passed[0]
    assert np.isnan(out.peak_deviation[0])


def test_unsettled_rows_fail_whatever_the_other_flags_say():
    reward, dcfg = _configs()
    y = np.tile(_clean(), (2, 1))
    y[:, -1] = 1.0 + 3 * SETTLING_BAND  # the whole record ends outside the band
    events = [None, HOLD]
    out = episode_outcome(_response(y), _specs(2), events, reward, dcfg, np.ones(2, dtype=bool), np.inf)
    np.testing.assert_array_equal(out.unsettled, [True, True])
    np.testing.assert_array_equal(out.diverged, [False, False])
    assert not np.any(out.passed) and not np.any(out.settle_ok)
    # Without the unsettled tail both rows pass, so the tail alone decides.
    clean = episode_outcome(_response(np.tile(_clean(), (2, 1))), _specs(2), events, reward, dcfg,
                            np.ones(2, dtype=bool), np.inf)
    np.testing.assert_array_equal(clean.passed, [True, True])
    assert not disturbance_pass(_response(y[1:]), _specs(1), HOLD, reward, dcfg, np.ones(1, dtype=bool), np.inf)[0]
