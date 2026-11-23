"""Load-torque feedforward for Part B (brief 4.4). Same rule for every method."""

from __future__ import annotations

import numpy as np

from gaingen.config import Config


def feedforward_current(tau_ext_hat: np.ndarray, cfg: Config) -> np.ndarray:
    """Current (A) that holds a constant output-side torque tau_ext_hat (N·m) at rest.

    The plant adds tau_ext to the load-side torque sum and the motor delivers
    K_t N eta per amp, so the holding current is -tau_ext_hat / (K_t N eta).
    The brief writes the magnitude without the sign. Uses the initial estimate
    only; events after t = 0 do not update it.
    """
    tau = np.asarray(tau_ext_hat, dtype=np.float64)
    return -tau / cfg.plant.torque_per_amp
