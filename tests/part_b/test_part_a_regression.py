"""Part A stays reproducible on every Part B commit."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from gaingen.config import load_config
from gaingen.controller import gains_from_normalized
from gaingen.env import normalize_context, score_gains
from gaingen.rewards import load_reward_config
from gaingen.specs import Specs, load_spec_config
from tests.test_plant_features import (
    LOSSLESS_HASH,
    PASSIVE_HASH,
    STEP_I_HASH,
    STEP_X_HASH,
    STEP_Y_HASH,
    test_flag_off_energy_fingerprints_match_m0,
    test_flag_off_step_response_fingerprint,
)

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_SEED = 20261123
SAMPLE_PER_SPLIT = 40
# Graded seed 0 pass bits on the sampled cases, in sampling order. Copied from
# experiments/results/m6_b3_fixed/<split>_passes.npz and rescored live below.
SAMPLE_BITS = {
    "test_id": "1000100110011110010111110011001100000011",
    "heldout_interior": "1110111111011101101101101000000100010000",
    "heldout_specs": "1001011001100000000110010110010001111010",
    "extrapolation_lo": "1111011111110111111111111111111101111111",
    "extrapolation_hi": "0000000000010000000000000000000000000010",
}

FILE_HASHES = {
    "experiments/splits/sumitomo_final/extrapolation_hi.npz": "4e2c6f1c29cff1becf91244142ae131b91ba6dced8737270c712a1dc8e0f1f04",
    "experiments/splits/sumitomo_final/extrapolation_lo.npz": "8b5e2788be794a7e84c702c4864e6883ad65b13aeee2c36c88d8e44545b25e4e",
    "experiments/splits/sumitomo_final/heldout_interior.npz": "a83774c4aa107b1c2ea742ed597be358212dd0b717b8b28b0f8ba07f9d19c3e3",
    "experiments/splits/sumitomo_final/heldout_specs.npz": "12f29c4e1be1c2243e42d39bfd8b497f954cc07ddf65fed05ccc8b5f3602cf2d",
    "experiments/splits/sumitomo_final/test_id.npz": "d5d14aea6c4efa1798076d50788ab839e71083a397afd4bf7a47330bb230dfd1",
    "experiments/splits/sumitomo_final/validation.npz": "9895c2bffbdb907f88a5fad85bab31ea6cd63c37f6374df4af48a6a917486e8d",
    "experiments/results/oracle_tags_sumitomo_final/extrapolation_hi.csv": "16e52aa8e9c795f90cbad20e9a0ba8d7832eb9d57c94a88f0138a9d2417efecf",
    "experiments/results/oracle_tags_sumitomo_final/extrapolation_lo.csv": "e591b79759b933c1f6275d70981593ba75a1c0fe768f5c175aff9b8819825291",
    "experiments/results/oracle_tags_sumitomo_final/heldout_interior.csv": "fe21326080b4d5294b36923807e7f18af25a743f1e9d4a28ae060eb6b94cec36",
    "experiments/results/oracle_tags_sumitomo_final/heldout_specs.csv": "3d790313bcb469f893a3aa3d89032dabfa5140ceb471ba69bc811aa7f24e012b",
    "experiments/results/oracle_tags_sumitomo_final/test_id.csv": "c707d49f87d2dc84d1f9d31c4d70ed6bc236c6841276228e58ca09fe769fcd83",
    "experiments/results/oracle_tags_sumitomo_final/validation.csv": "eed32c6dfa467c4f941dbb1967bff630f0bf9f3a33e6a3059d9dd56c88148dcb",
    "experiments/results/m6_b3_fixed/test_id_passes.npz": "91573b4aa51f504d93ea8887952c5430737abadcc8edecbffe28aa241d8c826f",
    "experiments/results/m6_b3_fixed/heldout_interior_passes.npz": "e86147e17c5f78459e6158b2a3752c4849882f6d9ae0d0e9a09cccf20681e1b2",
    "experiments/results/m6_b3_fixed/heldout_specs_passes.npz": "aefda42975932e07c1b880d18ee5002b5ad42cc5167e388d3335d3ec10df6a52",
    "experiments/results/m6_b3_fixed/extrapolation_lo_passes.npz": "7d8c6b78dee88faac1fd47f4a24c1c74cd84eb8d2e278000c621f1a883add3b6",
    "experiments/results/m6_b3_fixed/extrapolation_hi_passes.npz": "476d75988927ffb4998d1533ac1407f48f3080ed1ef90b26cb539ef514736fdd",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_step_response_fingerprints_match_part_a(cfg):
    assert LOSSLESS_HASH == "1de222165d2aba86"
    assert PASSIVE_HASH == "3a98bd4695fb71f5"
    assert (STEP_Y_HASH, STEP_X_HASH, STEP_I_HASH) == (
        "f7305831a61b058c", "f2ff427dd73d1eae", "4f5f936f490b6ab5",
    )
    test_flag_off_energy_fingerprints_match_m0(cfg)
    test_flag_off_step_response_fingerprint(cfg)


def test_split_tag_and_saved_outcome_hashes():
    for relative, digest in FILE_HASHES.items():
        assert _sha256(ROOT / relative) == digest


def test_fixed_m6_sample_reproduces():
    """200 M6 per-case outcomes, 40 from each test split, graded seed 0."""
    cfg = load_config(ROOT / "configs/plant_sumitomo_final.yaml")
    spec_cfg = load_spec_config(ROOT / "configs/specs_sumitomo_final.yaml", cfg)
    reward = load_reward_config(ROOT / "configs/rewards.yaml", spec_cfg)
    model = PPO.load(ROOT / "experiments/results/m4_sumitomo_final/graded/seed0/best.zip", device="cpu")
    rng = np.random.default_rng(SAMPLE_SEED)
    checked = 0
    for name, bits in SAMPLE_BITS.items():
        split = np.load(ROOT / f"experiments/splits/sumitomo_final/{name}.npz")
        saved = np.load(ROOT / f"experiments/results/m6_b3_fixed/{name}_passes.npz")
        index = np.sort(rng.choice(len(split["J_L"]), size=SAMPLE_PER_SPLIT, replace=False))
        expected = np.array([int(c) for c in bits])
        assert np.array_equal(saved["graded"][0, index].astype(int), expected), name
        specs = Specs(
            T_r_max=split["T_r_max"][index], T_s_max=split["T_s_max"][index],
            OS_max=split["OS_max"][index], A=split["A"][index],
            e_ss_max=split["e_ss_max"][index],
        )
        J = split["J_L"][index]
        tau = split["tau_ext"][index]
        obs = normalize_context(specs, J, spec_cfg, cfg, tau_ext_hat=tau)
        actions, _ = model.policy.predict(obs, deterministic=True)
        gains = gains_from_normalized(np.asarray(actions, dtype=np.float64), cfg.gain_ranges)
        passed = score_gains(cfg, reward, specs, J, gains, reward_kind="spec", tau_ext=tau)[5]
        assert np.array_equal(np.asarray(passed, dtype=int), expected), name
        checked += len(index)
    assert checked == 200
