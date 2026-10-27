import numpy as np

from gaingen.env import GainGenEnv
from gaingen.splits import in_extrapolation, in_heldout_loads, in_heldout_spec_box, load_split_config
from gaingen.vec_env import GainGenVecEnv


def test_env_training_draws_stay_in_the_training_region(cfg):
    split = load_split_config()
    env = GainGenEnv(cfg=cfg)
    J, Tr, OS = [], [], []
    for i in range(400):
        _, info = env.reset(seed=i)
        J.append(info["J_L"])
        Tr.append(float(info["specs"].T_r_max[0]))
        OS.append(float(info["specs"].OS_max[0]))
    J, Tr, OS = np.array(J), np.array(Tr), np.array(OS)
    assert not np.any(in_heldout_loads(J, split))
    assert not np.any(in_extrapolation(J, split))
    assert not np.any(in_heldout_spec_box(Tr, OS, split))
    assert np.all((J >= cfg.load.J_L_train_min) & (J <= cfg.load.J_L_train_max))


def test_vec_env_training_draws_stay_in_the_training_region(cfg):
    split = load_split_config()
    vec = GainGenVecEnv(n_envs=32, cfg=cfg)
    vec.reset(seed=7)
    loads, tr, os_ = [vec._J_L.copy()], [vec._specs.T_r_max.copy()], [vec._specs.OS_max.copy()]
    for _ in range(20):
        vec.step(np.zeros((32, 3), dtype=np.float32))
        loads.append(vec._J_L.copy())
        tr.append(vec._specs.T_r_max.copy())
        os_.append(vec._specs.OS_max.copy())
    J = np.concatenate(loads)
    Tr = np.concatenate(tr)
    OS = np.concatenate(os_)
    assert not np.any(in_heldout_loads(J, split))
    assert not np.any(in_extrapolation(J, split))
    assert not np.any(in_heldout_spec_box(Tr, OS, split))
    assert np.all((J >= cfg.load.J_L_train_min) & (J <= cfg.load.J_L_train_max))
