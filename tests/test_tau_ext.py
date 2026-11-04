"""Load-torque observation, B2 grid, split storage, and the tagging protocol.

`load_torque` is set with object.__setattr__ on a frozen Config so these tests
run before Config grows the field. Production code reads it with
getattr(cfg, "load_torque", None).
"""

import ast
import copy
import importlib.util
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gaingen.baselines.gain_table import (
    b2_torque_grid,
    bin_tuning_loads,
    build_table,
    expand_load_torque_cases,
)
from gaingen.baselines.oracle import (
    OracleBudget,
    X0_LIMIT,
    evaluate,
    load_oracle_config,
    rule_action,
)
from gaingen.controller import gains_from_normalized, normalized_from_gains
from gaingen.env import (
    MIN_LOAD_ESTIMATE_RATIO,
    GainGenEnv,
    estimate_torque,
    normalize_context,
    rated_output_torque,
    sample_tau_ext,
    score_gains,
)
from gaingen.metrics import metrics_from_response
from gaingen.rewards import load_reward_config, spec_reward
from gaingen.sim import simulate_step
from gaingen.specs import Specs, load_spec_config
from gaingen.splits import load_split_config, write_splits
from gaingen.stability import closed_loop_radii, is_stable
from gaingen.vec_env import GainGenVecEnv, sb3_vec_env
from tests.conftest import REPO_ROOT

I_RATED = 2.0  # A
FRACTION_MAX = 0.3


def _with_torque(cfg, I_rated=I_RATED, fraction_max=FRACTION_MAX):
    twin = copy.copy(cfg)
    object.__setattr__(twin, "load_torque", SimpleNamespace(I_rated=I_rated, fraction_max=fraction_max))
    return twin


def _one_spec(T_r=0.2, T_s=0.5, OS=0.2, A=0.5):
    return Specs(
        T_r_max=np.array([T_r]), T_s_max=np.array([T_s]), OS_max=np.array([OS]),
        A=np.array([A]), e_ss_max=np.array([0.01 * A]),
    )


def _repeat(specs, n):
    return Specs(**{k: np.repeat(v, n) for k, v in vars(specs).items()})


def _gains(cfg):
    return gains_from_normalized(np.zeros((1, 3)), cfg.gain_ranges)


def _protocol():
    path = REPO_ROOT / "scripts" / "tag_oracle_protocol.py"
    name = "tag_oracle_protocol"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    # dataclass() looks the module up in sys.modules while the file executes.
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------- feature off ----------

def test_feature_off_observation_is_five_and_vec_matches(cfg):
    specs = _one_spec()
    env = GainGenEnv(cfg=cfg)
    assert env.observation_space.shape == (5,)
    obs, info = env.reset(options={"specs": specs, "J_L": 0.05})
    assert obs.shape == (5,) and obs.dtype == np.float32
    assert "tau_ext" not in info

    vec = GainGenVecEnv(n_envs=2, cfg=cfg)
    vobs = vec.reset(options={"specs": _repeat(specs, 2), "J_L": np.array([0.05, 0.08])})
    assert vobs.shape == (2, 5) and vobs.dtype == np.float32
    np.testing.assert_array_equal(obs, vobs[0])

    wrapped = sb3_vec_env(2, cfg=cfg)
    assert wrapped.observation_space.shape == (5,)


def test_feature_off_normalize_context_stays_five(cfg):
    specs = _one_spec()
    spec_cfg = load_spec_config(REPO_ROOT / "configs" / "specs.yaml", cfg)
    obs = normalize_context(specs, np.array([0.05]), spec_cfg, cfg)
    assert obs.shape == (1, 5)
    extra = normalize_context(specs, np.array([0.05]), spec_cfg, cfg, tau_ext_hat=np.array([0.1]))
    assert extra.shape == (1, 5)
    np.testing.assert_array_equal(obs, extra)


def test_feature_off_score_gains_reward_unchanged(cfg):
    spec_cfg = load_spec_config(REPO_ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(REPO_ROOT / "configs" / "rewards.yaml", spec_cfg)
    specs = _one_spec()
    J = np.array([cfg.load.J_L_nominal])
    gains = _gains(cfg)
    resp = simulate_step(gains, J, specs.A, cfg)
    m = metrics_from_response(resp, specs.A, cfg)
    stable = is_stable(closed_loop_radii(cfg, J, gains), cfg)
    expected = spec_reward(m, specs, rcfg, stable=stable)

    plain = score_gains(cfg, rcfg, specs, J, gains)
    with_none = score_gains(cfg, rcfg, specs, J, gains, tau_ext=None)
    assert plain[3][0] == pytest.approx(expected[0], abs=0)
    assert with_none[3][0] == pytest.approx(expected[0], abs=0)
    np.testing.assert_array_equal(plain[1].full, with_none[1].full)
    np.testing.assert_array_equal(plain[1].pd, with_none[1].pd)


def test_evaluate_tau_ext_none_matches_omitted(cfg):
    spec_cfg = load_spec_config(REPO_ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(REPO_ROOT / "configs" / "rewards.yaml", spec_cfg)
    actions = np.zeros((2, 3))
    loads = np.array([0.02, 0.2])
    specs = _one_spec()
    a = evaluate(actions, specs, loads, cfg, rcfg, 1.0)
    b = evaluate(actions, specs, loads, cfg, rcfg, 1.0, tau_ext=None)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[2].full, b[2].full)


# ---------- feature on: observation and sampling ----------

def test_rated_output_torque_formula_and_merge_comment(cfg):
    on = _with_torque(cfg)
    got = rated_output_torque(on)
    expect = cfg.plant.K_t * I_RATED * cfg.plant.N * cfg.plant.eta
    assert got == pytest.approx(expect)
    import inspect
    assert "gaingen.config.rated_output_torque" in inspect.getsource(rated_output_torque)


def test_feature_on_sixth_observation_is_normalized_torque(cfg):
    on = _with_torque(cfg)
    tau_max = FRACTION_MAX * rated_output_torque(on)
    specs = _one_spec()
    spec_cfg = load_spec_config(REPO_ROOT / "configs" / "specs.yaml", on)
    hat = np.array([0.5 * tau_max])
    obs = normalize_context(specs, np.array([0.05]), spec_cfg, on, tau_ext_hat=hat)
    assert obs.shape == (1, 6)
    assert obs[0, 5] == pytest.approx(0.5)
    neg = normalize_context(specs, np.array([0.05]), spec_cfg, on, tau_ext_hat=np.array([-tau_max]))
    assert neg[0, 5] == pytest.approx(-1.0)
    off = normalize_context(specs, np.array([0.05]), spec_cfg, cfg)
    np.testing.assert_array_equal(obs[0, :5], off[0])

    env = GainGenEnv(cfg=on, torque_noise_std=0.0)
    assert env.observation_space.shape == (6,)
    eobs, info = env.reset(options={"specs": specs, "J_L": 0.05, "tau_ext": float(hat[0])})
    assert eobs.shape == (6,)
    assert eobs[5] == pytest.approx(0.5)
    assert info["tau_ext"] == pytest.approx(float(hat[0]))
    assert info["tau_ext_hat"] == pytest.approx(info["tau_ext"])

    vec = GainGenVecEnv(n_envs=1, cfg=on, torque_noise_std=0.0)
    vobs = vec.reset(options={
        "specs": specs, "J_L": np.array([0.05]), "tau_ext": np.array([float(hat[0])]),
    })
    np.testing.assert_array_equal(eobs, vobs[0])
    wrapped = sb3_vec_env(1, cfg=on, torque_noise_std=0.0)
    assert wrapped.observation_space.shape == (6,)


def test_noise_zero_copies_true_torque(cfg):
    on = _with_torque(cfg)
    env = GainGenEnv(cfg=on, torque_noise_std=0.0)
    for seed in range(20):
        _, info = env.reset(seed=seed)
        assert info["tau_ext_hat"] == info["tau_ext"]


def test_torque_estimate_uses_load_estimate_ratio(cfg):
    rng = np.random.default_rng(2)
    tau = np.array([0.4, -0.3])
    hat = estimate_torque(tau, 0.1, rng)
    z = np.random.default_rng(2).standard_normal(2)
    ratio = np.maximum(1.0 + 0.1 * z, MIN_LOAD_ESTIMATE_RATIO)
    np.testing.assert_allclose(hat, tau * ratio)

    quiet = np.random.default_rng(1)
    copied = estimate_torque(tau, 0.0, quiet)
    np.testing.assert_array_equal(copied, tau)
    fresh = np.random.default_rng(1)
    np.testing.assert_array_equal(quiet.random(4), fresh.random(4))


def test_sampling_stays_inside_tau_max_and_uses_both_signs(cfg):
    on = _with_torque(cfg)
    tau_max = FRACTION_MAX * rated_output_torque(on)
    rng = np.random.default_rng(7)
    drawn = sample_tau_ext(400, on, np.random.default_rng(7))
    frac = rng.uniform(0.0, FRACTION_MAX, 400)
    sign = np.where(rng.random(400) < 0.5, -1.0, 1.0)
    np.testing.assert_allclose(drawn, sign * frac * rated_output_torque(on))
    assert np.all(np.abs(drawn) <= tau_max + 1e-12)
    assert np.any(drawn > 0) and np.any(drawn < 0)

    env = GainGenEnv(cfg=on, torque_noise_std=0.0)
    taus = np.array([env.reset(seed=s)[1]["tau_ext"] for s in range(80)])
    assert np.all(np.abs(taus) <= tau_max + 1e-12)
    assert np.any(taus > 0) and np.any(taus < 0)
    vec = GainGenVecEnv(n_envs=64, cfg=on, torque_noise_std=0.0, seed=3)
    vec.reset()
    batch = vec._tau_ext
    assert batch.shape == (64,)
    assert np.all(np.abs(batch) <= tau_max + 1e-12)
    assert np.any(batch > 0) and np.any(batch < 0)


def test_normalize_context_requires_torque_when_feature_is_on(cfg):
    on = _with_torque(cfg)
    spec_cfg = load_spec_config(REPO_ROOT / "configs" / "specs.yaml", on)
    with pytest.raises(ValueError, match="tau_ext_hat"):
        normalize_context(_one_spec(), np.array([0.05]), spec_cfg, on)


# ---------- calls that need simulate_step(..., tau_ext=) ----------

def test_score_gains_forwards_nonzero_tau_ext(cfg):
    """tau_ext is N·m on the output side. Needs simulate_step's tau_ext argument."""
    spec_cfg = load_spec_config(REPO_ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(REPO_ROOT / "configs" / "rewards.yaml", spec_cfg)
    reward = score_gains(cfg, rcfg, _one_spec(), np.array([0.05]), _gains(cfg), tau_ext=np.array([0.02]))[3]
    assert reward.shape == (1,)


def test_evaluate_forwards_nonzero_tau_ext(cfg):
    spec_cfg = load_spec_config(REPO_ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(REPO_ROOT / "configs" / "rewards.yaml", spec_cfg)
    obj, _, _ = evaluate(np.zeros((1, 3)), _one_spec(), np.array([0.05]), cfg, rcfg, 1.0, tau_ext=np.array([0.02]))
    assert obj.shape == (1, 1)


def test_env_step_passes_true_torque(cfg):
    on = _with_torque(cfg)
    env = GainGenEnv(cfg=on, torque_noise_std=0.0)
    env.reset(options={"specs": _one_spec(), "J_L": 0.05, "tau_ext": 0.01})
    _, reward, terminated, truncated, info = env.step(np.zeros(3, dtype=np.float32))
    assert terminated and not truncated
    assert isinstance(reward, float)
    assert info["tau_ext"] == pytest.approx(0.01)


def test_vec_env_step_passes_true_torque(cfg):
    on = _with_torque(cfg)
    vec = GainGenVecEnv(n_envs=2, cfg=on, torque_noise_std=0.0)
    vec.reset(options={
        "specs": _repeat(_one_spec(), 2),
        "J_L": np.array([0.05, 0.06]),
        "tau_ext": np.array([0.01, -0.02]),
    })
    _, rewards, dones, infos = vec.step(np.zeros((2, 3), dtype=np.float32))
    assert rewards.shape == (2,) and np.all(dones)
    assert infos[0]["tau_ext"] == pytest.approx(0.01)
    assert infos[1]["tau_ext"] == pytest.approx(-0.02)


# ---------- B2 ----------

def test_b2_torque_grid_absent_when_off_and_three_fractions_when_on(cfg):
    split = load_split_config()
    off_loads = bin_tuning_loads(cfg, 10, split)
    assert b2_torque_grid(cfg) is None
    same, tau = expand_load_torque_cases(cfg, off_loads[0])
    np.testing.assert_array_equal(same, off_loads[0])
    assert tau is None

    on = _with_torque(cfg)
    on_loads = bin_tuning_loads(on, 10, split)
    for a, b in zip(off_loads, on_loads):
        np.testing.assert_array_equal(a, b)
    rated = cfg.plant.K_t * I_RATED * cfg.plant.N * cfg.plant.eta
    grid = b2_torque_grid(on)
    np.testing.assert_allclose(grid, np.array([-FRACTION_MAX, 0.0, FRACTION_MAX]) * rated)
    expanded, taus = expand_load_torque_cases(on, off_loads[0])
    np.testing.assert_array_equal(expanded, np.repeat(off_loads[0], 3))
    np.testing.assert_allclose(taus, np.tile(grid, len(off_loads[0])))


def test_build_table_crosses_loads_with_torque_only_when_on(cfg, monkeypatch):
    spec_cfg = load_spec_config(REPO_ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(REPO_ROOT / "configs" / "rewards.yaml", spec_cfg)
    specs = _one_spec()
    calls = []

    def fake_tune(specs_arg, loads, *args, **kwargs):
        calls.append((np.asarray(loads, dtype=float).copy(), kwargs.get("tau_ext")))
        return SimpleNamespace(gains=np.ones(3))

    monkeypatch.setattr("gaingen.baselines.gain_table.tune", fake_tune)
    split = load_split_config()
    pts = bin_tuning_loads(cfg, 2, split)
    build_table(cfg, spec_cfg, rcfg, 1.0, OracleBudget(4, 1, 1, 0.3), specs, 2, np.random.default_rng(0))
    assert len(calls) == 2
    for got, expect in zip(calls, pts):
        np.testing.assert_array_equal(got[0], expect)
        assert got[1] is None

    calls.clear()
    on = _with_torque(cfg)
    build_table(on, spec_cfg, rcfg, 1.0, OracleBudget(4, 1, 1, 0.3), specs, 2, np.random.default_rng(0))
    grid = b2_torque_grid(on)
    for got, expect in zip(calls, pts):
        np.testing.assert_array_equal(got[0], np.repeat(expect, 3))
        np.testing.assert_allclose(got[1], np.tile(grid, len(expect)))


def test_reference_search_uses_the_torque_expansion():
    text = (REPO_ROOT / "scripts" / "m3_b2_reference_search.py").read_text()
    assert "expand_load_torque_cases" in text


# ---------- splits ----------

def test_write_splits_omits_tau_ext_when_off_and_stores_it_when_on(cfg, tmp_path):
    spec_cfg = load_spec_config(REPO_ROOT / "configs" / "specs.yaml", cfg)
    split = load_split_config()
    small_n = {k: 32 for k in split.n}
    from dataclasses import replace
    small = replace(split, n=small_n)
    off = write_splits(tmp_path / "off", cfg, spec_cfg, small)
    on = write_splits(tmp_path / "on", _with_torque(cfg), spec_cfg, small)
    keys = {"T_r_max", "T_s_max", "OS_max", "A", "e_ss_max", "J_L"}
    tau_max = FRACTION_MAX * (cfg.plant.K_t * I_RATED * cfg.plant.N * cfg.plant.eta)
    pooled = []
    for name in off:
        assert set(off[name]) == keys
        assert set(on[name]) == keys | {"tau_ext"}
        for k in keys:
            np.testing.assert_array_equal(on[name][k], off[name][k])
        tau = on[name]["tau_ext"]
        assert tau.shape == off[name]["J_L"].shape
        assert np.all(np.abs(tau) <= tau_max + 1e-12)
        pooled.append(tau)
        z_off = np.load(tmp_path / "off" / f"{name}.npz")
        z_on = np.load(tmp_path / "on" / f"{name}.npz")
        assert set(z_off.files) == keys
        assert set(z_on.files) == keys | {"tau_ext"}
    pooled = np.concatenate(pooled)
    assert np.any(pooled > 0) and np.any(pooled < 0)
    meta_off = (tmp_path / "off" / "meta.yaml").read_text()
    meta_on = (tmp_path / "on" / "meta.yaml").read_text()
    assert meta_off == meta_on


# ---------- tagging protocol ----------

def test_tagging_protocol_budgets_and_warm_starts(cfg):
    mod = _protocol()
    ocfg = load_oracle_config(REPO_ROOT / "configs" / "baselines.yaml")
    default, large = mod.case_budgets(ocfg)
    assert default == OracleBudget(popsize=16, max_generations=60, restarts=3, sigma0=0.3)
    assert large == OracleBudget(popsize=32, max_generations=100, restarts=5, sigma0=0.3)
    assert mod.LARGE_POPSIZE == 32
    assert mod.LARGE_MAX_GENERATIONS == 100
    assert mod.LARGE_RESTARTS == 5
    assert mod.WARM_STARTS == ("B1", "B2", "rule_action", "B6")

    spec_cfg = load_spec_config(REPO_ROOT / "configs" / "specs.yaml", cfg)
    a_zn = np.array([0.2, -0.3, 0.1])
    a_b2 = np.array([-0.4, 0.5, 0.0])
    a_b6 = np.array([0.1, 0.2, -0.2])
    zn = gains_from_normalized(a_zn[None], cfg.gain_ranges)[0]
    b2 = gains_from_normalized(a_b2[None], cfg.gain_ranges)[0]
    b6 = gains_from_normalized(a_b6[None], cfg.gain_ranges)[0]
    J_L, T_r = 0.05, 0.2
    starts = mod.warm_start_actions(cfg, spec_cfg, J_L, T_r, zn, b2, b6)
    assert starts.shape == (4, 3)
    np.testing.assert_allclose(starts[0], np.clip(normalized_from_gains(zn[None], cfg.gain_ranges)[0], -X0_LIMIT, X0_LIMIT))
    np.testing.assert_allclose(starts[1], np.clip(normalized_from_gains(b2[None], cfg.gain_ranges)[0], -X0_LIMIT, X0_LIMIT))
    np.testing.assert_allclose(starts[3], np.clip(normalized_from_gains(b6[None], cfg.gain_ranges)[0], -X0_LIMIT, X0_LIMIT))
    bw = float(np.clip(spec_cfg.rise_coeff / T_r, cfg.gain_rule.bandwidth_min, cfg.gain_rule.bandwidth_max))
    np.testing.assert_allclose(starts[2], rule_action(cfg, J_L, bw))

    assert mod.case_tau_ext({"J_L": np.array([0.1])}, 0) is None
    got = mod.case_tau_ext({"tau_ext": np.array([0.25]), "J_L": np.array([0.1])}, 0)
    np.testing.assert_array_equal(got, np.array([0.25]))


def test_tagging_protocol_does_not_read_a_learned_checkpoint():
    path = REPO_ROOT / "scripts" / "tag_oracle_protocol.py"
    text = path.read_text()
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module not in ("stable_baselines3", "gaingen.checkpoints")
            names = [a.name for a in node.names]
            assert "PPO" not in names
        if isinstance(node, ast.Import):
            for a in node.names:
                assert a.name not in ("stable_baselines3",)
    for banned in ("MANIFEST", "best.zip", "verify_and_path", "PPO.load", "checkpoints"):
        assert banned not in text
    sig = __import__("inspect").signature(_protocol().warm_start_actions)
    for banned in ("checkpoint", "policy", "model"):
        assert banned not in sig.parameters


def test_protocol_indexes_a_2d_schedule_by_inertia_and_torque(tmp_path):
    from gaingen.baselines.gain_table import GainSchedule

    mod = _protocol()
    sched = GainSchedule(
        inertia_edges=np.array([0.005, 0.5]),
        torque_edges=np.array([-0.3, 0.0, 0.3]),
        gains=np.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]),
    )
    path = tmp_path / "schedule.yaml"
    sched.save(path)
    loaded = mod._table(path)
    neg = mod.b2_case_gains(loaded, 0.01, tau=-1.0, rated=10.0)
    pos = mod.b2_case_gains(loaded, 0.01, tau=1.0, rated=10.0)
    np.testing.assert_allclose(neg, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(pos, [4.0, 5.0, 6.0])

    one_d = tmp_path / "table.yaml"
    one_d.write_text(
        "bins:\n"
        "- {J_L_lo: 0.005, J_L_hi: 0.5, gains: [7.0, 8.0, 9.0]}\n"
    )
    loaded_1d = mod._table(one_d)
    np.testing.assert_allclose(mod.b2_case_gains(loaded_1d, 0.01, tau=None, rated=10.0), [7.0, 8.0, 9.0])


def _train_m4():
    path = REPO_ROOT / "scripts" / "train_m4.py"
    name = "train_m4"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_b5_labels():
    path = REPO_ROOT / "scripts" / "make_b5_labels.py"
    name = "make_b5_labels"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _train_b3():
    path = REPO_ROOT / "scripts" / "train_b3.py"
    name = "train_b3_under_test"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_b3_forwards_validation_torque_and_specs(tmp_path, monkeypatch):
    tau = np.array([0.4, -0.2])
    captured = {}

    def fake_train_one(*args, **kwargs):
        captured["tau"] = args[10] if len(args) > 10 else kwargs.get("tau_ext")
        return {
            "best_success_feasible": 0.1,
            "best_success_all": 0.05,
            "best_success_envelope": 0.0,
            "timesteps": 1000,
        }

    mod = _train_b3()
    monkeypatch.setattr(mod.train_m4, "train_one", fake_train_one)
    monkeypatch.setattr(
        mod.train_m4, "load_validation",
        lambda cfg, spec_cfg: (None, None, None, np.array([True]), tau),
    )
    monkeypatch.setattr(mod, "git_commit", lambda **kwargs: "abc")
    cfg_path = tmp_path / "b3.yaml"
    cfg_path.write_text(
        "tune_out_dir: " + str(tmp_path / "tune") + "\n"
        "out_dir: " + str(tmp_path / "full") + "\n"
        "tune_timesteps: 1000\n"
        "seeds: [0]\n"
        "weight_grid:\n"
        "  - {name: default, w_iae: 1.0, w_os: 1.0, w_ts: 1.0}\n"
    )
    monkeypatch.setattr(sys, "argv", [
        "train_b3.py", "--config", str(cfg_path),
        "--specs", str(REPO_ROOT / "configs" / "specs_sumitomo_final.yaml"),
        "--allow-dirty", "--tune-only",
    ])
    mod.main()
    np.testing.assert_allclose(captured["tau"], tau)


def test_m4_validation_context_includes_the_split_torque(tmp_path, monkeypatch, cfg):
    on = _with_torque(cfg)
    spec_cfg = load_spec_config(REPO_ROOT / "configs" / "specs.yaml", cfg)
    tau = np.array([0.4, -0.2])
    np.savez(
        tmp_path / "validation.npz",
        T_r_max=np.array([0.2, 0.3]), T_s_max=np.array([0.5, 0.7]),
        OS_max=np.array([0.1, 0.2]), A=np.array([0.5, 0.6]),
        e_ss_max=np.array([0.005, 0.006]), J_L=np.array([0.02, 0.1]),
        tau_ext=tau,
    )
    (tmp_path / "validation.csv").write_text("case,passed\n0,True\n1,False\n")
    monkeypatch.setenv("GAINGEN_SPLITS_DIR", str(tmp_path))
    monkeypatch.setenv("GAINGEN_ORACLE_TAGS_DIR", str(tmp_path))
    specs, J_L, obs, feasible, got = _train_m4().load_validation(on, spec_cfg)
    assert obs.shape == (2, 6)
    assert feasible.tolist() == [True, False]
    np.testing.assert_allclose(J_L, [0.02, 0.1])
    np.testing.assert_allclose(got, tau)
    tau_max = FRACTION_MAX * (cfg.plant.K_t * I_RATED * cfg.plant.N * cfg.plant.eta)
    np.testing.assert_allclose(obs[:, 5], tau / tau_max, atol=1e-6)
    assert specs.A.shape == (2,)


def test_m4_eval_scores_the_held_load(cfg):
    on = _with_torque(cfg)
    spec_cfg = load_spec_config(REPO_ROOT / "configs" / "specs.yaml", cfg)
    rcfg = load_reward_config(REPO_ROOT / "configs" / "rewards.yaml", spec_cfg)
    specs = _one_spec()
    J_L = np.array([0.05])
    tau = np.array([1.5])
    obs = normalize_context(specs, J_L, spec_cfg, on, tau_ext_hat=tau)
    gains = gains_from_normalized(np.zeros((1, 3)), on.gain_ranges)

    class _Fake:
        class policy:
            @staticmethod
            def predict(obs, deterministic=True):
                return np.zeros((obs.shape[0], 3)), None

    _, m, _ = _train_m4().evaluate_policy(_Fake(), on, rcfg, specs, J_L, obs, tau)
    m_ref, *_ = score_gains(on, rcfg, specs, J_L, gains, tau_ext=tau)
    m_zero, *_ = score_gains(on, rcfg, specs, J_L, gains, tau_ext=None)
    np.testing.assert_allclose(m.e_ss, m_ref.e_ss)
    assert not np.allclose(m.e_ss, m_zero.e_ss)


def test_make_ppo_trains_on_the_supplied_spec(monkeypatch):
    import yaml
    from gaingen.config import load_config
    from gaingen.train import make_ppo

    plant = load_config(REPO_ROOT / "configs" / "plant_sumitomo_final.yaml")
    spec = load_spec_config(REPO_ROOT / "configs" / "specs_sumitomo_final.yaml", plant)
    captured = {}

    class _FakePPO:
        def __init__(self, policy, env, **kwargs):
            captured["A_hi"] = env.inner.spec_cfg.ranges.A_hi

    monkeypatch.setattr("stable_baselines3.PPO", _FakePPO)
    train = yaml.safe_load((REPO_ROOT / "configs" / "train_m4_3m.yaml").read_text())
    train["n_envs"] = 2
    make_ppo(train, plant, spec_cfg=spec, seed=0)
    assert captured["A_hi"] == pytest.approx(np.pi)


def test_b5_label_jobs_use_capped_specs_and_training_torque(monkeypatch):
    monkeypatch.setenv("GAINGEN_PLANT_CONFIG", str(REPO_ROOT / "configs" / "plant_sumitomo_final.yaml"))
    from gaingen.config import load_config, rated_output_torque
    from gaingen.splits import in_heldout_loads, in_heldout_spec_box, load_split_config

    mod = _make_b5_labels()
    specs_path = REPO_ROOT / "configs" / "specs_sumitomo_final.yaml"
    rows = mod.jobs(40, 201, specs_path)
    cfg = load_config()
    split = load_split_config()
    tau_limit = cfg.load_torque.fraction_max * rated_output_torque(cfg)
    J = np.array([row[2] for row in rows])
    T_r = np.array([row[1]["T_r_max"] for row in rows])
    OS = np.array([row[1]["OS_max"] for row in rows])
    A = np.array([row[1]["A"] for row in rows])
    tau = np.array([row[4] for row in rows])
    assert all(len(row) == 6 for row in rows)
    assert all(row[5] == str(specs_path) for row in rows)
    assert A.max() <= np.pi + 1e-9
    assert not np.any(in_heldout_loads(J, split))
    assert not np.any(in_heldout_spec_box(T_r, OS, split))
    assert np.all(np.abs(tau) <= tau_limit + 1e-9)
    assert np.any(tau > 0.0) and np.any(tau < 0.0)


def _train_b5():
    path = REPO_ROOT / "scripts" / "train_b5.py"
    name = "train_b5_under_test"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_b5_carries_torque_into_labels_validation_and_scoring(tmp_path, monkeypatch):
    monkeypatch.setenv("GAINGEN_PLANT_CONFIG", str(REPO_ROOT / "configs" / "plant_sumitomo_final.yaml"))
    monkeypatch.setenv("GAINGEN_SPLITS_DIR", str(REPO_ROOT / "experiments" / "splits" / "sumitomo_final"))
    monkeypatch.setenv(
        "GAINGEN_ORACLE_TAGS_DIR",
        str(REPO_ROOT / "experiments" / "results" / "oracle_tags_sumitomo_final"),
    )
    from gaingen.config import load_config, rated_output_torque

    cfg = load_config()
    spec_cfg = load_spec_config(REPO_ROOT / "configs" / "specs_sumitomo_final.yaml", cfg)
    mod = _train_b5()
    specs, J_L, obs, feasible, tau = mod.load_validation(cfg, spec_cfg)
    assert obs.shape == (1000, 6)
    assert int(feasible.sum()) == 626
    tau_max = cfg.load_torque.fraction_max * rated_output_torque(cfg)
    np.testing.assert_allclose(obs[:, 5], tau / tau_max, atol=1e-6)

    import csv

    path = tmp_path / "labels.csv"
    fields = ["T_r_max", "T_s_max", "OS_max", "A", "e_ss_max", "J_L", "tau_ext", "a_K_p", "a_K_i", "a_K_d"]
    row = {k: "0.2" for k in fields}
    row["tau_ext"] = "3.0"
    row["a_K_p"], row["a_K_i"], row["a_K_d"] = "0.1", "-0.2", "0.3"
    with path.open("w", newline="") as fh:
        fh.write("# commit test\n")
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)
    label_obs, actions, _ = mod.load_labels(path, spec_cfg, cfg)
    assert label_obs.shape == (1, 6)
    np.testing.assert_allclose(label_obs[0, 5], 3.0 / tau_max, atol=1e-6)
    np.testing.assert_allclose(actions[0], [0.1, -0.2, 0.3])

    seen = {}

    def fake_score(*args, **kwargs):
        seen["tau"] = kwargs.get("tau_ext")
        return (None, None, None, None, None, np.array([True, False]), None)

    monkeypatch.setattr(mod, "score_gains", fake_score)
    monkeypatch.setattr(mod, "predict_actions", lambda model, obs: np.zeros((len(obs), 3)))
    two = np.array([True, False])
    mod.evaluate(None, cfg, None, specs, J_L[:2], obs[:2], two, tau_ext=tau[:2])
    np.testing.assert_allclose(seen["tau"], tau[:2])

    monkeypatch.setattr(mod, "evaluate", lambda *a, **k: (0.5, 0.4, 0.25))
    b5 = {
        "net_arch": [8, 8],
        "epochs": 1,
        "batch_size": 2,
        "learning_rate": 1e-3,
        "eval_every_epochs": 1,
    }
    summary = mod.train_one(
        np.zeros((4, 6), np.float32),
        np.zeros((4, 3), np.float32),
        (specs, J_L, obs[:4], feasible[:4], tau[:4]),
        cfg, None, b5, 0, tmp_path / "run", 4, "test",
    )
    assert summary["best_success_feasible"] == 0.4
    assert summary["best_success_envelope"] == 0.25
