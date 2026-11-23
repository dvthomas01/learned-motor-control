"""Resuming training: a finished seed is never deleted or retrained."""

import importlib.util
import sys

import numpy as np
import pytest
import yaml

from tests.conftest import REPO_ROOT

EVAL_CSV = (
    "# commit abc\n"
    "timestep,success_all,success_feasible,success_envelope,n_envelope\n"
    "100,0.1,0.2,0.25,8\n"
    "200,0.3,0.6,0.5,8\n"
    "300,0.35,0.6,0.75,8\n"
    "350,0.2,0.4,0.375,8\n"
)
REBUILT = {
    "commit": "abc", "variant": "graded", "seed": 0,
    "best_success_all": 0.3, "best_success_feasible": 0.6,
    "best_success_envelope": 0.5, "n_envelope": 8,
    "seconds": None, "timesteps": 350,
}
RETRAINED = {**REBUILT, "best_success_feasible": 0.9, "seconds": 1.0}


def _load(monkeypatch, name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """Bytes of a small PPO checkpoint that loads."""
    from stable_baselines3 import PPO

    path = tmp_path_factory.mktemp("ppo") / "final.zip"
    PPO("MlpPolicy", "CartPole-v1", n_steps=8, batch_size=8, device="cpu").save(str(path))
    return path.read_bytes()


def _seed_dir(root, *files, checkpoint=b"not a checkpoint"):
    d = root / "out" / "graded" / "seed0"
    d.mkdir(parents=True)
    content = {
        "meta.yaml": yaml.safe_dump({"commit": "abc", "variant": "graded", "seed": 0}),
        "eval.csv": EVAL_CSV,
        "final.zip": checkpoint,
        "best.zip": checkpoint,
        "summary.yaml": yaml.safe_dump({**REBUILT, "seconds": 12.0}),
    }
    for f in files:
        data = content[f]
        (d / f).write_bytes(data if isinstance(data, bytes) else data.encode())
    return d


def _run_m4(monkeypatch, root, train_one):
    mod = _load(monkeypatch, "train_m4")
    monkeypatch.setattr(mod, "ROOT", root)
    monkeypatch.setattr(mod, "train_one", train_one)
    monkeypatch.setattr(mod, "git_commit", lambda **kwargs: "abc")
    monkeypatch.setattr(mod, "load_train_config", lambda path: {
        "out_dir": "out", "variants": ["graded"], "seeds": [0],
    })
    monkeypatch.setattr(mod, "load_config", lambda: None)
    monkeypatch.setattr(mod, "load_spec_config", lambda path, cfg: None)
    monkeypatch.setattr(mod, "load_validation", lambda cfg, spec_cfg: (None, None, None, np.array([True]), None))
    monkeypatch.setattr(mod, "plot_curves", lambda train_cfg, commit: root / "curves.png")
    monkeypatch.setattr(sys, "argv", ["train_m4.py"])
    mod.main()
    return yaml.safe_load((root / "out" / "summary.yaml").read_text())["runs"]


def _run_b3(monkeypatch, root, train_one):
    train_m4 = _load(monkeypatch, "train_m4")
    mod = _load(monkeypatch, "train_b3")
    monkeypatch.setattr(mod, "ROOT", root)
    monkeypatch.setattr(train_m4, "train_one", train_one)
    tcfg = {"out_dir": "out", "variants": ["graded"], "seeds": [0]}
    return mod.run_loop(tcfg, None, None, None, None, None, None, "abc")


RUNNERS = pytest.mark.parametrize("run", [_run_m4, _run_b3], ids=["train_m4", "train_b3"])


def _must_not_train(*args, **kwargs):
    raise AssertionError("a finished seed was retrained")


@RUNNERS
def test_checkpoint_without_summary_is_kept_and_not_retrained(run, tmp_path, monkeypatch, checkpoint):
    d = _seed_dir(tmp_path, "meta.yaml", "eval.csv", "best.zip", "final.zip", checkpoint=checkpoint)
    before = {p.name: p.read_bytes() for p in d.iterdir()}
    runs = run(monkeypatch, tmp_path, _must_not_train)
    assert runs == [REBUILT]
    assert {p.name: p.read_bytes() for p in d.iterdir()} == before


@RUNNERS
def test_checkpoint_that_does_not_load_stops_without_deleting(run, tmp_path, monkeypatch, checkpoint):
    truncated = checkpoint[: len(checkpoint) // 2]
    d = _seed_dir(tmp_path, "meta.yaml", "eval.csv", "best.zip", "final.zip", checkpoint=truncated)
    before = {p.name: p.read_bytes() for p in d.iterdir()}
    with pytest.raises(RuntimeError, match="does not load"):
        run(monkeypatch, tmp_path, _must_not_train)
    assert {p.name: p.read_bytes() for p in d.iterdir()} == before


@RUNNERS
@pytest.mark.parametrize("missing", ["meta.yaml", "eval.csv"])
def test_checkpoint_with_missing_records_stops_without_deleting(run, missing, tmp_path, monkeypatch, checkpoint):
    files = [f for f in ("meta.yaml", "eval.csv", "final.zip") if f != missing]
    d = _seed_dir(tmp_path, *files, checkpoint=checkpoint)
    with pytest.raises(FileNotFoundError):
        run(monkeypatch, tmp_path, _must_not_train)
    assert (d / "final.zip").read_bytes() == checkpoint


@RUNNERS
def test_summary_is_used_when_present(run, tmp_path, monkeypatch):
    _seed_dir(tmp_path, "meta.yaml", "eval.csv", "final.zip", "summary.yaml")
    assert run(monkeypatch, tmp_path, _must_not_train) == [{**REBUILT, "seconds": 12.0}]


@RUNNERS
def test_empty_summary_stops_without_deleting(run, tmp_path, monkeypatch, checkpoint):
    d = _seed_dir(tmp_path, "meta.yaml", "eval.csv", "final.zip", checkpoint=checkpoint)
    (d / "summary.yaml").touch()
    before = {p.name: p.read_bytes() for p in d.iterdir()}
    with pytest.raises(RuntimeError, match="not a valid summary"):
        run(monkeypatch, tmp_path, _must_not_train)
    assert {p.name: p.read_bytes() for p in d.iterdir()} == before


@RUNNERS
def test_seed_with_neither_marker_restarts_from_scratch(run, tmp_path, monkeypatch):
    d = _seed_dir(tmp_path, "meta.yaml", "eval.csv", "best.zip")
    runs = run(monkeypatch, tmp_path, lambda *args, **kwargs: RETRAINED)
    assert runs == [RETRAINED]
    assert not d.exists()
