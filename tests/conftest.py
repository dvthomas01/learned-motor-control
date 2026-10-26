from pathlib import Path

import pytest
import yaml

from gaingen.config import Config, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
PLANT_YAML = REPO_ROOT / "configs" / "plant.yaml"


@pytest.fixture
def cfg() -> Config:
    return load_config(PLANT_YAML)


@pytest.fixture
def raw_cfg() -> dict:
    return yaml.safe_load(PLANT_YAML.read_text())


@pytest.fixture
def write_cfg(tmp_path):
    """Write a modified config dict to a temp file and return its path."""

    def _write(data: dict) -> Path:
        path = tmp_path / "plant.yaml"
        path.write_text(yaml.safe_dump(data))
        return path

    return _write
