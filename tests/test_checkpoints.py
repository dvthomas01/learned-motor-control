import csv
from pathlib import Path

import pytest

from gaingen.checkpoints import (
    CheckpointHashError,
    first_best_eval,
    last_eval,
    load_manifest,
    manifest_row,
    sha256_file,
    verify_and_path,
    write_manifest,
)


def _eval_csv(path: Path) -> Path:
    path.write_text(
        "# commit test\n"
        "timestep,success_all,success_feasible\n"
        "50000,0.1,0.2\n"
        "100000,0.3,0.5\n"
        "150000,0.25,0.4\n"
        "200000,0.28,0.5\n"
    )
    return path


def test_first_best_eval_is_the_first_maximum(tmp_path):
    p = _eval_csv(tmp_path / "eval.csv")
    row = first_best_eval(p)
    assert int(row["timestep"]) == 100000
    assert last_eval(p)["timestep"] == "200000"


def test_sha256_and_verify_roundtrip(tmp_path):
    z = tmp_path / "best.zip"
    z.write_bytes(b"ckpt")
    ev = _eval_csv(tmp_path / "eval.csv")
    row = manifest_row("pass_fail", 0, "best", ev, z, tmp_path)
    assert row["episodes"] == "100000"
    assert row["sha256"] == sha256_file(z)
    dest = write_manifest([row], tmp_path / "MANIFEST.csv")
    loaded = load_manifest(dest)
    assert verify_and_path(loaded[0], tmp_path) == z.resolve()
    z.write_bytes(b"tampered")
    with pytest.raises(CheckpointHashError):
        verify_and_path(loaded[0], tmp_path)
