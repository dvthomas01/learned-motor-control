"""M4/M6 checkpoint manifest: path, episode count, validation score, SHA-256."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

MANIFEST_FIELDS = (
    "variant", "seed", "kind", "episodes", "success_all", "success_feasible", "sha256", "path",
)


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def first_best_eval(eval_csv: Path) -> dict[str, str]:
    """First eval.csv row that attains the run's maximum success_feasible (the saved best)."""
    rows = list(csv.DictReader(l for l in eval_csv.open() if not l.startswith("#")))
    if not rows:
        raise ValueError(f"{eval_csv}: no eval rows")
    best = max(float(r["success_feasible"]) for r in rows)
    for r in rows:
        if float(r["success_feasible"]) == best:
            return r
    raise RuntimeError(f"{eval_csv}: no row matches best {best}")


def last_eval(eval_csv: Path) -> dict[str, str]:
    rows = list(csv.DictReader(l for l in eval_csv.open() if not l.startswith("#")))
    if not rows:
        raise ValueError(f"{eval_csv}: no eval rows")
    return rows[-1]


def manifest_row(variant: str, seed: int, kind: str, eval_csv: Path, zip_path: Path, root: Path) -> dict:
    if kind not in ("best", "final"):
        raise ValueError(f"kind must be best or final, got {kind!r}")
    row = first_best_eval(eval_csv) if kind == "best" else last_eval(eval_csv)
    rel = zip_path.resolve().relative_to(root.resolve())
    return {
        "variant": variant,
        "seed": str(int(seed)),
        "kind": kind,
        "episodes": str(int(row["timestep"])),
        "success_all": row["success_all"],
        "success_feasible": row["success_feasible"],
        "sha256": sha256_file(zip_path),
        "path": str(rel).replace("\\", "/"),
    }


def write_manifest(rows: list[dict], dest: Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(MANIFEST_FIELDS))
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in MANIFEST_FIELDS})
    return dest


def load_manifest(path: Path) -> list[dict]:
    rows = list(csv.DictReader(Path(path).open()))
    missing = [k for k in MANIFEST_FIELDS if k not in (rows[0] if rows else MANIFEST_FIELDS)]
    if rows and missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return rows


class CheckpointHashError(RuntimeError):
    """A checkpoint file does not match the manifest SHA-256."""


def verify_and_path(row: dict, root: Path) -> Path:
    """Return the checkpoint path after checking its SHA-256 against the manifest row."""
    path = Path(root) / row["path"]
    if not path.is_file():
        raise FileNotFoundError(path)
    got = sha256_file(path)
    if got != row["sha256"]:
        raise CheckpointHashError(f"{path}: sha256 {got} != manifest {row['sha256']}")
    return path
