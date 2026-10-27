"""Record the git commit for an experiment run. Refuse a dirty tree by default."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class DirtyWorktreeError(RuntimeError):
    """Raised when recording a commit hash from a dirty worktree without permission."""


def git_commit(*, allow_dirty: bool = False, cwd: Path | None = None) -> str:
    """Short HEAD hash. Raises DirtyWorktreeError if the tree is dirty and allow_dirty is false."""
    repo = Path(cwd) if cwd is not None else ROOT
    porcelain = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True,
    ).stdout
    if porcelain.strip() and not allow_dirty:
        raise DirtyWorktreeError(
            "worktree is dirty; pass --allow-dirty to record HEAD anyway"
        )
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True, check=True,
    ).stdout.strip()
