import subprocess
from pathlib import Path

import pytest

from gaingen.runmeta import DirtyWorktreeError, git_commit


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "test")
    (repo / "a.txt").write_text("a")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-m", "init")
    return repo


def test_git_commit_returns_head_on_a_clean_tree(tmp_path):
    repo = _init_repo(tmp_path)
    sha = git_commit(cwd=repo)
    expected = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert sha == expected


def test_git_commit_refuses_a_dirty_tree_unless_allowed(tmp_path):
    repo = _init_repo(tmp_path)
    (repo / "a.txt").write_text("dirty")
    with pytest.raises(DirtyWorktreeError, match="dirty"):
        git_commit(cwd=repo, allow_dirty=False)
    sha = git_commit(cwd=repo, allow_dirty=True)
    assert sha
