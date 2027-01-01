"""Tests for pushing the results to their own branch, src/results_branch.py.

    pytest tests/test_results_branch.py

Every test makes a small git repository with a local bare repository as its remote, so
nothing is pushed anywhere else.
"""

import subprocess
from datetime import date
from pathlib import Path

import pytest

from src.results_branch import git, push_results

RESULTS = "results/raw"
BRANCH = f"results/run1-{date.today().isoformat()}"


@pytest.fixture
def remote(tmp_path: Path) -> Path:
    path = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(path)], check=True)
    return path


@pytest.fixture
def repo(tmp_path: Path, remote: Path) -> Path:
    """A repository with one commit, the remote as origin, and a results folder."""
    path = tmp_path / "repo"
    path.mkdir()
    git(path, "init", "-q", "-b", "main")
    git(path, "config", "user.name", "Test")
    git(path, "config", "user.email", "test@example.com")
    (path / ".gitignore").write_text("*.log\n*.pt\n")
    git(path, "add", ".gitignore")
    git(path, "commit", "-q", "-m", "start")
    git(path, "remote", "add", "origin", str(remote))
    files = {
        "FordA_transformer_masking.csv": "a,b\n1,2\n",
        "run_2027-01-02_120000.log": "log\n",
        "explain/FordA_transformer_masking.csv": "c\n3\n",
        "explain/attributions_FordA_transformer_seed0.png": "png",
        "models/FordA_transformer_masking_s0.5_seed0.pt": "model",
        "dense_models/FordA_transformer_masking_s0.5_seed0.pt": "model",
    }
    for name, text in files.items():
        file = path / RESULTS / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
    return path


def pushed_files(remote: Path, branch: str = BRANCH) -> set[str]:
    return set(git(remote, "ls-tree", "-r", "--name-only", branch).splitlines())


def test_only_csvs_and_logs_are_pushed(repo: Path, remote: Path) -> None:
    assert push_results(repo / RESULTS, "run1", repo=repo) == BRANCH

    assert pushed_files(remote) == {
        ".gitignore",
        f"{RESULTS}/FordA_transformer_masking.csv",
        f"{RESULTS}/run_2027-01-02_120000.log",
        f"{RESULTS}/explain/FordA_transformer_masking.csv",
    }


def test_working_tree_index_and_branch_stay_as_they_are(repo: Path) -> None:
    (repo / "notes.txt").write_text("work in progress")
    git(repo, "add", "notes.txt")
    status = git(repo, "status", "--porcelain")

    push_results(repo / RESULTS, "run1", repo=repo)

    assert git(repo, "status", "--porcelain") == status
    assert git(repo, "branch", "--show-current") == "main"


def test_second_push_on_the_same_day_adds_a_commit(repo: Path, remote: Path) -> None:
    push_results(repo / RESULTS, "run1", repo=repo)
    (repo / RESULTS / "FordA_transformer_masking.csv").write_text("a,b\n1,2\n3,4\n")

    push_results(repo / RESULTS, "run1", repo=repo)

    assert git(remote, "rev-list", "--count", BRANCH) == "3"  # start + two results
    csv = git(remote, "show", f"{BRANCH}:{RESULTS}/FordA_transformer_masking.csv")
    assert csv.splitlines() == ["a,b", "1,2", "3,4"]


def test_failed_push_prints_the_results_folder(
    repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    git(repo, "remote", "set-url", "origin", str(tmp_path / "missing.git"))

    assert push_results(repo / RESULTS, "run1", repo=repo) is None

    out = capsys.readouterr().out
    assert "Could not push the results" in out
    assert str((repo / RESULTS).resolve()) in out


def test_results_outside_the_repository_are_not_pushed(
    repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "a.csv").write_text("a\n")

    assert push_results(outside, "run1", repo=repo) is None
    assert "not inside the repository" in capsys.readouterr().out
