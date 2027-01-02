"""Commit the result CSVs and logs of a run to their own branch and push it.

    from src.results_branch import push_results
    push_results(Path("results/raw"), "run1")   # -> branch results/run1-2027-01-02

Only *.csv and *.log files are committed, never models (*.pt). The commit is made with a
temporary index, so the working tree, the staged files and the checked-out branch stay
as they are, even in the middle of other work. Running again on the same day adds a new
commit to the same branch. A failure is printed with the folder that holds the results;
it never raises, so a long run never ends in a crash at the last step.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULT_PATTERNS: tuple[str, ...] = ("*.csv", "*.log")


def push_results(
    out_dir: Path, preset: str | None, repo: Path = ROOT, remote: str = "origin"
) -> str | None:
    """Commit the results in `out_dir` to results/<preset>-<date> and push that branch.

    Returns the branch name, or None if something failed (the reason is printed).
    """
    name = preset or "custom"
    branch = f"results/{name}-{date.today().isoformat()}"
    try:
        files = result_files(out_dir, repo)
        commit_to_branch(repo, branch, files, f"Results of {name}, {date.today().isoformat()}")
        git(repo, "push", remote, branch)
    except (subprocess.CalledProcessError, OSError, ValueError) as e:
        reason = e.stderr.strip() if isinstance(e, subprocess.CalledProcessError) else e
        print(f"Could not push the results ({reason}).")
        print(f"The results are in {out_dir.resolve()}")
        return None
    print(f"Results pushed to branch {branch}")
    return branch


def result_files(out_dir: Path, repo: Path) -> list[str]:
    """The CSVs and logs in `out_dir` (and its subfolders), relative to `repo`."""
    out_dir, repo = out_dir.resolve(), repo.resolve()
    if not out_dir.is_relative_to(repo):
        raise ValueError(f"{out_dir} is not inside the repository {repo}")
    files = sorted(path for pattern in RESULT_PATTERNS for path in out_dir.rglob(pattern))
    if not files:
        raise ValueError(f"no CSV or log files in {out_dir}")
    return [path.relative_to(repo).as_posix() for path in files]


def commit_to_branch(repo: Path, branch: str, files: list[str], message: str) -> None:
    """Commit `files` on top of `branch`, or of HEAD if the branch is new.

    Uses a temporary index, so the working tree and the real index are not touched.
    """
    parent = branch if git(repo, "branch", "--list", branch) else "HEAD"
    parent_commit = git(repo, "rev-parse", parent)
    with tempfile.TemporaryDirectory() as tmp:
        index = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
        git(repo, "read-tree", parent_commit, env=index)
        git(repo, "add", "--force", "--", *files, env=index)  # logs are in .gitignore
        tree = git(repo, "write-tree", env=index)
    commit = git(repo, "commit-tree", tree, "-p", parent_commit, "-m", message)
    git(repo, "update-ref", f"refs/heads/{branch}", commit)


def git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    """Run a git command in `repo` and return its output; raises CalledProcessError."""
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        env=os.environ | env if env else None,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()
