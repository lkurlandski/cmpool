"""Add one squashed release commit to the public ``main`` branch.

Usage:
    uv run python release/publish.py --version 0.1.0

The repository has two branches, which are never merged into each other:

* ``dev``: all day-to-day work, including agent files and full commit history;
* ``main``: since 0.2.0 only release commits, each holding the allowlisted export of ``dev``.

``main`` is checked out in a separate worktree (default ``../<repo>-main``), created on first
use.

Steps, stopping at the first failure:
1. on the dev branch, clean working tree, pyproject version == --version, license declared,
   tag v<version> not taken;
2. the main worktree exists (or is created) and is clean;
3. the allowlisted tree is exported over the worktree (its .git file is kept);
4. the release guard runs on it: paths, contents, distributions, tests, lint, types;
5. one commit "Release <version>" and an annotated tag v<version> are created, with commit
   hooks and templates disabled;
6. the guard checks main's history: linear, nothing merged from dev, clean messages and tags.

Nothing is pushed. The push command is printed for you to run after a final look.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import tomllib

import guard
from export import REPO
from export import export


def git(repo: Path, *args: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
    )
    if check and result.returncode != 0:
        raise SystemExit(f"publish: git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def branch_exists(name: str) -> bool:
    return bool(git(REPO, "rev-parse", "--verify", "--quiet", f"refs/heads/{name}", check=False))


def fail(msg: str) -> int:
    print(f"publish: {msg}", file=sys.stderr)
    return 2


def ensure_worktree(path: Path, branch: str) -> str | None:
    """Make ``path`` a clean worktree of ``branch``; return an error message on failure."""
    if not path.exists():
        if not branch_exists(branch):
            return f"there is no branch {branch}"
        git(REPO, "worktree", "add", "--quiet", str(path), branch)
        return None
    if not (path / ".git").exists():
        return f"{path} exists but is not a git worktree"
    current = git(path, "symbolic-ref", "--short", "HEAD", check=False)
    if current != branch:
        return f"{path} has {current or 'a detached HEAD'} checked out, not {branch}"
    if git(path, "status", "--porcelain"):
        return f"{path} has uncommitted changes"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Add a squashed release commit to main.")
    parser.add_argument("--version", required=True)
    parser.add_argument("--branch", default="main", help="public branch (default: main)")
    parser.add_argument("--dev-branch", default="dev", help="work branch (default: dev)")
    parser.add_argument("--worktree", type=Path, help="default: ../<repo>-<branch>")
    args = parser.parse_args(argv)
    branch = str(args.branch)
    dev = str(args.dev_branch)
    version = str(args.version)
    tree = Path(args.worktree or REPO.parent / f"{REPO.name}-{branch}").resolve()
    tag = f"v{version}"

    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    if project["version"] != version:
        return fail(f"pyproject version is {project['version']}, not {version}")
    if "license" not in project:
        return fail("pyproject.toml has no `license`; choose one before releasing")
    if git(REPO, "symbolic-ref", "--short", "HEAD", check=False) != dev:
        return fail(f"run this from the {dev} branch")
    if git(REPO, "status", "--porcelain"):
        return fail(f"{dev} has uncommitted changes")
    if git(REPO, "tag", "--list", tag):
        return fail(f"tag {tag} already exists")
    if (error := ensure_worktree(tree, branch)) is not None:
        return fail(error)

    export(tree, force=True)
    if guard.main(["--tree", str(tree)]) != 0:
        return fail("guard failed on the exported tree; nothing was committed")

    dev_head = git(REPO, "rev-parse", "--short", "HEAD")
    message = f"Release {version}\n\nBuilt from {dev} at {dev_head}."
    no_hooks = ["-c", "core.hooksPath=/dev/null", "-c", "commit.template="]
    git(tree, "add", "--all")
    git(tree, *no_hooks, "commit", "--quiet", "--no-verify", "-m", message)
    git(tree, *no_hooks, "tag", "-a", tag, "-m", f"Release {version}")

    checks = ["--tree", str(tree), "--no-build", "--no-tests", "--history", branch]
    if guard.main([*checks, "--dev-branch", dev]) != 0:
        print(
            f"publish: guard found problems in {branch}'s history. Undo with:\n"
            f"  git tag -d {tag} && git -C {tree} reset --hard HEAD~1",
            file=sys.stderr,
        )
        return 1

    print(f"publish: committed {tag} on {branch} (worktree {tree}) from {dev} at {dev_head}")
    print(f"review, then push:  git push origin {branch} {dev} {tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
