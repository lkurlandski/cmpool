"""Release guard: fail if anything private could reach the public release.

Default run (what CI does):
    uv run python release/guard.py

1. exports the allowlisted tree into a temporary directory;
2. scans every exported path and file for forbidden names and content patterns;
3. builds the sdist and wheel from that tree and scans every member the same way, and
   checks that the archives contain only the expected paths;
4. runs the tests, lint and type check on the exported tree, in the current environment, to
   prove it is self-contained.

Other modes:
    --tree DIR          scan an existing tree instead of exporting a fresh one
    --history BRANCH    also check the public branch's history after the base commit of
                        guard.toml: linear, nothing merged from the dev branch, clean
                        messages, identities and v* tags
    --check-file F...   scan individual working files (used by the editor hook); files outside
                        the public allowlist are skipped
    --no-build / --no-tests  skip steps 3 / 4

Exit status: 0 clean, 1 findings, 2 a step failed to run.
Configuration lives in release/guard.toml.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from collections.abc import Iterable
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from pathlib import PurePosixPath
from typing import override

import tomllib

from export import REPO
from export import Allowlist
from export import export

CONFIG = REPO / "release" / "guard.toml"

# Local, ignored directories that never reach a release; skipped when scanning a working tree.
SKIP_DIRS = frozenset(
    {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".hypothesis", "dist"}
)


@dataclass(frozen=True)
class Allow:
    """
    One `[[allow]]` entry of the configuration.

    Attributes:
        path: fnmatch pattern of the file path.
        text: The line must match this.
        reason: Why the match is legitimate.
    """

    path: str
    text: re.Pattern[bytes]
    reason: str


@dataclass(frozen=True)
class Config:
    """
    The guard's configuration.

    Attributes:
        forbidden_names: Path components that must not appear, lower-cased fnmatch patterns.
        patterns: Content that must not appear.
        allow: Legitimate matches of `patterns`.
        wheel_members, sdist_members: The expected members of the built distributions.
        history_base: Commit up to which the public branch's history is not checked.
    """

    forbidden_names: tuple[str, ...]
    patterns: tuple[re.Pattern[bytes], ...]
    allow: tuple[Allow, ...]
    wheel_members: tuple[str, ...]
    sdist_members: tuple[str, ...]
    history_base: str

    @classmethod
    def load(cls, path: Path = CONFIG) -> Config:
        raw = tomllib.loads(path.read_text())
        allow: list[Allow] = []
        for entry in raw.get("allow", []):
            if not entry.get("reason"):
                raise SystemExit(f"guard.toml: allow entry for {entry.get('path')} needs a reason")
            allow.append(
                Allow(entry["path"], re.compile(entry["text"].encode(), re.I), entry["reason"])
            )
        return cls(
            forbidden_names=tuple(n.lower() for n in raw["paths"]["forbidden"]),
            patterns=tuple(re.compile(p.encode(), re.I) for p in raw["content"]["patterns"]),
            allow=tuple(allow),
            wheel_members=tuple(raw["packaging"]["wheel"]),
            sdist_members=tuple(raw["packaging"]["sdist"]),
            history_base=raw["history"]["base"],
        )


@dataclass(frozen=True)
class Finding:
    """
    One problem found.

    Attributes:
        where: The file, member or commit concerned.
        what: What is wrong.
    """

    where: str
    what: str

    @override
    def __str__(self) -> str:
        return f"{self.where}: {self.what}"


class Scanner:
    """
    Collects findings across files.

    Attributes:
        config: The configuration.
        findings: Everything found so far.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self.findings: list[Finding] = []

    def path(self, rel: str, where: str) -> None:
        for part in PurePosixPath(rel).parts:
            if any(fnmatch.fnmatch(part.lower(), pat) for pat in self.config.forbidden_names):
                self.findings.append(Finding(where, f"forbidden path component {part!r}"))
                return

    def content(self, rel: str, data: bytes, where: str) -> None:
        for lineno, line in enumerate(data.splitlines(), 1):
            for pat in self.config.patterns:
                m = pat.search(line)
                if m is None or self._allowed(rel, line):
                    continue
                snippet = line.strip()[:120].decode("utf-8", "replace")
                self.findings.append(
                    Finding(f"{where}:{lineno}", f"matches {pat.pattern.decode()!r}: {snippet}")
                )

    def _allowed(self, rel: str, line: bytes) -> bool:
        return any(fnmatch.fnmatch(rel, a.path) and a.text.search(line) for a in self.config.allow)

    def tree(self, root: Path) -> None:
        for file in sorted(root.rglob("*")):
            if SKIP_DIRS.intersection(file.relative_to(root).parts):
                continue
            rel = file.relative_to(root).as_posix()
            self.path(rel, rel)
            if file.is_file():
                self.content(rel, file.read_bytes(), rel)

    def archive(self, archive: Path, expected: Iterable[str]) -> None:
        expected = tuple(expected)
        for name, data in _members(archive):
            where = f"{archive.name}!{name}"
            self.path(name, where)
            if data is None:  # directory entry; its files are checked individually
                continue
            if not any(fnmatch.fnmatch(name, pat) for pat in expected):
                self.findings.append(Finding(where, "unexpected file in distribution"))
            self.content(name, data, where)

    def git_history(self, repo: Path, branch: str, dev_branch: str) -> None:
        """Check the public branch's history; history only on ``dev_branch`` is ignored.

        After the base commit, the public branch must be linear, must share no commits with the
        dev branch (or dev commits would show up in its log), and its commit messages,
        identities and release tags (``v*``) must be clean.
        """

        def git(*args: str, ok: tuple[int, ...] = (0,)) -> bytes:
            result = subprocess.run(
                ["git", "-C", str(repo), *args], capture_output=True, check=False
            )
            if result.returncode not in ok:
                raise SystemExit(f"guard: git {' '.join(args)} failed: {result.stderr.decode()}")
            return result.stdout

        where = f"branch {branch}"
        start = self.config.history_base
        new = f"{start}..{branch}"
        if git("merge-base", start, branch, ok=(0, 1)).strip().decode() != start:
            self.findings.append(Finding(where, f"does not contain the base commit {start[:12]}"))
        if git("rev-list", "--merges", new).strip():
            self.findings.append(Finding(where, "contains merge commits"))
        if git("rev-parse", "--verify", "--quiet", dev_branch, ok=(0, 1)).strip():
            base = git("merge-base", branch, dev_branch, ok=(0, 1)).strip()
            if base and base.decode() != start:
                self.findings.append(
                    Finding(where, f"shares history with {dev_branch} (at {base[:12].decode()})")
                )
        log = git("log", new, "--format=%H%n%an <%ae>%n%cn <%ce>%n%B%x00")
        for record in log.split(b"\0"):
            commit, _, body = record.strip().partition(b"\n")
            if commit:
                self.content("<git>", body, f"commit {commit[:12].decode()}")
        tags = git("for-each-ref", "refs/tags/v*", "--format=%(refname:short)%0a%(contents)%00")
        for record in tags.split(b"\0"):
            tag, _, body = record.strip().partition(b"\n")
            if tag:
                self.content("<git>", body, f"tag {tag.decode()}")


def _members(archive: Path) -> Iterator[tuple[str, bytes | None]]:
    if archive.suffix == ".whl":
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                yield info.filename, None if info.is_dir() else zf.read(info)
    else:
        with tarfile.open(archive) as tf:
            for member in tf.getmembers():
                f = tf.extractfile(member) if member.isfile() else None
                yield member.name, f.read() if f else None


def run(cmd: list[str], cwd: Path, **extra_env: str) -> None:
    env = {**os.environ, **extra_env}
    result = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit(f"guard: step failed: {' '.join(cmd)}")


def check_files(scanner: Scanner, files: list[Path]) -> None:
    allow = Allowlist.load()
    for file in files:
        try:
            rel = file.resolve().relative_to(REPO).as_posix()
        except ValueError:
            continue
        if allow.is_public(rel) and file.is_file():
            scanner.path(rel, rel)
            scanner.content(rel, file.read_bytes(), rel)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Release guard (see module docstring).")
    parser.add_argument("--tree", type=Path, help="scan this tree instead of a fresh export")
    parser.add_argument("--history", metavar="BRANCH", help="also check this branch's history")
    parser.add_argument("--dev-branch", default="dev", help="branch --history must not touch")
    parser.add_argument("--check-file", type=Path, nargs="+", help="scan individual files")
    parser.add_argument("--no-build", action="store_true", help="skip building distributions")
    parser.add_argument("--no-tests", action="store_true", help="skip tests in the export")
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args(argv)
    scanner = Scanner(Config.load(args.config))

    if args.check_file:
        check_files(scanner, args.check_file)
    else:
        with tempfile.TemporaryDirectory(prefix="guard-") as tmp:
            work = Path(tmp)
            tree = args.tree.resolve() if args.tree else work / "export"
            if not args.tree:
                export(tree)
            scanner.tree(tree)
            if not args.no_build:
                dist = work / "dist"
                run(["uv", "build", "--quiet", "--out-dir", str(dist), str(tree)], cwd=work)
                for archive in sorted(dist.glob("*.whl")):
                    scanner.archive(archive, scanner.config.wheel_members)
                for archive in sorted(dist.glob("*.tar.gz")):
                    scanner.archive(archive, scanner.config.sdist_members)
            if not args.no_tests:
                # The current environment, not a fresh one: installing torch takes gigabytes.
                # PYTHONPATH comes before the editable install, so the export is what runs.
                python = [sys.executable, "-m"]
                run([*python, "ruff", "check", "--no-cache", "."], cwd=tree)
                run([*python, "ty", "check", "--python", sys.prefix, "src", "tests"], cwd=tree)
                pytest = [*python, "pytest", "-q", "-p", "no:cacheprovider"]
                run(pytest, cwd=tree, PYTHONPATH=str(tree / "src"), PYTHONDONTWRITEBYTECODE="1")
        if args.history:
            scanner.git_history(REPO, args.history, args.dev_branch)

    for finding in scanner.findings:
        print(finding)
    if scanner.findings:
        print(f"guard: {len(scanner.findings)} finding(s)", file=sys.stderr)
        return 1
    if not args.check_file:
        print("guard: clean", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
