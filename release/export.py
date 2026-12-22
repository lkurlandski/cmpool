"""Copy the allowlisted public files of this repository into a clean tree.

Usage:
    uv run python release/export.py DEST [--force]
    uv run python release/export.py --list      # show what is public and what is withheld

Only paths listed in ``release/public-paths.txt`` are copied. With ``--force`` an existing DEST
is emptied first, except for its ``.git`` directory, so DEST can be a checkout of the public
repository.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ALLOWLIST = REPO / "release" / "public-paths.txt"


@dataclass(frozen=True)
class Allowlist:
    """
    The paths of the allowlist file.

    Attributes:
        files: Exact files.
        dirs: Directories, included recursively (each ending in "/").
    """

    files: frozenset[str]
    dirs: tuple[str, ...]

    @classmethod
    def load(cls, path: Path = ALLOWLIST) -> Allowlist:
        files: set[str] = set()
        dirs: list[str] = []
        for raw in path.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("/") or ".." in Path(line).parts:
                raise ValueError(
                    f"allowlist entries must be relative paths inside the repo: {line}"
                )
            if line.endswith("/"):
                dirs.append(line)
            else:
                files.add(line)
        return cls(frozenset(files), tuple(dirs))

    def entry_for(self, rel: str) -> str | None:
        """Return the allowlist entry that makes ``rel`` public, or None."""
        if rel in self.files:
            return rel
        return next((d for d in self.dirs if rel.startswith(d)), None)

    def is_public(self, rel: str) -> bool:
        return self.entry_for(rel) is not None


def candidate_files(repo: Path = REPO) -> list[str]:
    """Files git knows about or would add: tracked, plus untracked-but-not-ignored."""
    out = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        check=True,
        capture_output=True,
    ).stdout
    names = {n.decode() for n in out.split(b"\0") if n}
    # Deleted-but-still-tracked files show up in --cached; skip them.
    return sorted(n for n in names if (repo / n).is_file())


def split_files(allow: Allowlist, files: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Return (public, private, unused allowlist entries)."""
    public: list[str] = []
    private: list[str] = []
    used: set[str] = set()
    for rel in files:
        entry = allow.entry_for(rel)
        if entry is None:
            private.append(rel)
        else:
            public.append(rel)
            used.add(entry)
    unused = sorted((set(allow.files) | set(allow.dirs)) - used)
    return public, private, unused


def clear_tree(dest: Path) -> None:
    """Remove everything in ``dest`` except a top-level ``.git``."""
    for child in dest.iterdir():
        if child.name == ".git":
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


def export(dest: Path, *, force: bool = False, repo: Path = REPO) -> list[str]:
    """Copy the public files of ``repo`` into ``dest`` and return their relative paths."""
    allow = Allowlist.load(repo / "release" / "public-paths.txt")
    public, _, unused = split_files(allow, candidate_files(repo))
    if unused:
        raise SystemExit(f"allowlist entries match no files (stale?): {', '.join(unused)}")
    dest = dest.resolve()
    if dest == repo or repo in dest.parents:
        raise SystemExit(
            "export destination must be outside the repository (e.g. a sibling worktree)"
        )
    if dest.exists() and any(p.name != ".git" for p in dest.iterdir()):
        if not force:
            raise SystemExit(f"{dest} is not empty; pass --force to replace its contents")
        clear_tree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for rel in public:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / rel, target)
    return public


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("dest", nargs="?", type=Path, help="destination directory")
    parser.add_argument("--force", action="store_true", help="replace an existing tree")
    parser.add_argument("--list", action="store_true", help="list public and private files")
    args = parser.parse_args(argv)

    if args.list:
        allow = Allowlist.load()
        public, private, unused = split_files(allow, candidate_files())
        print(f"public ({len(public)}):")
        print("".join(f"  {p}\n" for p in public), end="")
        print(f"withheld ({len(private)}):")
        print("".join(f"  {p}\n" for p in private), end="")
        if unused:
            print(f"unused allowlist entries: {', '.join(unused)}")
            return 1
        return 0
    if args.dest is None:
        parser.error("DEST is required unless --list is given")
    files = export(args.dest, force=args.force)
    print(f"exported {len(files)} files to {args.dest}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
