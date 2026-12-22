import subprocess
from pathlib import Path

import pytest

from export import Allowlist
from export import export
from export import split_files


def make_repo(root: Path, files: dict[str, str], allowlist: str) -> Path:
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    for rel, text in {**files, "release/public-paths.txt": allowlist}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def test_allowlist_parsing(tmp_path: Path) -> None:
    f = tmp_path / "a.txt"
    f.write_text("# comment\n\nsrc/\nREADME.md\n")
    allow = Allowlist.load(f)
    assert allow.is_public("src/pkg/x.py")
    assert allow.is_public("README.md")
    assert not allow.is_public("README.md.bak")
    assert not allow.is_public("srcx/y.py")
    assert not allow.is_public("CLAUDE.md")


@pytest.mark.parametrize("bad", ["/etc/passwd", "../outside", "src/../../x"])
def test_allowlist_rejects_escaping_paths(tmp_path: Path, bad: str) -> None:
    f = tmp_path / "a.txt"
    f.write_text(bad + "\n")
    with pytest.raises(ValueError, match="relative"):
        Allowlist.load(f)


def test_split_reports_unused_entries() -> None:
    allow = Allowlist(frozenset({"README.md", "gone.txt"}), ("src/",))
    public, private, unused = split_files(allow, ["README.md", "src/a.py", "CLAUDE.md"])
    assert public == ["README.md", "src/a.py"]
    assert private == ["CLAUDE.md"]
    assert unused == ["gone.txt"]


def test_export_copies_only_public_files(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path / "repo",
        {"src/m.py": "x = 1\n", "README.md": "hi\n", "CLAUDE.md": "private\n", "agent/n.md": "n"},
        "src/\nREADME.md\n",
    )
    dest = tmp_path / "out"
    assert export(dest, repo=repo.resolve()) == ["README.md", "src/m.py"]
    assert sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()) == [
        "README.md",
        "src/m.py",
    ]


def test_export_respects_gitignore(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path / "repo",
        {"src/m.py": "", "src/__pycache__/m.pyc": "", ".gitignore": "__pycache__/\n"},
        "src/\n",
    )
    assert export(tmp_path / "out", repo=repo.resolve()) == ["src/m.py"]


def test_export_fails_on_stale_entry(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "repo", {"src/m.py": ""}, "src/\nmissing.txt\n")
    with pytest.raises(SystemExit, match=r"missing\.txt"):
        export(tmp_path / "out", repo=repo.resolve())


def test_export_replaces_tree_but_keeps_git(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "repo", {"src/m.py": ""}, "src/\n")
    dest = tmp_path / "out"
    (dest / ".git").mkdir(parents=True)
    (dest / ".git" / "HEAD").write_text("keep")
    (dest / "old.txt").write_text("stale")
    with pytest.raises(SystemExit, match="not empty"):
        export(dest, repo=repo.resolve())
    export(dest, force=True, repo=repo.resolve())
    assert (dest / ".git" / "HEAD").read_text() == "keep"
    assert not (dest / "old.txt").exists()
    assert (dest / "src" / "m.py").exists()


def test_export_refuses_destination_inside_repo(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "repo", {"src/m.py": ""}, "src/\n")
    with pytest.raises(SystemExit, match="outside"):
        export(repo / "build", repo=repo.resolve())
