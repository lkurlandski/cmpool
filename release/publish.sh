#!/usr/bin/env bash
# Make one commit on main from the public files of dev. Pushes nothing.
#   release/publish.sh X.Y.Z               a release, with a tag
#   release/publish.sh --update "MESSAGE"  README, docs or demos only: no version, no tag
# The working tree is on main for about a second: do not edit files meanwhile.
set -euo pipefail
cd "$(dirname "$0")/.."

fail() { echo "publish: $*" >&2; exit 1; }

# A function, so that bash has read all of it before the switch to main removes this file.
publish() {
  local version="${1:-}" tag="" title old paths
  if [ "$version" = --update ]; then
    title="${2:-}"
  else
    title="${version:+Release $version}"
    tag="v$version"
  fi
  [ -n "$title" ] || fail "usage: release/publish.sh X.Y.Z | --update MESSAGE"
  [ "$(git branch --show-current)" = dev ] || fail "run this on dev"
  [ -z "$(git status --porcelain)" ] || fail "dev has uncommitted changes"
  if [ -n "$tag" ]; then
    [ -z "$(git tag --list "$tag")" ] || fail "tag $tag already exists"
    grep -qxF "version = \"$version\"" pyproject.toml || fail "pyproject.toml has another version"
    grep -qxF "__version__ = \"$version\"" src/cmpool/__init__.py || fail "__init__.py has another version"
    grep -qxF "version: $version" CITATION.cff || fail "CITATION.cff has another version"
  else
    git diff --quiet main dev -- src pyproject.toml CITATION.cff ||
      fail "the package differs from the one on main; make a release instead"
  fi

  uv run python release/guard.py

  old=$(git rev-parse main)
  mapfile -t paths < <(grep -vE '^(#|$)' release/public-paths.txt)
  # Until the end, any failure returns to dev and undoes the commit and tag.
  # -f drops half-made changes; dev was clean.
  trap "git switch -qf dev; git update-ref refs/heads/main $old; ${tag:+git tag -d $tag 2>/dev/null || true;}
    echo 'publish: failed; main is unchanged' >&2" EXIT
  git switch -q main
  git rm -rq .
  git checkout dev -- "${paths[@]}"
  git -c core.hooksPath=/dev/null commit -q -m "$title" \
    -m "Built from dev at $(git rev-parse --short dev)."
  [ -z "$tag" ] || git tag -a "$tag" -m "$title"
  git switch -q dev
  uv run python release/guard.py --no-build --no-tests --history main
  trap - EXIT

  echo "publish: committed ${tag:-an update} on main. Review: git show --stat main"
  echo "Then push: git push origin main dev${tag:+ $tag}"
}

publish "$@"
