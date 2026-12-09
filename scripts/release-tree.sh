#!/usr/bin/env bash
# Development only (not released): export the public files of a commit to a directory, for the
# history-less release branch `main` (D81; docs/experiments/step9-dev-material-plan.md).
#
# Usage: scripts/release-tree.sh DEST [COMMIT]   (COMMIT default HEAD; DEST must not exist)
#
# The list below is an allowlist: a new file is private until it is added here.
set -euo pipefail
cd "$(dirname "$0")/.."

public=(
  .gitignore CHANGELOG.md CITATION.cff CONTRIBUTING.md LICENSE README.md pyproject.toml uv.lock
  scripts/check.sh src tests
  docs/guide.md docs/limits.md docs/design.md docs/body-validation.md docs/prior-work.md
  demos/README.md demos/common.py demos/scaling.py demos/summarize.py demos/tcia.sh
  demos/run_all.sh demos/genome1d demos/mammogram2d demos/ct3d demos/benchmarks
)

dest=${1:?usage: scripts/release-tree.sh DEST [COMMIT]}
commit=${2:-HEAD}
if [[ -e $dest ]]; then echo "release-tree.sh: $dest exists" >&2; exit 1; fi
mkdir -p "$dest"
git archive "$commit" -- "${public[@]}" | tar -x -C "$dest"
echo "release-tree.sh: $(find "$dest" -type f | wc -l) files from $(git rev-parse --short "$commit") in $dest"
