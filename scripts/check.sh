#!/usr/bin/env bash
# Local check script (D32): lint, format, types, tests.
#   scripts/check.sh            CPU tests
#   scripts/check.sh --gpu      + GPU tests
#   scripts/check.sh --all      + GPU and slow tests, thorough hypothesis profile
set -euo pipefail
cd "$(dirname "$0")/.."
# Shared server: at most 16 CPU threads (docs/workflow.md).
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"

markers="not gpu and not slow"
case "${1:-}" in
  --gpu) markers="not slow" ;;
  --all) markers=""; export HYPOTHESIS_PROFILE=thorough ;;
  "") ;;
  *) echo "usage: $0 [--gpu|--all]" >&2; exit 2 ;;
esac

echo "== ruff";    uv run ruff check .
echo "== format";  uv run ruff format --check .
echo "== ty";      uv run ty check src tests
echo "== pytest";  uv run pytest -m "$markers"
