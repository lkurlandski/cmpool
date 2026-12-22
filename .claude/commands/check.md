---
description: Run every check (lint, format, types, tests, release tooling and guard) and report failures
---
Run these from the repository root and report each result. Do not stop at the first failure;
collect them all, then summarize what failed and the likely cause.

1. `scripts/check.sh` (`--gpu` or `--all` if a GPU is free: see `agent/workflow.md`)
2. `uv run ty check --config-file release/ty.toml` and `uv run pytest release/tests`
3. `uv run --group docs sphinx-build -W docs docs/_build`
4. `uv run python release/guard.py`

Do not "fix" a failure by weakening a check (skipping tests, adding ignores, loosening the
guard). If that seems necessary, stop and ask.
