---
description: Run the release guard and explain any findings
---
Run `uv run python release/export.py --list` and `uv run python release/guard.py`.

For each finding, say which file and line, why it matched, and propose a fix: rephrase the
public text, move the file into `agent/`, or (only for a genuine false positive) an `[[allow]]`
entry with a reason. Ask before adding allow entries or changing `release/public-paths.txt`.
