"""PostToolUse hook for Edit/Write: format Python files and flag private strings early.

Reads the hook payload on stdin. Formats edited .py files with ruff. If the file is on the
public allowlist, runs the release guard's content scan on it and, on a match, exits 2 so the
finding is fed back to the session immediately instead of surfacing at release time.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

project = Path(os.environ.get("CLAUDE_PROJECT_DIR", Path(__file__).resolve().parents[2]))
payload = json.load(sys.stdin)
file_path = payload.get("tool_input", {}).get("file_path")
if not file_path or not Path(file_path).is_file():
    sys.exit(0)

if file_path.endswith((".py", ".pyi")):
    subprocess.run(
        ["uv", "run", "--quiet", "--frozen", "ruff", "format", "--quiet", file_path],
        cwd=project,
        check=False,
    )

guard = subprocess.run(
    ["uv", "run", "--quiet", "--frozen", "python", "release/guard.py", "--check-file", file_path],
    cwd=project,
    capture_output=True,
    text=True,
    check=False,
)
if guard.returncode == 1:
    sys.stderr.write(
        "Release guard: this file is public but contains private/AI-specific text. "
        "Rephrase it, or add a justified [[allow]] entry in release/guard.toml:\n" + guard.stdout
    )
    sys.exit(2)
