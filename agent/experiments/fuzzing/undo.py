"""Take back each fix in a copy of the repo and run the tests: undo.py EMPTY_DIR (repo root)"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
SOURCE = (ROOT / "src/cmpool/_analysis.py").read_text()
FIXES = {
    "ipow": ("operator.ipow, (self, other)", "operator.pow, (self, other)"),
    "empty dim": ("dim is None or (not isinstance(dim, int) and len(dim) == 0)", "dim is None"),
    "buffer writes": ("if func._schema.is_mutable:", "if False:"),
    "bias": (
        'if any(isinstance(v, _DERIVED) for v in _leaves((args[2:], kwargs.get("bias")))):',
        "if False:",
    ),
    "live buffers": ("proxy_buffer_attributes = True", "proxy_buffer_attributes = False"),
    "numbers": ("source is None or number or", "source is None or"),
    "mT": ("        return _Attribute(self, k)", "        return fx.proxy.Attribute(self, k)"),
}

runs = []
for i, (name, (fixed, undone)) in enumerate(FIXES.items()):
    assert SOURCE.count(fixed) == 1, name
    copy = Path(sys.argv[1]).resolve() / str(i)
    for part in ("src", "tests"):
        shutil.copytree(ROOT / part, copy / part)
    shutil.copy(ROOT / "pyproject.toml", copy)
    (copy / "src/cmpool/_analysis.py").write_text(SOURCE.replace(fixed, undone))
    env = {
        **os.environ,
        "PYTHONPATH": str(copy / "src"),
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
    }
    for test in ("tests/test_operations.py", "tests/test_random_bodies.py"):
        command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", test]
        run = subprocess.Popen(command, cwd=copy, env=env, stdout=subprocess.PIPE, text=True)
        runs.append((name, test, run))
for name, test, run in runs:
    print(f"{name:14}{test:30}{run.communicate()[0].strip().splitlines()[-1]}")
