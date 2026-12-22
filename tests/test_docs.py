"""
Every Python snippet in the user docs runs (on CPU).

The snippets of one file run in order in one namespace, as a reader would type them.
"""

import re
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
DOCS = ["README.md", "docs/guide.md"]


def snippets(path: Path) -> list[str]:
    return re.findall(r"^```python\n(.*?)^```", path.read_text(), flags=re.M | re.S)


@pytest.mark.parametrize("doc", DOCS)
def test_doc_snippets_run(doc: str, monkeypatch: pytest.MonkeyPatch) -> None:
    found = snippets(ROOT / doc)
    assert found, f"{doc} has no Python snippets"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.manual_seed(0)
    namespace: dict = {"__name__": "__doc_snippets__"}
    for i, code in enumerate(found):
        exec(compile(code, f"{doc} snippet {i + 1}", "exec"), namespace)
