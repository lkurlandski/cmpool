"""The failures in pytest logs of the fuzzers, briefly: show.py LOG..."""

import re
import sys
from pathlib import Path

for name in sys.argv[1:]:
    text = Path(name).read_text()
    if "Failing test case" not in text:
        continue
    lines = [x[4:] if x.startswith("E   ") else x for x in text.split("\n")]
    keep = re.compile(
        r"\s*(self\.|def forward|h\d+ = |return h|accepted|dropout|layout|x \(|stream|different|"
        r"options|F\.|h\d+[ .])|.*(Error|assert )|.*fuzz_\w+\.py:\d+: "
    )
    print(f"## {name}")
    print("\n".join(x[:330] for x in lines if keep.match(x) and "site-packages" not in x)[:3500])
