"""Print the minimized failures in pytest logs of the random bodies: triage.py LOG..."""

import re
import sys
from pathlib import Path

FAILURE = re.compile(
    r"((?:[A-Za-z]*(?:Error|Failed)): [^\n]*)(?:(?!Failing test case).)*?"
    r"Failing test case(.*?)(?:Explanation|\n\n\n|\Z)",
    re.S,
)

for name in sys.argv[1:]:
    lines = [re.sub(r"^\s*\|\s?", "", line) for line in Path(name).read_text().split("\n")]
    text = "\n".join(line[4:] if line.startswith("E   ") else line for line in lines)
    for match in FAILURE.finditer(text):
        case = match[2]
        source = re.search(r"def forward.*?return h\d+", case, re.S)
        init = [x.strip() for x in case.split("\n") if re.match(r"\s*self\.\w+ = ", x)]
        print(f"## {Path(name).name} {match[1][:150]}")
        print("  ", *re.findall(r"(?:ndim|traced)=\w+", case), "|", *init[:6])
        print("  ", source[0] if source else case[:300])
        print("  ", *re.findall(r"lengths.*|tile_size.*|accepted.*", case))
