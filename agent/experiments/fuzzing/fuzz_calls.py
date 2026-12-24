"""
Every way to spell a call: each operation with a handler of its own in the analysis, with its
arguments given by position, by keyword and under numpy's names, as function and as method.

    CUDA_VISIBLE_DEVICES= uv run python agent/experiments/fuzzing/fuzz_calls.py

The analysis must accept a call and pool like plain torch, or raise a ValueError.
"""

from __future__ import annotations

import collections
import traceback
import warnings

import torch
from torch import nn
from torch.nn import functional as F

from cmpool import _analysis
from cmpool._reference import reference_reduce
from cmpool.functional import reduce

warnings.simplefilter("ignore")
torch.manual_seed(0)
D = torch.float64
GLOBALS = {"torch": torch, "F": F, "nn": nn}

# name: (arguments after the input as (name, values), what brings the result back to (B, C, S)).
# `h` is (B, 4, S), or with "last" (B, S, 4). Every value is tried.
BACK = {"": "{y}", "un1": "({y}).unsqueeze(1)", "mT": "({y}).mT", "first": "({y})[0]",
        "both": "({y})[0].unsqueeze(1)", "cat": "torch.cat({y}, 1)", "stack": "torch.stack({y}, 1)",
        "flat": "({y}).flatten(1, 2)", "last1": "({y}).unsqueeze(-1).mT"}  # fmt: skip
DIM = ["1", "-2", "(1,)", "[1]", "2", "0", "None", "()"]
CALLS: dict[str, tuple[list[tuple[str, list[str]]], str]] = {
    "permute": ([("dims", ["(0, 2, 1)", "[0, -1, 1]", "(0, 1, 2)"])], "mT|"),
    "transpose": ([("dim0", ["1", "-1"]), ("dim1", ["2", "-2"])], "mT|"),
    "swapaxes": ([("axis0", ["1"]), ("axis1", ["2", "-1"])], "mT"),
    "swapdims": ([("dim0", ["1"]), ("dim1", ["2", "-1"])], "mT"),
    "movedim": ([("source", ["1", "(1, 2)"]), ("destination", ["2", "(2, 1)", "-1"])], "mT"),
    "moveaxis": ([("source", ["1", "[1]"]), ("destination", ["2", "[-1]"])], "mT"),
    "unsqueeze": ([("dim", ["1", "2", "-3"])], "flat"),
    "flatten": ([("start_dim", ["1", "0"]), ("end_dim", ["1", "-2", "-1"])], ""),
    "unflatten": ([("dim", ["1", "-2"]), ("sizes", ["(2, 2)", "[2, -1]", "(4,)"])], "flat|"),
    "chunk": ([("chunks", ["2"]), ("dim", ["1", "-2", "0", "2"])], "first|cat"),
    "split": ([("split_size", ["2", "[1, 3]"]), ("dim", ["1", "-2", "2"])], "first|cat"),
    "tensor_split": ([("indices_or_sections", ["2", "(1, 2)"]), ("dim", ["1", "-2"])], "first|cat"),
    "unbind": ([("dim", ["1", "-2", "2"])], "stack|both"),
    "softmax": ([("dim", ["1", "-2", "2"]), ("dtype", ["torch.float64", "None"])], ""),
    "log_softmax": ([("dim", ["1", "-2", "2"]), ("dtype", ["torch.float64"])], ""),
    "cumsum": ([("dim", ["1", "-2", "2"]), ("dtype", ["torch.float64"])], ""),
    "cumprod": ([("dim", ["1", "-2", "2"])], ""),
    "matmul": ([("other", ["self.m", "self.v", "self.s", "x.mT"])], "last"),
    "size": ([("dim", ["1", "-2", "2"])], "size"),
    **{n: ([("dim", DIM), ("keepdim", ["True", "False"])], "un1|")
       for n in ("sum", "mean", "amax", "amin", "logsumexp", "nansum", "nanmean", "prod")},
    **{n: ([("dim", DIM), ("keepdim", ["True", "False"])], "first|both")
       for n in ("max", "min", "median")},
    **{n: ([("dim", ["1", "-2", "2", "None"]), ("keepdim", ["True"])], "double")
       for n in ("argmax", "argmin", "all", "any")},
}  # fmt: skip
FUNCTIONAL: dict[str, tuple[list[tuple[str, list[str]]], str]] = {
    "F.softmax": ([("dim", ["1", "-2", "2", "None"])], ""),
    "F.softmin": ([("dim", ["1", "2"])], ""),
    "F.log_softmax": ([("dim", ["1", "2"])], ""),
    "F.normalize": ([("p", ["2.0", "1"]), ("dim", ["1", "-2", "2", "(1,)"]),
                     ("eps", ["1e-6"])], ""),
    "F.glu": ([("dim", ["1", "-2", "2"])], ""),
    "F.linear": ([("weight", ["self.m", "self.v"]), ("bias", ["None", "self.v"])], "last"),
    "F.layer_norm": ([("normalized_shape", ["(4,)", "[4]"]), ("weight", ["self.v"]),
                      ("bias", ["None"]), ("eps", ["1e-6"])], "last"),
    "F.rms_norm": ([("normalized_shape", ["(4,)"]), ("weight", ["self.v"])], "last"),
    "F.conv1d": ([("weight", ["self.w"]), ("bias", ["None", "self.v"]), ("stride", ["1", "(2,)"]),
                  ("padding", ["0", "(1,)", "'same'", "'valid'"]), ("dilation", ["1", "[2]"]),
                  ("groups", ["1"])], ""),
    "F.max_pool1d": ([("kernel_size", ["3", "(3,)"]), ("stride", ["None", "2", "(1,)"]),
                      ("padding", ["0", "1"]), ("dilation", ["1"]),
                      ("ceil_mode", ["False", "True"]), ("return_indices", ["False"])], ""),
    "F.avg_pool1d": ([("kernel_size", ["3", "(3,)"]), ("stride", ["2", "(1,)"]),
                      ("padding", ["0", "1"]), ("ceil_mode", ["False", "True"]),
                      ("count_include_pad", ["True", "False"])], ""),
    "F.pad": ([("pad", ["(1, 2)", "[0, 1]", "(0, 0)", "()", "(0, 0, 1, 0)", "(-1, 0)"]),
               ("mode", ["'constant'", "'reflect'"]), ("value", ["None", "0.5", "1"])], ""),
}  # fmt: skip
NUMPY = {"dim": "axis", "keepdim": "keepdims"}


def spellings(name: str, params: list[tuple[str, list[str]]], functional: bool) -> set[str]:
    """Calls of `name` on {h}, for each value of each argument, spelled in every way."""
    out = set()
    first = [values[0] for _, values in params]
    variants = {tuple(first)}
    for i, (_, values) in enumerate(params):
        variants |= {(*first[:i], v, *first[i + 1 :]) for v in values}
    for values in variants:
        for count in range(len(params) + 1):  # leave out the last ones
            for positional in range(count + 1):
                for names in ({}, NUMPY):
                    keywords = [
                        f"{names.get(n, n)}={v}"
                        for (n, _), v in zip(
                            params[positional:count], values[positional:count], strict=True
                        )
                    ]
                    rest = [*values[:positional], *keywords]
                    if functional:
                        out.add(f"{name}({', '.join(['{h}', *rest])})")
                        if positional == 0:
                            out.add(f"{name}({', '.join(['input={h}', *rest])})")
                            out.add(f"{name}({', '.join([*rest, 'input={h}'])})")
                    else:
                        out.add(f"{{h}}.{name}({', '.join(rest)})")
    return out


class Body(nn.Module):
    def __init__(self, code: str) -> None:
        super().__init__()
        self.conv = nn.Conv1d(4, 4, 2, dtype=D)
        self.m = nn.Parameter(torch.randn(4, 4, dtype=D))
        self.v = nn.Parameter(torch.randn(4, dtype=D))
        self.s = nn.Parameter(torch.randn(1, 4, 4, dtype=D))
        self.w = nn.Parameter(torch.randn(4, 4, 3, dtype=D))
        self.code = code
        scope: dict = {}
        exec(f"def run(self, x):\n    h = self.conv(x)\n    return {code}", GLOBALS, scope)
        self.run = scope["run"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.run(self, x)


counts: collections.Counter = collections.Counter()
problems: dict[str, list[str]] = {}
codes = set()
for name, (params, back) in CALLS.items():
    calls = spellings(name, params, functional=False)
    if hasattr(torch, name):
        calls |= spellings(f"torch.{name}", params, functional=True)
    codes |= {(name, c, back) for c in calls}
for name, (params, back) in FUNCTIONAL.items():
    codes |= {(name, c, back) for c in spellings(name, params, functional=True)}
x = torch.randn(2, 4, 19, dtype=D)
for name, call, backs in sorted(codes):
    for back in backs.split("|"):
        if back == "last":
            forms = [f"({call.format(h='h.mT')}).mT", f"({call.format(h='h.mT')}).unsqueeze(1)"]
        elif back == "size":
            forms = [f"h * {call.format(h='h')}"]
        elif back == "double":
            forms = [
                f"({call.format(h='h')}).double()",
                f"({call.format(h='h')}).double().unsqueeze(1)",
            ]
        else:
            forms = [BACK[back].format(y=call.format(h="h"))]
        for code in forms:
            body = Body(code)
            try:
                y = body(x)
                assert y.dim() == 3 and y.shape[0] == 2 and y.is_floating_point()
            except Exception:
                counts["torch rejects"] += 1
                continue
            for traced in (False, True):
                try:
                    g = _analysis.analyze(body, ndim=1, traced=traced).geometry
                except ValueError as error:
                    counts["rejected"] += 1
                    if "allowlist" in str(error) or "trace" in str(error):
                        counts[f"unknown {name}"] += 1
                    continue
                except Exception as error:
                    where = traceback.extract_tb(error.__traceback__)[-1].lineno
                    key = f"{type(error).__name__} {str(error)[:60]} @{where}"
                    problems.setdefault(key, []).append(code)
                    continue
                try:
                    got = reduce(body, x, op="sum", geometry=g, traced=traced, tile_size=6)
                    want = reference_reduce(body, x, op="sum", geometry=g)
                    same = torch.allclose(got, want, rtol=1e-8, atol=1e-8)
                    counts["matches" if same else "WRONG"] += 1
                    if not same:
                        problems.setdefault("WRONG RESULT", []).append(code)
                except Exception as error:
                    problems.setdefault(
                        f"run: {type(error).__name__} {str(error)[:90]}", []
                    ).append(code)
print(dict(counts))
for key, found in problems.items():
    print(f"## {key}: {len(found)} calls, e.g. {list(dict.fromkeys(found))[:4]}")
