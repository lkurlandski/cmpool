"""
Prototypes of cheaper masks for D112, patched in from outside: `src` is unchanged. Eager training
steps on one GPU, interleaved, against bodies without the masks ("off"; "again" is the noise).

    now       the masks as they are
    inside    no such masks in tiles that lie inside every sample
    divisor   a division masks its divisor only
    both      the two together
    all       both, and tiles inside every sample skip the masks of padded layers, too

    CUDA_VISIBLE_DEVICES=0 python agent/experiments/nan-gradients/ideas.py CASES VARIANTS POOLS

CASES are digits, VARIANTS and POOLS comma-separated (optional, all by default). `12345
off,now,both,all mean` takes about a minute. Also checks that the gradients of every variant are
finite and equal those of "now" ("rerun": two runs of "now").
"""

import statistics
import sys
import time
import warnings

import torch
from torch import Tensor
from torch import nn

from cmpool import _analysis
from cmpool import functional
from cmpool._geometry import input_extent

warnings.simplefilter("ignore")
torch.cuda.set_device(0)
MIB = 2**20
SINGULAR = dict(_analysis._SINGULAR)
VARIANTS = ("off", "again", "now", "inside", "divisor", "both", "all")
VARIANTS = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else VARIANTS
POOLS = sys.argv[3].split(",") if len(sys.argv) > 3 else ("mean", "tiles", "windows")
kind = "now"  # the variant that is analyzed or running
inside = False  # whether the tile that is running lies inside every sample
lowest: tuple[int, ...] = ()  # the smallest sample's size
seen = [0, 0]  # tiles inside, all tiles

run_tile = functional.run_tile
mask_end = _analysis._mask_end
clear_padding = _analysis._clear_padding
avg_divisor = _analysis._avg_divisor
pointwise = _analysis._Interpreter._pointwise


def patched_run_tile(run, body, x, plan, tile, *args, **kwargs):
    global inside
    per_tile = tuple(b - a for a, b in zip(tile.out_start, tile.out_stop, strict=True))
    extent = input_extent(plan.geometry, per_tile)
    inside = all(a + e <= n for a, e, n in zip(tile.in_start, extent, lowest, strict=True))
    seen[0] += inside
    seen[1] += 1
    try:
        return run_tile(run, body, x, plan, tile, *args, **kwargs)
    finally:
        inside = False


def patched_mask_end(x, ends, counts, fill, axes=None, in_place=False):
    if inside and (kind == "all" or (axes is not None and kind in ("inside", "both"))):
        return x
    return mask_end(x, ends, counts, fill, axes, in_place)


def patched_pointwise(self, node, leaves):
    out = pointwise(self, node, leaves)
    name = _analysis._operation_name(node).removesuffix("_")
    spec = node.meta.get("cmpool_singular")
    if spec and kind in ("divisor", "both", "all") and name in _analysis._DIVISIONS:
        node.meta["cmpool_singular"] = (spec[0], [i for i in spec[1] if i[0] is node.args[1]])
    return out


functional.run_tile = patched_run_tile
_analysis._mask_end = patched_mask_end
_analysis._clear_padding = lambda y, *a: y if inside and kind == "all" else clear_padding(y, *a)
_analysis._avg_divisor = lambda y, *a: y if inside and kind == "all" else avg_divisor(y, *a)
_analysis._Interpreter._pointwise = patched_pointwise


class Body(nn.Module):
    """Padded convs with ReLU, and `last` after each conv or only at the end."""

    def __init__(self, conv: type, width: int, depth: int, every: bool, last: str) -> None:
        super().__init__()
        self.every, self.last = every, last
        self.convs = nn.ModuleList(
            conv(width if i else 8, width, 3, padding=1, bias=False) for i in range(depth)
        )

    def forward(self, x: Tensor) -> Tensor:
        for i, conv in enumerate(self.convs):
            x = conv(x).relu()
            if self.every or i == len(self.convs) - 1:
                if self.last == "divide":
                    x = x / (x.sum(1, keepdim=True) + 1)
                else:
                    x = (x + 1e-3).sqrt()
        return x


# fmt: off
CASES = [  # name, conv, width, depth, after every conv, operation, input size, tile size
    ("1D, 1 conv, divide", nn.Conv1d, 64, 1, False, "divide", (2**22,), 2**20),
    ("1D, 4 convs, divide", nn.Conv1d, 64, 4, False, "divide", (2**22,), 2**20),
    ("1D, 4 convs, sqrt", nn.Conv1d, 64, 4, False, "sqrt", (2**22,), 2**20),
    ("2D, 8 convs, divide", nn.Conv2d, 64, 8, False, "divide", (1024, 1024), 512),
    ("2D, 8 convs, all divide", nn.Conv2d, 64, 8, True, "divide", (1024, 1024), 512),
    ("2D, 8 convs, all sqrt", nn.Conv2d, 64, 8, True, "sqrt", (1024, 1024), 512),
]
# fmt: on


def step(body: nn.Module, x: Tensor, lengths: Tensor | None, tile: int, pool: str):
    options = {"tile_size": tile, "traced": True, "lengths": lengths}
    body.zero_grad()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if pool == "mean":
        y = functional.reduce(body, x, op="mean", **options)
    else:
        y = functional.max_pool(body, x, algorithm=pool, **options)
    y.sum().backward()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1e3, torch.cuda.max_memory_allocated()


for number in map(int, sys.argv[1]):
    name, conv, width, depth, every, last, size, tile = CASES[number]
    bodies = {}
    for kind in VARIANTS:
        _analysis._SINGULAR.clear()
        _analysis._SINGULAR.update({} if kind in ("off", "again") else SINGULAR)
        torch.manual_seed(0)
        bodies[kind] = Body(conv, width, depth, every, last).cuda()
        _analysis.analyze(bodies[kind], ndim=len(size), traced=True)
    for batch in ("equal", "ragged"):
        if batch == "equal":
            x, lengths, lowest = torch.randn(1, 8, *size, device="cuda"), None, size
        else:  # one full sample, and one of 60% of it per dim
            x = torch.randn(2, 8, *size, device="cuda")
            shares = torch.tensor([1.0, 0.6])
            lengths = torch.stack([(shares * n).long() for n in size], dim=1)
            lowest = tuple(lengths.min(0).values.tolist())
            lengths = lengths[:, 0] if len(size) == 1 else lengths
        for pool in POOLS:
            grads = {}
            for kind in VARIANTS:
                seen[:] = [0, 0]
                step(bodies[kind], x, lengths, tile, pool)
                grads[kind] = [p.grad.clone() for p in bodies[kind].parameters()]
            kind = "now"
            step(bodies[kind], x, lengths, tile, pool)
            rerun = [p.grad.clone() for p in bodies[kind].parameters()]
            share = f"{seen[0]}/{seen[1]}"
            fixed = [k for k in VARIANTS if k not in ("off", "again")]
            worst, noise = (
                max(
                    ((a - b).abs().max() / b.abs().max()).item()
                    for other in others
                    for a, b in zip(other, grads["now"], strict=True)
                )
                for others in ([grads[k] for k in fixed], [rerun])
            )
            finite = all(g.isfinite().all() for k in fixed for g in grads[k])
            runs = {k: [] for k in bodies}
            begin = time.time()
            while len(runs["now"]) < 4 or (time.time() - begin < 1.5 and len(runs["now"]) < 40):
                order = VARIANTS if len(runs["now"]) % 2 else VARIANTS[::-1]
                for kind in order:
                    runs[kind].append(step(bodies[kind], x, lengths, tile, pool))
            ms = {k: statistics.median(t for t, _ in v[1:]) for k, v in runs.items()}
            peak = {k: v[-1][1] for k, v in runs.items()}
            cells = " ".join(
                f"{k} {ms[k] / ms['off'] - 1:+.1%}/{peak[k] / peak['off'] - 1:+.0%}"
                for k in VARIANTS[1:]
            )
            print(
                f"{name:24} {batch:6} {pool:7} inside {share:5} off {ms['off']:7.1f} ms | {cells} "
                f"| finite {finite}, grad diff {worst:.0e}, rerun {noise:.0e}",
                flush=True,
            )
        del x
        torch.cuda.empty_cache()
