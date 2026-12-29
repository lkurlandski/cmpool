"""
GPU training steps with the masks of D112 and without, interleaved ("again" is a second body without
masks: the noise). Uses the GPU alone. COMPILE is 0 or 1; CASES are digits, the bodies to run:

    CUDA_VISIBLE_DEVICES=0 uv run python agent/experiments/nan-gradients/cost.py COMPILE CASES

All six eager cases take about 80 s; compiled ones longer, so run them in parts. Only samples of one
size so far.
"""

import statistics
import sys
import time
import warnings

import torch
from torch import Tensor
from torch import nn

from cmpool import _analysis
from cmpool.functional import max_pool
from cmpool.functional import reduce

warnings.simplefilter("ignore")
compiled, chosen = bool(int(sys.argv[1])), sys.argv[2]
torch.cuda.set_device(0)
singular = dict(_analysis._SINGULAR)
MIB = 2**20


class Body(nn.Module):
    """Padded convs with ReLU and a division: after each conv, or only at the end."""

    def __init__(self, conv: type, width: int, depth: int, every: bool) -> None:
        super().__init__()
        self.every = every
        self.convs = nn.ModuleList(
            conv(width if i else 8, width, 3, padding=1) for i in range(depth)
        )

    def forward(self, x: Tensor) -> Tensor:
        for i, conv in enumerate(self.convs):
            x = conv(x).relu()
            if self.every or i == len(self.convs) - 1:
                x = x / (x.sum(1, keepdim=True) + 1)
        return x


# fmt: off
CASES = [  # name, conv, width, depth, division after every conv, input size, tile size
    ("1D, 1 conv", nn.Conv1d, 64, 1, False, (2**22,), 2**20),
    ("1D, 4 convs", nn.Conv1d, 64, 4, False, (2**22,), 2**20),
    ("2D, 4 convs", nn.Conv2d, 64, 4, False, (2048, 2048), 1024),
    ("2D, 8 convs", nn.Conv2d, 64, 8, False, (2048, 2048), 1024),
    ("2D, 8 convs, all divide", nn.Conv2d, 64, 8, True, (2048, 2048), 1024),
    ("3D, 4 convs", nn.Conv3d, 32, 4, False, (192, 192, 192), 96),
]
# fmt: on


def step(body: nn.Module, x: Tensor, tile: int, pool: str) -> tuple[float, int]:
    """Milliseconds and peak bytes of one training step."""
    options = {"tile_size": tile, "traced": True, "compile_options": {} if compiled else None}
    body.zero_grad()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    y = reduce(body, x, op="mean", **options) if pool == "mean" else max_pool(body, x, **options)
    y.sum().backward()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1e3, torch.cuda.max_memory_allocated()


for number, (name, conv, width, depth, every, size, tile) in enumerate(CASES):
    if str(number) not in chosen:
        continue
    x = torch.randn(1, 8, *size, device="cuda")
    bodies = {}
    for kind in ("without", "again", "with"):  # the masks are fixed when a body is analyzed
        _analysis._SINGULAR.clear()
        _analysis._SINGULAR.update(singular if kind == "with" else {})
        torch.manual_seed(0)
        bodies[kind] = Body(conv, width, depth, every).cuda()
        _analysis.analyze(bodies[kind], ndim=len(size), traced=True)
    for pool in ("mean", "max"):
        runs = {kind: [] for kind in bodies}
        begin = time.time()
        while len(runs["with"]) < 8 or (time.time() - begin < 2.5 and len(runs["with"]) < 60):
            order = list(bodies) if len(runs["with"]) % 2 else list(bodies)[::-1]
            for kind in order:
                runs[kind].append(step(bodies[kind], x, tile, pool))
        ms = {k: statistics.median(t for t, _ in v[3:]) for k, v in runs.items()}
        peak = {k: v[-1][1] / MIB for k, v in runs.items()}
        print(
            f"{'compiled' if compiled else 'eager'} {name:24} {pool:4} "
            f"{ms['without']:8.2f} -> {ms['with']:8.2f} ms ({ms['with'] / ms['without'] - 1:+.1%}, "
            f"noise {ms['again'] / ms['without'] - 1:+.1%}), "
            f"{peak['without']:.0f} -> {peak['with']:.0f} MiB",
            flush=True,
        )
