"""
Milliseconds and peak MiB of GPU training steps with bodies that divide or take square roots, for
the `cmpool` on PYTHONPATH. To compare commits, run it on a copy of each (`git archive COMMIT src`):

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=COPY/src python agent/experiments/nan-gradients/cost.py \
        COMPILE CASES POOLS

COMPILE is 0 or 1, CASES are digits, POOLS are of mean, tiles and windows, comma-separated. Batches
have two samples of the full size, or one ("ragged") that is 60% of the other per dim.
"""

import statistics
import sys
import time
import warnings

import torch
from torch import Tensor
from torch import nn

from cmpool.functional import max_pool
from cmpool.functional import reduce

warnings.simplefilter("ignore")
torch.cuda.set_device(0)
compiled, chosen, pools = bool(int(sys.argv[1])), sys.argv[2], sys.argv[3].split(",")


class Body(nn.Module):
    """Padded convs with ReLU, and an operation after each conv or only at the end."""

    def __init__(self, conv: type, width: int, depth: int, every: bool, last: str) -> None:
        super().__init__()
        self.every, self.last = every, last
        self.convs = nn.ModuleList(
            conv(width if i else 8, width, 3, padding=1) for i in range(depth)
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
    ("2D, 8 convs, divide", nn.Conv2d, 64, 8, False, "divide", (1024, 1024), 512),
    ("2D, 8 convs, all divide", nn.Conv2d, 64, 8, True, "divide", (1024, 1024), 512),
    ("2D, 8 convs, all sqrt", nn.Conv2d, 64, 8, True, "sqrt", (1024, 1024), 512),
    ("3D, 4 convs, divide", nn.Conv3d, 32, 4, False, "divide", (160, 160, 160), 64),
    ("3D, 4 convs, all sqrt", nn.Conv3d, 32, 4, True, "sqrt", (160, 160, 160), 64),
]
# fmt: on

for name, conv, width, depth, every, last, size, tile in (CASES[int(c)] for c in chosen):
    torch.manual_seed(0)
    body = Body(conv, width, depth, every, last).cuda()
    x = torch.randn(2, 8, *size, device="cuda")
    short = torch.tensor([size, [int(0.6 * n) for n in size]])
    options = {"tile_size": tile, "traced": True, "compile_options": {} if compiled else None}
    for pool in pools:
        for batch, lengths in ("equal", None), ("ragged", short[:, 0] if len(size) == 1 else short):
            times: list[float] = []
            begin = time.time()
            while len(times) < 5 or (time.time() - begin < 1.0 and len(times) < 40):
                body.zero_grad()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                if pool == "mean":
                    y = reduce(body, x, op="mean", lengths=lengths, **options)
                else:
                    y = max_pool(body, x, algorithm=pool, lengths=lengths, **options)
                y.sum().backward()
                torch.cuda.synchronize()
                times.append((time.perf_counter() - start) * 1e3)
            assert all(p.grad.isfinite().all() for p in body.parameters())
            ms, peak = statistics.median(times[2:]), torch.cuda.max_memory_allocated() / 2**20
            kind = "compiled" if compiled else "eager"
            print(f"{kind:8} {name:24} {pool:7} {batch:6} {ms:8.2f} {peak:7.0f}", flush=True)
