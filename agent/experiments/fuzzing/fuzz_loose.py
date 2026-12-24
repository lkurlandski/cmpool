"""
Bodies the analysis can't follow, with `strict=False` and a geometry, and interleaved streams:

    CUDA_VISIBLE_DEVICES= uv run python agent/experiments/fuzzing/fuzz_loose.py CASES SEED
"""

from __future__ import annotations

import random
import sys
import warnings

import torch
from torch import Tensor
from torch import nn

from cmpool import Geometry
from cmpool import MaxPool
from cmpool import Reduce
from cmpool._reference import reference_max_pool
from cmpool._reference import reference_reduce

warnings.simplefilter("ignore")
D = torch.float64
cases, number = int(sys.argv[1]), int(sys.argv[2])
pick = random.Random(number)
torch.manual_seed(number)


class Loose(nn.Module):
    """Local, but with a branch on values and a view, which cannot be traced."""

    def __init__(self, ndim: int, k: int, s: int) -> None:
        super().__init__()
        self.c = [nn.Conv1d, nn.Conv2d, nn.Conv3d][ndim - 1](3, 4, k, s, dtype=D)

    def forward(self, x: Tensor) -> Tensor:
        h = self.c(x)
        if bool(h.detach().abs().max() < 0):
            h = h * 2
        return h.view(h.shape[0], 2, 2, -1).tanh().view(h.shape)


bad = compared = 0
for _case in range(cases):
    ndim, k, s = pick.choice([1, 2, 3]), pick.randint(1, 4), pick.randint(1, 3)
    body = Loose(ndim, k, s)
    g = Geometry((k,) * ndim, (s,) * ndim)
    kind = pick.choice(["windows", "tiles", "sum", "logsumexp"])
    options = {"geometry": g, "strict": False, "tile_size": pick.choice([1, 5, 16])}
    if kind in ("windows", "tiles"):
        pool: nn.Module = MaxPool(body, algorithm=kind, **options)
    else:
        pool = Reduce(body, op=kind, **options)
    size = [pick.randint(k, {1: 50, 2: 16, 3: 9}[ndim]) for _ in range(ndim)]
    xs = [torch.randn(2, 3, *size, dtype=D, requires_grad=True) for _ in range(2)]
    wants, streams = [], [pool.stream(), pool.stream()]
    for x in xs:
        lengths = torch.tensor([[pick.randint(k, n) for n in size] for _ in range(2)])
        for sizes in (lengths, None):
            if kind in ("windows", "tiles"):
                want = reference_max_pool(body, x, geometry=g, lengths=sizes)
                want = want[0] if isinstance(want, tuple) else want
            else:
                want = reference_reduce(body, x, op=kind, geometry=g, lengths=sizes)
            got = pool(x, lengths=sizes)
            inputs = [x, *body.parameters()]
            a, b = (torch.autograd.grad(y.square().sum(), inputs) for y in (got, want))
            same = all(torch.allclose(p, q) for p, q in zip((got, *a), (want, *b), strict=True))
            compared += 1
            if not same:
                bad += 1
                print("WRONG", kind, options, size, sizes)
        wants.append(want.detach())
    chunks = [list(x.detach().split(pick.randint(1, 7), 2)) for x in xs]
    while any(chunks):  # rows of the two inputs in a random order
        i = pick.choice([i for i in range(2) if chunks[i]])
        streams[i].update(chunks[i].pop(0))
    for stream, want in zip(streams, wants, strict=True):
        if not torch.allclose(stream.result(), want):
            bad += 1
            print("WRONG stream", kind, options, size)
print(f"seed {number}: {compared} calls and {2 * cases} streams compared, {bad} differ")
