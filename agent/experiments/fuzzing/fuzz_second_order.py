"""
Second-order gradients of random conv stacks, against plain torch (smooth activations):

    CUDA_VISIBLE_DEVICES= uv run python agent/experiments/fuzzing/fuzz_second_order.py N SEED
"""

from __future__ import annotations

import random
import sys

import torch
from torch import nn

from cmpool import AttentionPool
from cmpool import MaxPool
from cmpool import Reduce

D = torch.float64
count, seed = int(sys.argv[1]), int(sys.argv[2])
pick = random.Random(seed)
torch.manual_seed(seed)
bad = 0
for _case in range(count):
    ndim = pick.choice([1, 1, 2])
    padded = pick.random() < 0.5
    conv = [nn.Conv1d, nn.Conv2d][ndim - 1]
    layers: list[nn.Module] = []
    for _ in range(pick.randint(1, 3)):
        padding = pick.randint(0, 2) if padded else 0
        layers += [conv(3, 3, pick.randint(1, 3), pick.randint(1, 2), padding, dtype=D)]
        layers += [pick.choice([nn.Tanh, nn.Softplus, nn.GELU])()]
    body = nn.Sequential(*layers)
    x = torch.randn(2, 3, *[{1: 40, 2: 18}[ndim]] * ndim, dtype=D, requires_grad=True)
    kind = pick.choice(["windows", "tiles", "k", "sum", "mean", "logsumexp", "attention"])
    options = {"traced": padded, "tile_size": pick.choice([5, 9, 30])}
    if kind in ("windows", "tiles", "k"):
        k = 2 if kind == "k" else None
        algorithm = pick.choice(["windows", "tiles"]) if kind == "k" else kind
        pool: nn.Module = MaxPool(body, algorithm=algorithm, k=k, **options)
    else:
        op = AttentionPool(3, hidden=2).to(D) if kind == "attention" else kind
        if kind == "attention":
            nn.init.normal_(op.query)
        pool = Reduce(body, op=op, **options)

    def plain(x: torch.Tensor) -> torch.Tensor:
        y = body(x).flatten(2)  # noqa: B023
        if kind == "k":  # noqa: B023
            return y.topk(2, 2).values
        if kind == "attention":  # noqa: B023
            return pool.op(y)  # noqa: B023
        if kind in ("windows", "tiles"):  # noqa: B023
            return y.amax(2)
        return getattr(y, kind)(2)  # noqa: B023

    inputs = [x, *pool.parameters()]
    results = []
    for f in (pool, plain):
        first = torch.autograd.grad(f(x).square().sum(), inputs, create_graph=True)
        penalty = sum(g.square().sum() for g in first)
        results.append(torch.autograd.grad(penalty, inputs, allow_unused=True))
    for a, b in zip(*results, strict=True):
        a, b = (torch.zeros(()) if t is None else t for t in (a, b))
        if not torch.allclose(a, b, rtol=1e-6, atol=1e-6):
            bad += 1
            print("WRONG", kind, options, x.shape, body)
            break
print(f"seed {seed}: {count} cases, {bad} wrong")
