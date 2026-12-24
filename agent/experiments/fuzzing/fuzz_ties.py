"""
Exact ties and special values: small integers in weights and inputs, so tiles round nothing and
every winner, value and gradient must equal the reference's exactly; some NaN, inf and -inf.
Not with Hardtanh: its gradient at NaN depends on the size of the tensor in torch (CPU).

    CUDA_VISIBLE_DEVICES= uv run python agent/experiments/fuzzing/fuzz_ties.py CASES SEED
"""

from __future__ import annotations

import random
import sys
import warnings

import torch
from torch import nn

from cmpool import MaxPool
from cmpool import Reduce
from cmpool._analysis import analyze
from cmpool._reference import reference_max_pool
from cmpool._reference import reference_reduce

warnings.simplefilter("ignore")
D = torch.float64
cases, number = int(sys.argv[1]), int(sys.argv[2])
pick = random.Random(number)
torch.manual_seed(number)
INF = float("inf")
bad = compared = 0
more = {"pool": 0, "reference": 0}  # gradients with NaN only there
for _case in range(cases):
    ndim = pick.choice([1, 2, 3])
    padded = pick.random() < 0.4
    layers: list[nn.Module] = []
    for _ in range(pick.randint(1, 2)):
        k = pick.randint(1, 3)
        p = pick.randint(0, k // 2) if padded else 0
        if pick.random() < 0.7:
            layer = [nn.Conv1d, nn.Conv2d, nn.Conv3d][ndim - 1](3, 3, k, pick.randint(1, 2), p)
            for t in layer.parameters():
                t.data = torch.randint(-1, 2, t.shape).to(D)
            layers += [layer, pick.choice([nn.ReLU(), nn.Threshold(0, -1), nn.Identity()])]
        else:
            layers += [[nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d][ndim - 1](k, 1, p)]
    body = nn.Sequential(*layers)
    size = [pick.randint(6, {1: 40, 2: 14, 3: 9}[ndim]) for _ in range(ndim)]
    x = torch.randint(-1, 2, (2, 3, *size)).to(D)
    special = pick.choice([None, None, INF, -INF, float("nan")])
    if special is not None:
        x[torch.rand(x.shape) < pick.choice([0.01, 0.3, 1.0])] = special
    lengths = torch.tensor([[pick.randint(6, n) for n in size] for _ in range(2)])
    kind = pick.choice(["max", "k", "grid", "sum", "logsumexp"])
    options = {"traced": padded, "tile_size": pick.choice([1, 4, 7, 50])}
    x.requires_grad_()
    try:
        analyze(body, ndim=ndim, traced=padded)
        smallest = Reduce(body, **options).geometry.min_size
    except ValueError:  # only layers without spatial dims
        continue
    if any(n < m for row in lengths.tolist() for n, m in zip(row, smallest, strict=True)):
        continue
    if kind in ("sum", "logsumexp"):
        pool = Reduce(body, op=kind, **options)
        got, want = pool(x, lengths=lengths), reference_reduce(body, x, op=kind, lengths=lengths)
        places = [torch.zeros(1)] * 2
    else:
        extra = {"k": {"k": 3}, "grid": {"output_size": (2,) * ndim}}.get(kind, {})
        pool = MaxPool(body, algorithm=pick.choice(["windows", "tiles"]), **options, **extra)
        try:
            got, first = pool(x, lengths=lengths, return_indices=True)
        except ValueError:  # fewer than 3 positions
            continue
        want, second = reference_max_pool(body, x, lengths=lengths, **extra)
        places = [first, second]
    compared += 1
    stream = pool.stream(lengths=lengths)
    for rows in x.detach().split(pick.randint(1, 9), 2):
        stream.update(rows)
    wrong = []
    exact = {"rtol": 0, "atol": 0} if kind != "logsumexp" else {}
    for name, a, b in (("value", got, want), ("stream", stream.result(), want)):
        if not torch.allclose(a, b, equal_nan=True, **exact):
            wrong.append(name)
    if not torch.equal(*places):
        wrong.append("winner")
    inputs = [x, *body.parameters()]
    a, b = (torch.autograd.grad(v.sum(), inputs, allow_unused=True) for v in (got, want))
    for g, h in zip(a, b, strict=True):
        g, h = (torch.zeros(1) if t is None else t for t in (g, h))
        # 0 * inf is NaN, and which zeros meet an inf depends on the windows and tiles, so with
        # special values only the elements that are finite in both can be compared.
        if special is not None:
            g, h = torch.broadcast_tensors(g, h)
            more["pool"] += bool((g.isnan() & ~h.isnan()).any())
            more["reference"] += bool((h.isnan() & ~g.isnan()).any())
            both = g.isfinite() & h.isfinite()
            g, h = g[both], h[both]
        if not torch.allclose(g, h, equal_nan=True):
            wrong.append("gradient")
            break
    if wrong:
        bad += 1
        if bad <= 6:
            print(wrong, kind, options, f"special {special}", size, lengths.tolist(), layers)
print(f"seed {number}: {compared} compared, {bad} differ; NaN gradients only in {more}")
