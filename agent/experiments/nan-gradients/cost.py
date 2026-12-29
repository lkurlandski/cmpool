"""
GPU training steps with the masks of D112 and without, interleaved ("again" is a second body without
masks: the noise). Uses the GPU alone. COMPILE is 0 or 1; CASES are digits, the bodies to run:

    CUDA_VISIBLE_DEVICES=0 uv run python agent/experiments/nan-gradients/cost.py COMPILE CASES

All six eager cases take about 80 s; compiled ones longer, so run them in parts. Only samples of one size.
"""

import statistics
import sys
import time
import warnings

import torch

warnings.simplefilter("ignore")
from torch import nn

from cmpool import _analysis as A
from cmpool.functional import max_pool
from cmpool.functional import reduce

comp = bool(int(sys.argv[1]))
torch.cuda.set_device(0)
saved = dict(A._SINGULAR)


class Body(nn.Module):
    def __init__(s, conv, width, depth, every):
        super().__init__()
        s.every = every
        s.convs = nn.ModuleList(conv(width if i else 8, width, 3, padding=1) for i in range(depth))

    def forward(s, x):
        for i, c in enumerate(s.convs):
            x = c(x).relu()
            if s.every or i == len(s.convs) - 1:
                x = x / (x.sum(1, keepdim=True) + 1)
        return x


C1, C2, C3 = nn.Conv1d, nn.Conv2d, nn.Conv3d
cases = [
    c
    for i, c in enumerate(
        [
            ("1D 1 conv w64", C1, 64, 1, 0, (1, 8, 2**22), 2**20),
            ("1D 4 convs w64", C1, 64, 4, 0, (1, 8, 2**22), 2**20),
            ("2D 4 convs w64", C2, 64, 4, 0, (1, 8, 2048, 2048), 1024),
            ("2D 8 convs w64", C2, 64, 8, 0, (1, 8, 2048, 2048), 1024),
            ("2D 8 convs, op after each", C2, 64, 8, 1, (1, 8, 2048, 2048), 1024),
            ("3D 4 convs w32", C3, 32, 4, 0, (1, 8, 192, 192, 192), 96),
        ]
    )
    if str(i) in sys.argv[2]
]
for name, conv, w, d, every, shape, tile in cases:
    x = torch.randn(shape, device="cuda")
    bodies = {}
    for kind in ("without", "again", "with"):
        A._SINGULAR.clear()
        A._SINGULAR.update(saved if kind == "with" else {})
        torch.manual_seed(0)
        b = bodies[kind] = Body(conv, w, d, every).cuda()
        A.analyze(b, ndim=len(shape) - 2, traced=True)
    o = dict(tile_size=tile, traced=True, compile_options={} if comp else None)
    for op, f in (
        ("mean", lambda b: reduce(b, x, op="mean", **o)),
        ("max", lambda b: max_pool(b, x, **o)),
    ):
        t = {k: [] for k in bodies}
        mem = {}
        t0 = time.time()
        r = 0
        while r < 8 or (time.time() - t0 < 2.5 and r < 60):
            for k in list(bodies) if r % 2 else list(bodies)[::-1]:
                b = bodies[k]
                b.zero_grad()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                a = time.perf_counter()
                f(b).sum().backward()
                torch.cuda.synchronize()
                t[k].append(time.perf_counter() - a)
                if r >= 3:
                    mem[k] = torch.cuda.max_memory_allocated()
            r += 1
        m = {k: statistics.median(v[3:]) * 1e3 for k, v in t.items()}
        base = m["without"]
        print(
            f"{'compiled' if comp else 'eager':8} {name:26} {op:4} {base:8.2f} ms -> {m['with']:8.2f} ({m['with'] / base - 1:+6.1%}; noise {m['again'] / base - 1:+.1%})  mem {mem['without'] / 2**20:.0f} -> {mem['with'] / 2**20:.0f} MiB ({mem['with'] / mem['without'] - 1:+.1%}) n={r - 3}",
            flush=True,
        )
