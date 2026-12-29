"""
Random bodies with `process_group` (gloo on the CPU) against a pool without one:

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONPATH=tests uv run python \
        agent/experiments/fuzzing/fuzz_distributed.py RANKS CASES SEED

Every rank draws the same cases, from the same seed. With FUZZ_DEVICE=cuda, on NCCL
and one GPU per rank.
"""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
import warnings
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from hypothesis import HealthCheck
from hypothesis import Phase
from hypothesis import given
from hypothesis import note
from hypothesis import seed
from hypothesis import settings
from hypothesis import strategies as st
from test_random_bodies import _programs
from torch import nn

from cmpool import AttentionPool
from cmpool import MaxPool
from cmpool import Reduce
from cmpool._analysis import analyze

D = torch.float64


def close(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.allclose(a, b, rtol=1e-8, atol=1e-8, equal_nan=True)


def work(rank: int, ranks: int, cases: int, number: int, file: str) -> None:
    warnings.simplefilter("ignore")
    gpu = os.environ.get("FUZZ_DEVICE") == "cuda"
    if gpu:
        torch.cuda.set_device(rank)
        importlib.import_module("on_gpu")
    dist.init_process_group(
        "nccl" if gpu else "gloo", init_method=f"file://{file}", rank=rank, world_size=ranks,
        timeout=timedelta(seconds=30),
    )  # fmt: skip
    group = dist.group.WORLD
    compared = 0

    @seed(number)
    @settings(max_examples=cases, deadline=None, database=None, phases=[Phase.generate],
              suppress_health_check=list(HealthCheck))  # fmt: skip
    @given(data=st.data(), ndim=st.sampled_from([1, 1, 2, 3]), traced=st.booleans())
    def test(data: st.DataObject, ndim: int, traced: bool) -> None:
        nonlocal compared
        draw = data.draw
        body: nn.Module = draw(_programs(ndim, padded=traced))
        if traced and draw(st.booleans()):
            body = nn.Sequential(body, nn.Dropout(0.4))
        try:
            g = analyze(body, ndim=ndim, traced=traced).geometry
        except ValueError:
            return
        size = [draw(st.integers(m, m + {1: 30, 2: 7, 3: 3}[ndim])) for m in g.min_size]
        lengths = torch.tensor(
            [[draw(st.integers(m, n)) for m, n in zip(g.min_size, size, strict=True)]
             for _ in range(2)]
        )  # fmt: skip
        x = torch.randn(2, 4, *size, dtype=D, requires_grad=draw(st.booleans()))
        tile = tuple(draw(st.integers(1, 12)) for _ in size)
        common: dict[str, Any] = {"traced": traced, "geometry": g, "tile_size": tile}
        kind = draw(st.sampled_from(["max", "k", "grid", "sum", "mean", "logsumexp", "attention"]))
        algorithm = draw(st.sampled_from(["windows", "tiles"]))
        fewest = min(int(torch.tensor(g.num_outputs(e)).prod()) for e in lengths.tolist())
        if kind in ("max", "k", "grid"):
            common["algorithm"] = algorithm
            if kind == "k":
                common["k"] = draw(st.integers(1, min(5, fewest)))
            if kind == "grid":
                common["output_size"] = draw(st.integers(1, 3))
            make: Any = MaxPool
        else:
            common["op"] = kind
            if kind == "attention":
                try:
                    channels = body(torch.randn(1, 4, *g.min_size, dtype=D)).shape[1]
                except RuntimeError:
                    return
                common["op"] = AttentionPool(channels, queries=2).to(D)
            make = Reduce
        note(f"{kind} {common} x {tuple(x.shape)} lengths {lengths.tolist()}")
        results = []
        for process_group in (None, group):
            pool = make(body, process_group=process_group, **common)
            torch.manual_seed(3)
            try:
                y = pool(
                    x * 1, lengths=lengths, **({"return_indices": True} if make is MaxPool else {})
                )
                values, places = y if make is MaxPool else (y, None)
                inputs = [p for p in pool.parameters() if p.requires_grad]
                inputs += [x] if x.requires_grad else []
                grads = []
                if values.requires_grad:
                    weights = torch.randn(values.shape, dtype=D, generator=torch.manual_seed(1))
                    grads = [torch.zeros_like(i) if t is None else t for i, t in zip(
                        inputs, torch.autograd.grad((values * weights).sum(), inputs,
                                                    allow_unused=True), strict=True)]  # fmt: skip
            except RuntimeError as error:
                results.append(str(error)[:40])
                continue
            if process_group is not None:
                for t in grads:
                    dist.all_reduce(t)
                    t /= ranks
            results.append((values.detach(), places, grads))
        one, many = results
        if isinstance(one, str) or isinstance(many, str):
            # Which rank meets a problem of torch's first may differ, but all must raise.
            assert isinstance(one, str) == isinstance(many, str), (one, many)
            return
        assert close(one[0], many[0]), "values"
        assert one[1] is None or torch.equal(one[1], many[1]), "places"
        for a, b in zip(one[2], many[2], strict=True):
            assert close(a, b), "gradients"
        compared += 1

    test()
    if rank == 0:
        print(f"{ranks} ranks, seed {number}: {compared} of {cases} cases compared, all equal")


if __name__ == "__main__":
    ranks, cases, number = map(int, sys.argv[1:4])
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(work, (ranks, cases, number, f"{directory}/store"), nprocs=ranks)
