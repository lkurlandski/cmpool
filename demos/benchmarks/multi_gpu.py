"""
Benchmark: step time and memory with one input's tiles split over GPUs (`process_group`).

Runs each case with one process, then with one per visible GPU, on the bodies of bench.py
and the same continuous float16 input: pinned (one copy per process) or memory-mapped from
one file (already in the page cache). A training step is forward, a linear head, a sum loss
and backward under DistributedDataParallel. Times are medians over the measured steps, of
the slowest process in each step; memory is the largest over the processes.

Choose the GPUs with CUDA_VISIBLE_DEVICES, and set OMP_NUM_THREADS (threads per process).

Run: CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=8 uv run python -m demos.benchmarks.multi_gpu
    --dir /scratch/$USER [--case conv2d] [--op max] [--size 16384] [--out results.json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel

import cmpool
from demos.benchmarks.bench import make_case

WARMUP = 3


def worker(rank: int, world_size: int, args: argparse.Namespace, scratch: str) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl", init_method=f"file://{scratch}/init{world_size}", rank=rank, world_size=world_size
    )
    torch.manual_seed(0)
    body, C_in, C_out, ndim = make_case(args.case)
    group = dist.group.WORLD
    if args.op == "mean":
        pool: nn.Module = cmpool.Reduce(body, process_group=group)
    else:
        pool = cmpool.MaxPool(body, process_group=group)
    model = DistributedDataParallel(nn.Sequential(pool, nn.Linear(C_out, 1)).to(device))
    shape = (1, C_in, *(args.size,) * ndim)
    mapped = torch.from_file(
        f"{scratch}/x", shared=True, size=math.prod(shape), dtype=torch.float16
    ).view(shape)
    for source in ("pinned", "mapped"):
        x = mapped.pin_memory() if source == "pinned" else mapped
        times = []
        for step in range(WARMUP + args.steps):
            dist.barrier()
            if step == WARMUP:
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = model(x)
            y.float().sum().backward()
            torch.cuda.synchronize()
            taken = torch.tensor([time.perf_counter() - start], device=device)
            dist.all_reduce(taken, op=dist.ReduceOp.MAX)
            times.append(taken.item())
            model.zero_grad()
        peak = torch.tensor([torch.cuda.max_memory_allocated()], device=device)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        if rank == 0:
            row = {
                "case": args.case, "op": args.op, "size": args.size, "input": source,
                "gpus": world_size, "ms": round(1000 * statistics.median(times[WARMUP:]), 1),
                "peak_mib": round(peak.item() / 2**20, 1),
            }  # fmt: skip
            print(json.dumps(row), flush=True)
            if args.out is not None:
                with open(args.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
        del x
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="conv2d")
    parser.add_argument("--op", choices=["max", "mean"], default="max")
    parser.add_argument("--size", type=int, default=16384, help="input size per spatial dim")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--dir", required=True, help="where to put the temporary input file")
    parser.add_argument("--out", type=Path, help="append one JSON object per line to this file")
    args = parser.parse_args()
    os.environ["CMPOOL_NO_SLOW_COPY_WARNING"] = "1"
    _, C_in, _, ndim = make_case(args.case)
    with tempfile.TemporaryDirectory(dir=args.dir) as scratch:
        size = C_in * args.size**ndim
        x = torch.from_file(f"{scratch}/x", shared=True, size=size, dtype=torch.float16)
        generator = torch.Generator().manual_seed(0)
        for part in x.split(2**26):
            part.copy_(torch.randn(part.shape, generator=generator))
        for world_size in sorted({1, torch.cuda.device_count()}):
            mp.spawn(worker, args=(world_size, args, scratch), nprocs=world_size)


if __name__ == "__main__":
    main()
