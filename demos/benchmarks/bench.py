"""
Benchmark: peak device memory and training-step time vs input size.

Compares three ways to pool a body over a large input, all starting from the same
uint8 input in pinned host memory:

- cmpool: `cmpool.MaxPool` (op max, or topk: the top 4 per channel) or `cmpool.Reduce`
  (op mean or attention).
- naive: copy the whole input to the device, run the body, then pool.
- checkpoint: as naive, but the body runs under `checkpoint_sequential` with
  one segment per layer.

A training step is forward, a linear head, a sum loss and backward (no optimizer).
Time is the median wall time of the measured steps after warmup; memory is the
step's peak device memory above what was allocated before it. After an OOM a
method skips the larger sizes.

Benchmarks run only on idle GPUs: the script refuses to start if any GPU is
busy, or if the benchmark GPU holds memory (other GPUs may hold idle memory).

Run: uv run python demos/benchmarks/bench.py --case seq1d-gated [--op max]
    [--sizes 1048576 4194304] [--batch-size 4] [--out results.json]
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import time
from collections.abc import Callable
from typing import cast

import torch
from torch import Tensor
from torch import nn
from torch.utils.checkpoint import checkpoint_sequential

import cmpool
from cmpool.reductions import ReduceOp

METHODS = ("cmpool", "naive", "checkpoint")
TOP_K = 4

################################################################################
# Bodies
################################################################################


class ByteEmbed(nn.Module):
    """
    (B, 1, N) uint8 bytes -> (B, embed_dim, N).
    """

    def __init__(self, embed_dim: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(256, embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.embed(x.squeeze(1).long()).mT


class GatedConv(nn.Module):
    """
    Gated conv as in Raff et al. 2021: conv to 2 * channels, then a * sigmoid(b).
    """

    def __init__(self, in_channels: int, channels: int, window: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(in_channels, 2 * channels, window, stride=window)

    def forward(self, x: Tensor) -> Tensor:
        a, b = self.conv(x).chunk(2, dim=1)
        return a * torch.sigmoid(b)


class Scale(nn.Module):
    """
    uint8 pixels -> floats in [0, 1].
    """

    def forward(self, x: Tensor) -> Tensor:
        return x.float() / 255


def make_case(name: str) -> tuple[nn.Sequential, int, int, int]:
    """
    Returns (body, input channels, output channels, spatial dims) for a benchmark case.
    """
    if name == "seq1d-gated":  # the 1D demo body: receptive field 512, stride 512
        body = nn.Sequential(ByteEmbed(8), GatedConv(8, 128, 512))
        return body, 1, 128, 1
    if name == "seq1d-deep":  # receptive field 1020, stride 256
        body = nn.Sequential(
            ByteEmbed(8),
            nn.Conv1d(8, 64, 8, stride=4),
            nn.GELU(),
            nn.Conv1d(64, 128, 8, stride=4),
            nn.GELU(),
            nn.Conv1d(128, 128, 8, stride=4),
            nn.GELU(),
            nn.Conv1d(128, 128, 8, stride=4),
        )
        return body, 1, 128, 1
    if name == "image2d":  # the 2D demo body: receptive field 60, stride 16
        body = nn.Sequential(
            Scale(),
            nn.Conv2d(3, 16, 4, stride=4),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2),
            nn.GELU(),
            nn.Conv2d(64, 64, 3),
        )
        return body, 3, 64, 2
    if name == "volume3d":  # the 2D body in 3D, one input channel: receptive field 60, stride 16
        body = nn.Sequential(
            Scale(),
            nn.Conv3d(1, 16, 4, stride=4),
            nn.GELU(),
            nn.Conv3d(16, 32, 3, stride=2),
            nn.GELU(),
            nn.Conv3d(32, 64, 3, stride=2),
            nn.GELU(),
            nn.Conv3d(64, 64, 3),
        )
        return body, 1, 64, 3
    raise ValueError(f"unknown case {name!r}")


DEFAULT_SIZES = {
    "seq1d-gated": [2**20, 2**22, 2**24, 2**26, 2**28],
    "seq1d-deep": [2**20, 2**22, 2**24, 2**26, 2**28],
    "image2d": [1024, 2048, 4096, 8192, 16384],
    "volume3d": [128, 256, 512, 768, 1024],
}

################################################################################
# GPU idle check (D33)
################################################################################


def gpu_busy(
    device: torch.device, *, samples: int = 5, max_memory_mib: int = 1024, others_only: bool = False
) -> str | None:
    """
    Returns why the GPUs are not idle, or None if they are.

    Busy means any GPU above 5% utilization in any of `samples` readings 0.5 s
    apart, or the benchmark GPU holding more than `max_memory_mib` of memory.
    With `others_only`, the benchmark GPU is not checked (after a run, it shows
    the run's own work).
    """
    uuid = f"GPU-{torch.cuda.get_device_properties(device).uuid}"
    for _ in range(samples):
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
        for line in out.strip().splitlines():
            index, gpu_uuid, utilization, memory = (s.strip() for s in line.split(","))
            if others_only and gpu_uuid == uuid:
                continue
            if int(utilization) > 5:
                return f"GPU {index} is at {utilization}% utilization"
            if gpu_uuid == uuid and int(memory) > max_memory_mib:
                return f"benchmark GPU {index} holds {memory} MiB"
        time.sleep(0.5)
    return None


################################################################################
# Training step
################################################################################


def make_forward(
    method: str, body: nn.Sequential, op: str | cmpool.AttentionPool, tile_size: int | None
) -> Callable[[Tensor], Tensor]:
    """
    Returns a function from pinned host input (B, C_in, *N) to pooled (B, C_out), or
    (B, C_out, k) for topk.
    """
    device = next(body.parameters()).device
    if method == "cmpool":
        if op == "max":
            return cmpool.MaxPool(body, tile_size=tile_size)
        if op == "topk":
            return cmpool.MaxPool(body, k=TOP_K, tile_size=tile_size)
        return cmpool.Reduce(body, op=cast(ReduceOp, op), tile_size=tile_size)

    def forward(x: Tensor) -> Tensor:
        x = x.to(device, non_blocking=True)
        if method == "checkpoint":
            y = checkpoint_sequential(body, len(body), x, use_reentrant=False)
        else:
            y = body(x)
        if isinstance(op, cmpool.AttentionPool):
            return op(y)
        y = y.flatten(2)  # (B, C_out, positions)
        if op == "topk":
            return y.topk(TOP_K, dim=-1).values  # (B, C_out, k)
        return y.amax(-1) if op == "max" else y.mean(-1)

    return forward


def measure(
    forward: Callable[[Tensor], Tensor],
    model: nn.Module,
    x: Tensor,
    *,
    autocast: bool,
    warmup: int,
    repeats: int,
) -> tuple[float, float]:
    """
    Returns (median step time in s, peak device memory above the pre-step baseline in MiB).

    `model` holds every parameter the step trains, with the linear head as `model["head"]`.
    """
    head = model.get_submodule("head")
    device = next(model.parameters()).device
    times = []
    peak = 0
    for i in range(warmup + repeats):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        with torch.autocast("cuda", torch.bfloat16, enabled=autocast):
            loss = head(forward(x).flatten(1)).float().sum()
        loss.backward()
        torch.cuda.synchronize(device)
        if i >= warmup:
            times.append(time.perf_counter() - start)
            peak = max(peak, torch.cuda.max_memory_allocated(device) - baseline)
        del loss
    return statistics.median(times), peak / 2**20


################################################################################
# Main
################################################################################


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--case", choices=sorted(DEFAULT_SIZES), default="seq1d-gated")
    parser.add_argument("--op", choices=["max", "topk", "mean", "attention"], default="max")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--sizes", type=int, nargs="+", help="input length or side")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--tile-sizes", type=int, nargs="+", help="cmpool tile sizes per dim; default: cmpool's"
    )
    parser.add_argument("--fp32", action="store_true", help="no bf16 autocast")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    parser.add_argument("--skip-idle-check", action="store_true", help="for smoke tests only")
    parser.add_argument("--out", help="write results as JSON to this path")
    args = parser.parse_args()

    device = torch.device("cuda", args.gpu)
    if not args.skip_idle_check and (reason := gpu_busy(device)):
        raise SystemExit(f"GPUs not idle ({reason}); not benchmarking")
    torch.manual_seed(0)
    body, in_channels, out_channels, ndim = make_case(args.case)
    # A random query, so attention is not mean pooling at the start.
    op = cmpool.AttentionPool(out_channels) if args.op == "attention" else args.op
    if isinstance(op, cmpool.AttentionPool):
        nn.init.normal_(op.query)
    features = out_channels * (TOP_K if args.op == "topk" else 1)
    model = nn.ModuleDict({"body": body, "head": nn.Linear(features, 1)})
    if isinstance(op, nn.Module):
        model["op"] = op
    model.to(device)
    sizes = args.sizes or DEFAULT_SIZES[args.case]

    runs = []  # (method, tile size)
    for method in args.methods:
        tiles = (args.tile_sizes or [None]) if method == "cmpool" else [None]
        runs += [(method, tile) for tile in tiles]
    results = []
    failed = set()
    print(f"{'size':>12} {'method':>10} {'tile':>9} {'time (s)':>10} {'peak (MiB)':>11}")
    for size in sizes:
        shape = (args.batch_size, in_channels, *[size] * ndim)
        x = torch.empty(shape, dtype=torch.uint8).pin_memory().random_(0, 256)
        for method, tile in runs:
            row = {
                "size": size, "method": method, "tile_size": tile,
                "time_s": None, "peak_mib": None, "oom": False,
            }  # fmt: skip
            if (method, tile) in failed:
                row["oom"] = None  # skipped after a smaller size ran out of memory
            else:
                forward = make_forward(method, body, op, tile)
                try:
                    row["time_s"], row["peak_mib"] = measure(
                        forward, model, x,
                        autocast=not args.fp32, warmup=args.warmup, repeats=args.repeats,
                    )  # fmt: skip
                except torch.OutOfMemoryError:
                    row["oom"] = True
                    failed.add((method, tile))
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            results.append(row)
            if row["oom"] is None:
                status = "skipped"
            elif row["oom"]:
                status = "OOM"
            else:
                status = f"{row['time_s']:>10.3f} {row['peak_mib']:>11.1f}"
            tile_text = "default" if tile is None else str(tile)
            print(f"{size:>12,} {method:>10} {tile_text:>9} {status}", flush=True)
        del x

    busy_after = None if args.skip_idle_check else gpu_busy(device, samples=1, others_only=True)
    if busy_after:
        print(f"warning: GPUs were not idle at the end ({busy_after}); results may be skewed")
    if args.out:
        meta = {
            "args": vars(args),
            "gpu": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "cmpool": cmpool.__version__,
            "python": platform.python_version(),
            "busy_after": busy_after,
        }
        with open(args.out, "w") as f:
            json.dump({"meta": meta, "results": results}, f, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
