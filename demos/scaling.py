"""
Peak device memory and step time vs input size, on a demo's real data and body.

Takes the demo's largest training sample and cuts it to 1/32, 1/16, ..., 1 of its size (every
spatial dim by the same factor, from the start), batched as the demo trains (the demo's batch
size, copies of the cut sample). Each method (cmpool, naive, checkpoint) with `--pool` (default:
max) runs training steps (forward, a sum loss, backward; no optimizer): one warmup, then the median
time and the peak memory of `--repeats` steps, the peak counted above what was allocated
before the step (the model). A method that runs out of memory skips the larger sizes.

Writes the benchmarks' JSON format (`size` is input elements per sample), so
demos/plot.py draws the curves.

Run (from the repository root):
    uv run --group demos python -m demos.scaling --demo ct3d --gpu 0 --out DIR/ct3d.json
    uv run --with matplotlib python demos/plot.py DIR
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch

import cmpool
from demos import common

FRACTIONS = (1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1)


def largest_sample(data: Path) -> tuple[np.ndarray, int]:
    """
    The largest training sample (memory-mapped) and the number of targets.
    """
    dataset = common.ArrayDataset(data, "train")
    sizes = {}
    for row in dataset.rows:  # one file open at a time
        with (data / row["file"]).open("rb") as f:
            version = np.lib.format.read_magic(f)
            read_header = {
                (1, 0): np.lib.format.read_array_header_1_0,
                (2, 0): np.lib.format.read_array_header_2_0,
            }[version]
            shape, _, _ = read_header(f)
        sizes[row["file"]] = int(np.prod(shape))
    largest = max(sizes, key=lambda file: sizes[file])
    return np.load(data / largest, mmap_mode="r"), len(dataset.targets)


def measure(model: common.Classifier, x: torch.Tensor, lengths: torch.Tensor, repeats: int):
    """
    (median step time in s, peak memory above the pre-step allocation in MiB).
    """
    device = model.head.weight.device
    times, peak = [], 0
    for i in range(1 + repeats):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        with torch.autocast("cuda", torch.bfloat16):
            loss = model(x, lengths).float().sum()
        loss.backward()
        torch.cuda.synchronize(device)
        if i > 0:
            times.append(time.perf_counter() - start)
            peak = max(peak, torch.cuda.max_memory_allocated(device) - baseline)
        del loss
    return statistics.median(times), peak / 2**20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--demo", choices=["genome1d", "mammogram2d", "ct3d"], required=True)
    parser.add_argument("--gpu", type=int, required=True, help="the one GPU to use")
    parser.add_argument("--data", type=Path, default=None, help="default: the demo's")
    parser.add_argument("--pool", choices=common.POOLS, default="max")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True, help="JSON results file")
    args = parser.parse_args()

    torch.cuda.set_device(args.gpu)  # before any other CUDA call
    device = torch.device("cuda", args.gpu)
    spec: common.Spec = importlib.import_module(f"demos.{args.demo}.train").SPEC
    sample, targets = largest_sample(args.data or spec.data())
    ndim = sample.ndim
    print(f"{args.demo}: largest training sample {sample.shape}, batch {spec.batch_size}")

    results = []
    for method in common.METHODS:
        torch.manual_seed(0)
        model = spec.classifier(
            method=method, pool=args.pool, targets=targets, tile_size=spec.tile_size
        )
        model.to(device).train()
        failed = False
        for fraction in FRACTIONS:
            shape = [max(1, round(n * fraction ** (1 / ndim))) for n in sample.shape]
            time_s = peak_mib = None
            status = "skipped" if failed else "OOM"
            if not failed:
                cut = torch.from_numpy(np.array(sample[tuple(slice(0, n) for n in shape)]))
                x = cut.expand(spec.batch_size, 1, *shape).contiguous().pin_memory()
                lengths = torch.tensor([shape] * spec.batch_size)
                lengths = lengths[:, 0] if ndim == 1 else lengths
                try:
                    time_s, peak_mib = measure(model, x, lengths, args.repeats)
                    status = f"{time_s:.2f} s, {peak_mib / 1024:.2f} GiB"
                except torch.OutOfMemoryError:
                    failed = True
                del x
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            results.append({
                "size": int(np.prod(shape)), "shape": shape, "method": method,
                "tile_size": spec.tile_size if method == "cmpool" else None,
                "time_s": time_s, "peak_mib": peak_mib,
                "oom": None if status == "skipped" else time_s is None,
            })  # fmt: skip
            print(f"{method:>10} {'x'.join(map(str, shape)):>16}: {status}", flush=True)
        del model
        torch.cuda.empty_cache()

    meta = {
        "args": {"case": args.demo, "op": args.pool, "batch_size": spec.batch_size,
                 "fp32": False, "tile_size": spec.tile_size, "sample_shape": list(sample.shape)},
        "gpu": torch.cuda.get_device_name(device),
        "device": str(device),
        "torch": torch.__version__,
        "cmpool": cmpool.__version__,
        "python": platform.python_version(),
    }  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
