"""
2D demo: classify very large images with constant device memory, using top-k or grid pooling.

Synthetic task: each sample is an RGB image of uniform random noise with a random
height and width; positive samples contain a 64x64 patch of horizontal stripes at a
random position. A small strided conv body feeds `cmpool.MaxPool`, either with `k=4`
(the top-4 values per channel) or with `output_size=2` (the max per channel in each
quarter of the image, adaptive to each image's size); the 4 values per channel go to
a linear head. Images stay on the host as uint8 in pinned memory; only tiles and
winner windows reach the device.

`--padded` gives the 3x3 convs padding=1, so the pool runs with `traced=True`
(the body runs as its traced graph, which pads at each image's real edges).

Run: uv run python demos/image2d/train.py [--pool grid] [--padded] [--max-side 8192]
    [--steps 100]
"""

from __future__ import annotations

import argparse
import time

import torch
from torch import Tensor
from torch import nn

import cmpool

PATCH = 64
FEATURES = 4  # values per channel: top-4, or a 2x2 grid


class ConvBody(nn.Module):
    """
    (B, 3, H, W) uint8 pixels -> (B, channels, h, w). Receptive field 60, stride 16.
    """

    def __init__(self, channels: int = 64, padding: int = 0) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 16, 4, stride=4),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=padding),
            nn.GELU(),
            nn.Conv2d(32, channels, 3, stride=2, padding=padding),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=padding),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x.float() / 255)


class Classifier(nn.Module):
    def __init__(self, pool: str, channels: int = 64, padded: bool = False) -> None:
        super().__init__()
        mode = {"k": FEATURES} if pool == "topk" else {"output_size": 2}
        body = ConvBody(channels, padding=int(padded))
        self.pool = cmpool.MaxPool(body, traced=padded, tile_size=1024, **mode)
        self.head = nn.Sequential(
            nn.Linear(channels * FEATURES, channels), nn.ReLU(), nn.Linear(channels, 1)
        )

    def forward(self, x: Tensor, lengths: Tensor) -> Tensor:
        features = self.pool(x, lengths=lengths)  # (B, channels, 4) or (B, channels, 2, 2)
        return self.head(features.flatten(1)).squeeze(-1)


def make_batch(batch_size: int, min_side: int, max_side: int) -> tuple[Tensor, Tensor, Tensor]:
    """
    Random images, padded to the largest height and width, in pinned host memory.
    """
    lengths = torch.randint(min_side, max_side + 1, (batch_size, 2))  # (B, 2): height, width
    labels = torch.randint(0, 2, (batch_size,))
    height, width = lengths.max(dim=0).values.tolist()
    x = torch.empty(batch_size, 3, height, width, dtype=torch.uint8).pin_memory()
    x.random_(0, 256)
    stripes = torch.zeros(PATCH, dtype=torch.uint8)
    stripes[::2] = 255
    for b in range(batch_size):
        if labels[b]:
            top = int(torch.randint(0, int(lengths[b, 0]) - PATCH + 1, ()))
            left = int(torch.randint(0, int(lengths[b, 1]) - PATCH + 1, ()))
            x[b, :, top : top + PATCH, left : left + PATCH] = stripes.view(1, PATCH, 1)
    return x, lengths, labels.float()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--min-side", type=int, default=1024)
    parser.add_argument("--max-side", type=int, default=8192)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--pool", choices=["topk", "grid"], default="topk")
    parser.add_argument("--padded", action="store_true", help="padded convs (traced=True)")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(0)
    model = Classifier(args.pool, padded=args.padded).to(device)
    print(f"body geometry: {model.pool.geometry}")
    forward = torch.compile(model) if args.compile else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    correct = total = 0
    for step in range(1, args.steps + 1):
        x, lengths, labels = make_batch(args.batch_size, args.min_side, args.max_side)
        labels = labels.to(device)
        with torch.autocast("cuda", torch.bfloat16):
            logits = forward(x, lengths)
        loss = nn.functional.binary_cross_entropy_with_logits(logits.float(), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        correct += int(((logits > 0).float() == labels).sum())
        total += len(labels)
        if step % 20 == 0:
            print(
                f"step {step:4d}  loss {loss.item():.4f}  acc {correct / total:.3f}  "
                f"{(time.time() - start) / step:.2f} s/step"
            )
            correct = total = 0

    peak = torch.cuda.max_memory_allocated() / 2**20
    side = args.max_side
    print(f"peak device memory {peak:.1f} MiB for images up to {side:,} x {side:,} pixels")


if __name__ == "__main__":
    main()
