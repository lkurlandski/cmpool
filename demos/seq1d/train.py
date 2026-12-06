"""
1D demo: classify very long byte sequences with constant device memory.

Synthetic task: each sample is uniformly random bytes of random length; positive
samples contain a 2 KiB region of low bytes (values 0-15) at a random position. A gated conv body
(embedding -> gated conv with kernel 512, stride 512, as in Raff et al. 2021)
feeds `cmpool.MaxPool` (or, with `--pool attention`, `cmpool.Reduce` with
attention pooling), then a linear head. Inputs stay on the host as uint8; only
tiles (and winner windows) reach the device.

After training, the demo classifies a few files longer than any training input
with streaming inference (`pool.stream()`): each file is read in chunks into one
pinned buffer, and the result is compared with the pool's forward on the whole
file.

Run: uv run python demos/seq1d/train.py [--pool max|attention] [--max-length 2000000]
    [--steps 300] [--compile] [--stream-length 20000000]
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import torch
from torch import Tensor
from torch import nn

import cmpool

REGION = 2048


class GatedConvBody(nn.Module):
    """
    (B, 1, N) uint8 bytes -> (B, channels, (N - 512) // 512 + 1).
    """

    def __init__(self, embed_dim: int = 8, channels: int = 128, window: int = 512) -> None:
        super().__init__()
        self.embed = nn.Embedding(256, embed_dim)
        self.conv = nn.Conv1d(embed_dim, 2 * channels, window, stride=window)

    def forward(self, x: Tensor) -> Tensor:
        h = self.embed(x.squeeze(1).long()).mT  # (B, E, N)
        a, b = self.conv(h).chunk(2, dim=1)
        return a * torch.sigmoid(b)


class Classifier(nn.Module):
    def __init__(self, pool: str, channels: int = 128) -> None:
        super().__init__()
        body = GatedConvBody(channels=channels)
        # Geometry inferred: receptive field 512, stride 512.
        self.pool: cmpool.MaxPool | cmpool.Reduce
        if pool == "max":
            self.pool = cmpool.MaxPool(body, tile_size=2**18)
        else:
            self.pool = cmpool.Reduce(body, op=cmpool.AttentionPool(channels), tile_size=2**18)
        self.head = nn.Sequential(nn.Linear(channels, channels), nn.ReLU(), nn.Linear(channels, 1))

    def forward(self, x: Tensor, lengths: Tensor) -> Tensor:
        return self.head(self.pool(x, lengths=lengths)).squeeze(-1)


def make_sample(length: int, label: int) -> Tensor:
    """
    (length,) random bytes; with label 1, holding a region of low bytes.
    """
    x = torch.randint(0, 256, (length,), dtype=torch.uint8)
    if label:
        start = int(torch.randint(0, length - REGION + 1, ()))
        x[start : start + REGION] = torch.randint(0, 16, (REGION,), dtype=torch.uint8)
    return x


def make_batch(batch_size: int, min_length: int, max_length: int) -> tuple[Tensor, Tensor, Tensor]:
    """
    Random samples, zero-padded to the longest one, in pinned host memory.
    """
    lengths = torch.randint(min_length, max_length + 1, (batch_size,))
    labels = torch.randint(0, 2, (batch_size,))
    x = torch.zeros(batch_size, 1, int(lengths.max()), dtype=torch.uint8)
    for b in range(batch_size):
        x[b, 0, : lengths[b]] = make_sample(int(lengths[b]), int(labels[b]))
    return x.pin_memory(), lengths, labels.float()


def classify_file(model: Classifier, path: Path, chunk_bytes: int = 2**20) -> Tensor:
    """
    Classify one file by streaming it through the pool in chunks; returns the logit.

    The file is read into one reused pinned buffer, and the device holds one
    tile at a time, so neither memory grows with the file.
    """
    stream = model.pool.stream()
    buffer = torch.empty(1, 1, chunk_bytes, dtype=torch.uint8).pin_memory()
    with path.open("rb") as f:
        while n := f.readinto(buffer.numpy().reshape(-1)):
            stream.update(buffer[:, :, :n])
    return model.head(stream.result()).squeeze()


def evaluate_streaming(model: Classifier, length: int) -> None:
    """
    Classify a few `length`-byte files by streaming, and compare with the forward.
    """
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for i, label in enumerate([0, 1, 0, 1]):
            x = make_sample(length, label)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "sample.bin"
                x.numpy().tofile(path)
                streamed = classify_file(model, path)
            whole = model(x.view(1, 1, -1).pin_memory(), torch.tensor([length]))
            print(
                f"file {i}: label {label}  streamed logit {float(streamed):+.3f}  "
                f"forward logit {float(whole):+.3f}"
            )
    peak = torch.cuda.max_memory_allocated() / 2**20
    print(f"peak device memory {peak:.1f} MiB while classifying {length:,}-byte files")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pool", choices=["max", "attention"], default="max")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--min-length", type=int, default=10_000)
    parser.add_argument("--max-length", type=int, default=2_000_000)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--stream-length", type=int, default=20_000_000)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(0)
    model = Classifier(args.pool).to(device)
    forward = torch.compile(model) if args.compile else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    correct = total = 0
    for step in range(1, args.steps + 1):
        x, lengths, labels = make_batch(args.batch_size, args.min_length, args.max_length)
        labels = labels.to(device)
        with torch.autocast("cuda", torch.bfloat16):
            logits = forward(x, lengths)
        loss = nn.functional.binary_cross_entropy_with_logits(logits.float(), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        correct += int(((logits > 0).float() == labels).sum())
        total += len(labels)
        if step % 25 == 0:
            print(
                f"step {step:4d}  loss {loss.item():.4f}  acc {correct / total:.3f}  "
                f"{(time.time() - start) / step:.2f} s/step"
            )
            correct = total = 0

    peak = torch.cuda.max_memory_allocated() / 2**20
    print(f"peak device memory {peak:.1f} MiB for inputs up to {args.max_length:,} bytes")
    evaluate_streaming(model, args.stream_length)


if __name__ == "__main__":
    main()
