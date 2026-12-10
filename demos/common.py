"""
Shared parts of the real-data demos: data, the methods compared, training and results.

Data layout, written by each demo's prepare.sh: DATA_DIR/index.csv with columns `id`, `split`
(train or test), `file` (an .npy array of shape (*spatial), relative to DATA_DIR) and one column
per target (1, 0, or empty where unknown). Arrays are memory-mapped and read one sample at a
time; a batch is zero-padded to its largest sample and kept in pinned host memory, with each
sample's true extent in `lengths`.

Methods compared, all with the same body, pool and head:

- cmpool: `cmpool.MaxPool` (max, with the demo's `algorithm`) or `cmpool.Reduce` (attention)
  on the host batch; the device sees tiles and winner windows only.
- naive: each sample is copied to the device whole and the body runs on it; activations of the
  whole batch are kept for backward.
- checkpoint: as naive, but the body runs under `checkpoint_sequential`, one segment per
  child of the body; each demo builds its body as a sequence of stages (blocks of layers),
  so this is the usual per-stage activation checkpointing.

Each epoch appends one JSON record (loss, test AUC per target, peak device memory, time) to the
results file; an out-of-memory error ends the run with a record saying so.

A demo's train.py defines its body and a `Spec`, and calls `main(spec)`.
"""

from __future__ import annotations

import argparse
import copy
import csv
import functools
import hashlib
import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import Tensor
from torch import nn
from torch.utils.checkpoint import checkpoint_sequential
from torch.utils.data import DataLoader
from torch.utils.data import Dataset

import cmpool

METHODS = ("cmpool", "naive", "checkpoint")
POOLS = ("max", "attention")

################################################################################
# Data
################################################################################


def split_of(sample_id: str, *, test_fraction: float = 0.2) -> str:
    """
    "train" or "test" for a sample, from a hash of its id (stable across runs and machines).
    """
    digest = int(hashlib.md5(sample_id.encode()).hexdigest()[:8], 16)
    return "test" if digest < test_fraction * 2**32 else "train"


class ArrayDataset(Dataset):
    """
    The samples of one split of DATA_DIR/index.csv.

    Each item is (x, targets): x a CPU tensor (1, *spatial) of the stored dtype, after
    `transform`; targets float32 (T,), NaN where unknown.
    """

    def __init__(
        self,
        data: Path,
        split: str,
        *,
        limit: int | None = None,
        transform: Callable[[Tensor], Tensor] | None = None,
    ) -> None:
        with (data / "index.csv").open() as f:
            reader = csv.DictReader(f)
            fields = list(reader.fieldnames or [])
            rows = [row for row in reader if row["split"] == split]
        self.data = data
        self.targets = fields[fields.index("file") + 1 :]
        self.rows = rows[:limit]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        row = self.rows[index]
        x = torch.from_numpy(np.array(np.load(self.data / row["file"], mmap_mode="r")))
        x = x.unsqueeze(0)  # (1, *spatial)
        if self.transform is not None:
            x = self.transform(x)
        targets = [float(row[t]) if row[t] else math.nan for t in self.targets]
        return x, torch.tensor(targets)


def collate(samples: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, Tensor, Tensor]:
    """
    Pads samples to the largest extent per spatial dim.

    Returns:
        x (B, 1, *spatial), zero-padded; lengths, (B,) in 1D or (B, ndim) in 2D and 3D;
        targets (B, T).
    """
    shapes = torch.tensor([x.shape[1:] for x, _ in samples])  # (B, ndim)
    x = torch.zeros(len(samples), 1, *shapes.amax(0).tolist(), dtype=samples[0][0].dtype)
    for b, (sample, _) in enumerate(samples):
        x[(b, slice(None), *(slice(0, n) for n in sample.shape[1:]))] = sample
    lengths = shapes[:, 0] if shapes.shape[1] == 1 else shapes
    # NOTE: shared here, in the thread that allocated it. Otherwise the DataLoader worker's queue
    # thread frees the batch, and torch's CPU allocator (mimalloc on aarch64) never reuses it.
    return x.share_memory_(), lengths, torch.stack([t for _, t in samples])


def resize(x: Tensor, *, crop: int | None, downscale: int) -> Tensor:
    """
    (1, *spatial) -> each spatial dim cut to at most `crop`, then shrunk `downscale` times (the
    mean over downscale^ndim blocks, same dtype).

    For the baselines at a size that fits; a module-level function so DataLoader workers can
    pickle it (with functools.partial).
    """
    if crop is not None:
        x = x[(slice(None), *(slice(0, crop) for _ in x.shape[1:]))]
    if downscale > 1:
        pool = {2: nn.functional.avg_pool2d, 3: nn.functional.avg_pool3d}[x.dim() - 1]
        x = pool(x.unsqueeze(0).float(), downscale).squeeze(0).round().to(x.dtype)
    return x


################################################################################
# Bodies
################################################################################


class Standardize(nn.Module):
    """
    Integer intensities -> float: clipped to [low, high], scaled to [0, 1], then (x - mean) / std
    (the statistics a pretrained network expects). Pointwise.
    """

    def __init__(self, *, low: float, high: float, mean: float, std: float) -> None:
        super().__init__()
        self.low, self.high, self.mean, self.std = low, high, mean, std

    def forward(self, x: Tensor) -> Tensor:
        x = (x.float().clamp(self.low, self.high) - self.low) / (self.high - self.low)
        return (x - self.mean) / self.std


def grayscale(conv: nn.Conv2d | nn.Conv3d) -> nn.Conv2d | nn.Conv3d:
    """
    A copy of a pretrained RGB input conv that takes one channel: its weights summed over the
    three input channels (a gray image is one whose R, G and B are equal).
    """
    gray = copy.deepcopy(conv)
    gray.in_channels = 1
    gray.weight = nn.Parameter(conv.weight.detach().sum(1, keepdim=True))
    return gray


################################################################################
# Model
################################################################################


class Classifier(nn.Module):
    """
    body -> pool over all positions -> linear head, run by one of METHODS.

    Args:
        body: nn.Sequential from (B, 1, *spatial) to (B, channels, *spatial_out); padded
            bodies need `traced=True`. Its BatchNorm layers stay in eval mode (statistics
            frozen, affine parameters trained), which cmpool requires.
        channels: the body's output channels.
        targets: number of outputs.
        method: one of METHODS.
        pool: "max" (global max per channel) or "attention" (cmpool.AttentionPool).
        traced, tile_size: passed to the cmpool pool.
        algorithm: cmpool's max pooling algorithm, "windows" or "tiles".
    """

    def __init__(
        self,
        body: nn.Sequential,
        *,
        channels: int,
        targets: int,
        method: str,
        pool: str,
        traced: bool = False,
        tile_size: int | None = None,
        algorithm: Literal["windows", "tiles"] = "windows",
    ) -> None:
        super().__init__()
        self.body = body
        self.method = method
        self.pool_name = pool
        self.attention = cmpool.AttentionPool(channels) if pool == "attention" else None
        self.pool: cmpool.MaxPool | cmpool.Reduce | None = None
        if method == "cmpool" and pool == "max":
            self.pool = cmpool.MaxPool(
                body,
                traced=traced,
                tile_size=tile_size,
                algorithm=algorithm,
            )
        elif method == "cmpool":
            assert self.attention is not None
            self.pool = cmpool.Reduce(body, op=self.attention, traced=traced, tile_size=tile_size)
        self.head = nn.Linear(channels, targets)

    def train(self, mode: bool = True) -> Classifier:
        super().train(mode)
        for module in self.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self

    def forward(self, x: Tensor, lengths: Tensor) -> Tensor:
        """
        x: (B, 1, *spatial) on the host; lengths (B,) or (B, ndim). Returns logits (B, T).
        """
        if self.pool is not None:
            return self.head(self.pool(x, lengths=lengths))
        device = self.head.weight.device
        features = []
        for b in range(len(x)):
            extent = lengths[b].reshape(-1).tolist()
            sample = x[(slice(b, b + 1), slice(None), *(slice(0, n) for n in extent))]
            sample = sample.to(device, non_blocking=True)
            if self.method == "checkpoint" and torch.is_grad_enabled():
                y = checkpoint_sequential(self.body, len(self.body), sample, use_reentrant=False)
            else:
                y = self.body(sample)
            if self.attention is not None:
                features.append(self.attention(y))
            else:
                features.append(y.flatten(2).amax(-1))
        return self.head(torch.cat(features))


################################################################################
# Training
################################################################################


@dataclass(frozen=True)
class Spec:
    """
    What a demo defines: its body and the defaults of its runs.

    Args:
        name: the demo's directory under demos/ (and under the data root).
        description: one line for --help.
        make_body: builds the body, an nn.Sequential of stages (see Classifier).
        channels: the body's output channels.
        traced: whether the body is padded (cmpool's traced=True).
        tile_size: cmpool's tile for this body (input elements per spatial dim).
        pool, batch_size, lr, epochs: training defaults.
        algorithm: cmpool's max pooling algorithm for this body ("tiles" where the winner
            windows would not fit; README, "How it works").
    """

    name: str
    description: str
    make_body: Callable[[], nn.Sequential]
    channels: int
    traced: bool
    tile_size: int
    pool: str
    batch_size: int
    lr: float
    epochs: int = 5
    algorithm: Literal["windows", "tiles"] = "windows"

    def data(self) -> Path:
        """
        The demo's DATA_DIR: $CMPOOL_DEMOS_DIR/<name>; exits if the variable is not set.
        """
        root = os.environ.get("CMPOOL_DEMOS_DIR")
        if not root:
            raise SystemExit("Set CMPOOL_DEMOS_DIR (the demos' data root) or pass --data")
        return Path(root) / self.name

    def classifier(self, *, method: str, pool: str, targets: int, tile_size: int) -> Classifier:
        return Classifier(
            self.make_body(),
            channels=self.channels,
            targets=targets,
            method=method,
            pool=pool,
            traced=self.traced,
            tile_size=tile_size,
            algorithm=self.algorithm,
        )


def make_parser(spec: Spec) -> argparse.ArgumentParser:
    """
    The options of a demo's train.py, with the demo's defaults.
    """
    parser = argparse.ArgumentParser(description=spec.description)
    parser.add_argument(
        "--data", type=Path, help="prepare.sh's DATA_DIR (default $CMPOOL_DEMOS_DIR/<demo>)"
    )
    parser.add_argument("--gpu", type=int, required=True, help="the one GPU to use")
    parser.add_argument("--method", choices=METHODS, default="cmpool")
    parser.add_argument("--pool", choices=POOLS, default=spec.pool)
    parser.add_argument("--tile-size", type=int, default=spec.tile_size, help="cmpool's tile")
    parser.add_argument("--epochs", type=int, default=spec.epochs)
    parser.add_argument("--batch-size", type=int, default=spec.batch_size)
    parser.add_argument("--lr", type=float, default=spec.lr)
    parser.add_argument("--crop", type=int, default=None, help="cut each dim to N (baselines)")
    parser.add_argument("--downscale", type=int, default=1, help="shrink N times (baselines)")
    parser.add_argument("--workers", type=int, default=4, help="data loader processes")
    parser.add_argument("--limit", type=int, default=None, help="samples per split (testing)")
    parser.add_argument(
        "--max-steps", type=int, default=None, help="measurement run: stop after N steps, no test"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="results file (JSON lines)")
    parser.add_argument(
        "--name", default=None, help="run label in the results (default: METHOD-POOL)"
    )
    return parser


def main(spec: Spec) -> None:
    """
    A demo's train.py: parse the options, train and evaluate, report.
    """
    args = make_parser(spec).parse_args()
    device = setup(args)
    transform = functools.partial(resize, crop=args.crop, downscale=args.downscale)
    data = args.data or spec.data()
    train_set = ArrayDataset(data, "train", limit=args.limit, transform=transform)
    test_set = ArrayDataset(data, "test", limit=args.limit, transform=transform)
    model = spec.classifier(
        method=args.method,
        pool=args.pool,
        targets=len(train_set.targets),
        tile_size=args.tile_size,
    )
    run(model, train_set, test_set, args, device, demo=spec.name)


def setup(args: argparse.Namespace) -> torch.device:
    """
    Selects the GPU (before any other CUDA call, so no context opens on another GPU) and seeds.
    """
    torch.cuda.set_device(args.gpu)
    args.name = args.name or f"{args.method}-{args.pool}"
    torch.manual_seed(args.seed)
    return torch.device("cuda", args.gpu)


def auc(scores: Tensor, labels: Tensor) -> float:
    """
    Area under the ROC curve (ties count half); NaN if a class is missing.
    """
    positive, negative = scores[labels == 1], scores[labels == 0]
    if len(positive) == 0 or len(negative) == 0:
        return math.nan
    greater = (positive[:, None] > negative[None, :]).double().mean()
    equal = (positive[:, None] == negative[None, :]).double().mean()
    return float(greater + equal / 2)


def masked_bce(logits: Tensor, targets: Tensor) -> Tensor:
    """
    Binary cross-entropy averaged over the known targets (NaN ones are left out).
    """
    known = ~targets.isnan()
    losses = nn.functional.binary_cross_entropy_with_logits(
        logits.float(), targets.nan_to_num(0), reduction="none"
    )
    return (losses * known).sum() / known.sum().clamp(min=1)


@torch.no_grad()
def evaluate(model: Classifier, loader: DataLoader, device: torch.device) -> dict[str, object]:
    """
    Test AUC and accuracy per target, and the evaluation's peak device memory.
    """
    model.eval()
    torch.cuda.reset_peak_memory_stats(device)
    logits, targets = [], []
    for x, lengths, y in loader:
        with torch.autocast("cuda", torch.bfloat16):
            logits.append(model(x, lengths).float().cpu())
        targets.append(y)
    scores, labels = torch.cat(logits), torch.cat(targets)
    assert isinstance(loader.dataset, ArrayDataset)
    names = loader.dataset.targets
    aucs = {name: auc(scores[:, t], labels[:, t]) for t, name in enumerate(names)}
    known = ~labels.isnan()
    correct = ((scores > 0) == (labels == 1)) & known
    accuracy = {
        name: float(correct[:, t].sum() / known[:, t].sum()) for t, name in enumerate(names)
    }
    return {
        "test_auc": aucs,
        "test_mean_auc": float(np.nanmean(list(aucs.values()))),
        "test_accuracy": accuracy,
        "eval_peak_gib": torch.cuda.max_memory_allocated(device) / 2**30,
    }


def run(
    model: Classifier,
    train_set: ArrayDataset,
    test_set: ArrayDataset,
    args: argparse.Namespace,
    device: torch.device,
    *,
    demo: str,
) -> None:
    """
    Trains for args.epochs with AdamW under bf16 autocast, evaluating after each epoch, and
    appends one record per epoch to args.out (also printed). With args.max_steps, a measurement
    run: one record after that many steps of the first epoch, without evaluation.

    Peak device memory is measured over the training steps alone (the model's parameters and
    optimizer state included). Time per epoch includes data loading; `step_seconds` is the mean
    synchronized time of forward, backward and optimizer step.
    """
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    train_loader, test_loader = (
        DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=dataset is train_set,
            collate_fn=collate,
            num_workers=args.workers,
            pin_memory=True,
        )
        for dataset in (train_set, test_set)
    )
    config = {
        "demo": demo,
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "train_samples": len(train_set),
        "test_samples": len(test_set),
        "geometry": str(model.pool.geometry) if model.pool is not None else None,
        "algorithm": model.pool.algorithm if isinstance(model.pool, cmpool.MaxPool) else None,
    }

    def report(record: dict[str, object]) -> None:
        line = json.dumps({**config, **record})
        print(line, flush=True)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("a") as f:
                f.write(line + "\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        losses, step_seconds = [], []
        for step, (x, lengths, targets) in enumerate(train_loader, start=1):
            torch.cuda.synchronize(device)
            step_start = time.perf_counter()
            try:
                with torch.autocast("cuda", torch.bfloat16):
                    logits = model(x, lengths)
                loss = masked_bce(logits, targets.to(device, non_blocking=True))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                torch.cuda.synchronize(device)
            except torch.OutOfMemoryError:
                report({"epoch": epoch, "step": step, "oom": True})
                return
            step_seconds.append(time.perf_counter() - step_start)
            losses.append(loss.item())
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{len(train_loader)} loss {np.mean(losses):.4f}")
            if step == args.max_steps:
                break
        train = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "train_peak_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            "step_seconds": float(np.mean(step_seconds)),
            "epoch_seconds": time.perf_counter() - start,
        }
        if args.max_steps is not None:
            report({**train, "steps": len(losses)})
            return
        start = time.perf_counter()
        test = evaluate(model, test_loader, device)
        report({**train, **test, "eval_seconds": time.perf_counter() - start})
