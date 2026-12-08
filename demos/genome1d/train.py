"""
1D demo: antimicrobial resistance of E. coli from the whole genome assembly.

Each sample is a genome of 4-6.5 million bases (contigs joined by runs of unknown bases), with
resistant/susceptible labels for up to five drugs (multi-label, untested drugs left out of the
loss). The body is the Basset conv tower (Kelley et al., Genome Res. 2016) on one-hot bases,
without BatchNorm (it is trained from scratch, and cmpool needs eval-mode BatchNorm); its
outputs are max- or attention-pooled over the whole genome. Resistance is often carried by a
single gene or mutation somewhere in the genome, which is the sparse evidence max pooling
finds; published CNNs for this task pool over a few preselected genes because the whole genome
does not fit.

Data: demos/genome1d/prepare.sh. Run (from the repository root):
    uv run --group demos python -m demos.genome1d.train --gpu 0 [--method naive]
        [--pool attention] [--max-length 1000000] [--out results/genome1d.jsonl]
"""

from __future__ import annotations

import functools

import torch
from torch import Tensor
from torch import nn

from demos import common

CHANNELS = 200
TILE_SIZE = 2**18  # 4x below cmpool's default: 4x less memory for this wide body, as fast


class OneHot(nn.Module):
    """
    (B, 1, N) uint8 codes (0 unknown, 1-4 = A, C, G, T) -> (B, 4, N) float one-hot; unknown is 0.
    """

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(5, 4)
        self.embed.weight.data = torch.eye(5)[:, 1:].contiguous()
        self.embed.weight.requires_grad_(False)

    def forward(self, x: Tensor) -> Tensor:
        return self.embed(x.squeeze(1).long()).mT


def basset() -> nn.Sequential:
    """
    Basset's convolutional layers as three stages: 300 x 19, 200 x 11 and 200 x 7 filters, each
    followed by ReLU and max pooling (3, 4, 4). Unpadded, so no tracing is needed.
    """

    def stage(in_channels: int, out_channels: int, width: int, pool: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv1d(in_channels, out_channels, width), nn.ReLU(), nn.MaxPool1d(pool)
        )

    return nn.Sequential(
        OneHot(), stage(4, 300, 19, 3), stage(300, 200, 11, 4), stage(200, CHANNELS, 7, 4)
    )


def crop(x: Tensor, max_length: int) -> Tensor:
    return x[..., :max_length]


def main() -> None:
    parser = common.make_parser(
        __doc__.split("\n\n")[0], data="/scratch/$USER/cmpool-demos/genome1d"
    )
    parser.add_argument("--max-length", type=int, default=None, help="crop genomes (baselines)")
    parser.set_defaults(pool="max", batch_size=8, lr=1e-3, epochs=5, tile_size=TILE_SIZE)
    args = parser.parse_args()
    device = common.setup(args)

    transform = functools.partial(crop, max_length=args.max_length) if args.max_length else None
    train_set = common.ArrayDataset(args.data, "train", limit=args.limit, transform=transform)
    test_set = common.ArrayDataset(args.data, "test", limit=args.limit, transform=transform)
    model = common.Classifier(
        basset(),
        channels=CHANNELS,
        targets=len(train_set.targets),
        method=args.method,
        pool=args.pool,
        tile_size=args.tile_size,
    )
    common.run(model, train_set, test_set, args, device, demo="genome1d")


if __name__ == "__main__":
    main()
