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
        [--pool attention] [--crop 2097152] [--out results/genome1d.jsonl]   (--help for all)
"""

from __future__ import annotations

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


SPEC = common.Spec(
    name="genome1d",
    description=__doc__.split("\n\n")[0].strip(),
    make_body=basset,
    channels=CHANNELS,
    traced=False,
    tile_size=TILE_SIZE,
    pool="max",
    batch_size=8,
    lr=1e-3,
)

if __name__ == "__main__":
    common.main(SPEC)
