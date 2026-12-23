"""
Dropout whose masks depend on position, not on the order of random draws.

A pool runs the body on the same input position several times: in overlapping
tiles, in the winner recompute and in backward. For all of them to see the same
network, an element of a mask is a hash of the call's seed, the layer, the
sample, the channel and the position in the whole input.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import NamedTuple

import torch
from torch import Tensor
from torch import nn

from cmpool._distributed import gather

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

__all__ = [
    "CHANNELWISE",
    "Masks",
    "SeededDropout",
    "draw_seed",
    "is_active",
]

# Layers that drop whole channels, and the number of spatial dims they are for (None: any).
CHANNELWISE: dict[type[nn.Module], int | None] = {
    nn.Dropout1d: 1, nn.Dropout2d: 2, nn.Dropout3d: 3, nn.FeatureAlphaDropout: None,
}  # fmt: skip


class Masks(NamedTuple):
    """
    What the masks of one call of the body depend on, on the compute device.
    """

    seed: Tensor  # (2,) int64, from `draw_seed`
    samples: Tensor  # (U,) int64, the sample each row of the body's input belongs to
    starts: Tensor  # (U, ndim) int64, input position of each row's first element


def is_active(layer: nn.Module) -> bool:
    """
    Whether a dropout layer drops anything now.
    """
    return layer.training and float(layer.p) > 0  # ty: ignore[invalid-argument-type]


def draw_seed(device: torch.device, group: ProcessGroup | None = None) -> Tensor:
    """
    The seed of one call's masks, as two 32-bit words, from torch's default CPU
    generator. The ranks of a `group` all get rank 0's.
    """
    seed = torch.randint(2**32, (2,), dtype=torch.int64, device="cpu").to(device)
    return seed if group is None else gather(seed, group)[0]


class SeededDropout(nn.Module):
    """
    One call of a dropout layer in the traced graph. Reads the layer's mode, `p`
    and `inplace` on every call; an inactive layer is called as it is.

    Args:
        layer: The body's dropout layer.
        site: Number of this call among the body's dropout calls.
        axes: What each axis of the input is: "batch", "feature" or the index
            of a spatial dim.
        stride: Stride of the input's positions relative to the body's input.
    """

    def __init__(
        self, layer: nn.Module, site: int, axes: Sequence[int | str], stride: Sequence[int]
    ) -> None:
        super().__init__()
        self.layer = layer
        self.site = site
        self.axes = tuple(axes)
        self.stride = tuple(stride)
        self.channelwise = isinstance(layer, tuple(CHANNELWISE))
        self.alpha = isinstance(layer, (nn.AlphaDropout, nn.FeatureAlphaDropout))

    def forward(self, x: Tensor, masks: Masks | None) -> Tensor:
        if not is_active(self.layer):
            return self.layer(x)
        assert masks is not None
        p = float(self.layer.p)  # ty: ignore[invalid-argument-type]
        keep = self._hash(x, masks) >= round(p * 2**32)
        # NOTE: a product, as in torch, so that a dropped NaN stays NaN.
        y = x.mul_(keep) if self.layer.inplace else x * keep
        if p == 1:
            return y
        if not self.alpha:
            return y.mul_(1 / (1 - p))
        # Kept elements become scale * x + scale * a * p, dropped ones scale * a * (p - 1),
        # which keeps the mean and variance of SELU outputs (as `F.alpha_dropout`).
        a = 1.7580993408473766
        scale = 1 / math.sqrt((1 - p) * (1 + p * a * a))
        return y.mul_(scale).add_(keep.to(y.dtype) * (scale * a) + scale * a * (p - 1))

    def _hash(self, x: Tensor, masks: Masks) -> Tensor:
        """
        A 32-bit hash per mask element, int64, broadcastable to `x`.
        """
        rank = x.dim()
        rows = self.axes.index("batch")
        # Sums of one hash per axis: over the sample and the position, and over the channels.
        where = torch.zeros([1] * rank, dtype=torch.int64, device=x.device)
        channel = where
        for i, axis in enumerate(self.axes):
            if self.channelwise and i > 1:  # (B, C, *spatial): one element per channel
                break
            salt = self._salt(masks, i)
            if axis == "batch":
                where = where + _index_hash(salt, masks.samples).view(_shape(rank, {rows: -1}))
            elif axis == "feature":
                index = torch.arange(x.shape[i], device=x.device)
                channel = channel + _index_hash(salt, index).view(_shape(rank, {i: -1}))
            else:
                assert isinstance(axis, int)
                # Slices start on the stride grid, so the division is exact.
                first = torch.div(masks.starts[:, axis], self.stride[axis], rounding_mode="floor")
                index = first.unsqueeze(1) + torch.arange(x.shape[i], device=x.device)  # (U, n)
                index = index if rows < i else index.mT
                shape = _shape(rank, {rows: x.shape[rows], i: x.shape[i]})
                where = where + _index_hash(salt, index).reshape(shape)
        # NOTE: only these last operations run on every element of x, so they are few: a
        # product of a random word per position and a random odd factor per channel, below
        # 2^32 * 2^31. Its low word is what counts.
        factor = _mix(channel + self._salt(masks, rank)) >> 1 | 1
        return (_mix(where) * factor).bitwise_and_(_WORD)

    def _salt(self, masks: Masks, use: int) -> Tensor:
        """
        A random word per layer call and `use`, from both words of the seed.
        """
        return _mix(_mix(masks.seed[0] + 64 * self.site + use) + masks.seed[1])


def _shape(rank: int, sizes: dict[int, int]) -> list[int]:
    return [sizes.get(d, 1) for d in range(rank)]


def _index_hash(salt: Tensor, index: Tensor) -> Tensor:
    # Two rounds, as an index can exceed 32 bits.
    return _mix(_mix(salt + (index & _WORD)) + (index >> 32))


_WORD = 2**32 - 1


def _mix(h: Tensor) -> Tensor:
    """
    Scramble the low 32 bits of each element (a bijection on them).

    The constants are a published low-bias pair (Wellons, hash-prospector).

    NOTE: 32-bit words in int64, and multipliers below 2^31, so that no product
    overflows: signed overflow is undefined in the C++ that torch.compile makes.
    """
    h = h & _WORD
    h = ((h ^ (h >> 16)) * 0x21F0AAAD) & _WORD
    h = ((h ^ (h >> 15)) * 0x735A2D97) & _WORD
    return h ^ (h >> 15)
