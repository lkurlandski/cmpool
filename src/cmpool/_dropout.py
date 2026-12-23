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
        if p == 1:
            return x.mul_(0) if self.layer.inplace else x * 0
        # NOTE: these run on every element, so they are few: one hash, one comparison and one
        # fused product. A product, as in torch, so that a dropped NaN stays NaN.
        keep = self._hash(x, masks) >= min(round(p * 2**32) - 2**31, 2**31 - 1)
        a = 1.7580993408473766 if self.alpha else 0.0
        scale = 1 / math.sqrt((1 - p) * (1 + p * a * a)) if self.alpha else 1 / (1 - p)
        if self.layer.inplace:
            y = x.mul_(keep).mul_(scale)
        elif x.dtype == torch.float64:
            # NOTE: addcmul's backward multiplies the bool mask by the scale in float32.
            y = (x * keep).mul_(scale)
        else:
            y = torch.addcmul(x.new_zeros(()), x, keep, value=scale)
        if self.alpha:
            # Kept elements become scale * x + scale * a * p, dropped ones scale * a * (p - 1),
            # which keeps the mean and variance of SELU outputs (as `F.alpha_dropout`).
            y = y.add_(keep.to(y.dtype) * (scale * a) + scale * a * (p - 1))
        return y

    def _hash(self, x: Tensor, masks: Masks) -> Tensor:
        """
        A uniform int32 per mask element, broadcastable to `x`.
        """
        rows = self.axes.index("batch")
        # The index along each axis, flat, and the shape that broadcasts it to x.
        indices: list[Tensor] = []
        shapes: list[list[int]] = []
        for i, axis in enumerate(self.axes):
            if self.channelwise and i > 1:  # (B, C, *spatial): one element per channel
                break
            shape = [1] * x.dim()
            shape[i] = x.shape[i]
            index = torch.arange(x.shape[i], device=x.device)
            if axis == "batch":
                index = masks.samples
            if isinstance(axis, int):  # differs between rows
                # Slices start on the stride grid, so the division is exact.
                first = torch.div(masks.starts[:, axis], self.stride[axis], rounding_mode="floor")
                index = first.unsqueeze(1) + index  # (U, n)
                index = index if rows < i else index.mT
                shape[rows] = x.shape[rows]
            indices.append(index.flatten())
            shapes.append(shape)

        # One random word per axis of this call, and one for the channels, from both words of
        # the seed. NOTE: all axes are hashed together: on a GPU the number of operations
        # matters for these small tensors, not their size.
        use = torch.arange(len(indices) + 1, device=x.device) + 64 * self.site
        salts = _mix(_mix(masks.seed[0] + use) + masks.seed[1]).unbind()
        salt = torch.cat([s.expand(len(i)) for s, i in zip(salts, indices, strict=False)])
        index = torch.cat(indices)
        # Two rounds, as an index can exceed 32 bits.
        hashed = _mix(_mix(salt + (index & _WORD)) + (index >> 32))
        # Sums over the axes: of the sample and the position, and of the channels.
        where = channel = salts[-1]
        for part, shape, axis in zip(
            hashed.split([len(i) for i in indices]), shapes, self.axes, strict=False
        ):
            if axis == "feature":
                channel = channel + part.view(shape)
            else:
                where = where + part.view(shape)

        # The low word of the product of a random word per position and a random odd one per
        # channel, both shifted to the range of an int32.
        position = _mix(where) - 2**31
        factor = (_mix(channel) | 1) - 2**31
        # NOTE: int32 is over twice as fast on a GPU, where products wrap around. In the C++
        # that torch.compile makes for a CPU, signed overflow is undefined, hence int64 there.
        word = torch.int64 if x.device.type == "cpu" else torch.int32
        return (position.to(word) * factor.to(word)).to(torch.int32)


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
