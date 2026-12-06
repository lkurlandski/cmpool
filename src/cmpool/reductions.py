"""
Dense reductions over output positions (design.md section 5): sum, mean,
logsumexp and attention pooling.

Each reduction splits into a per-tile partial, a merge of partials and a
finishing step, so a pool can reduce one tile at a time and only keep small
partials (or, when streaming, one running partial). `AttentionPool`
also works as a plain layer on a fully materialized output.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
from torch import Tensor
from torch import nn

__all__ = [
    "AttentionPool",
    "ReduceOp",
]


class AttentionPool(nn.Module):
    """
    Attention pooling with one learned query: a softmax-weighted average over positions.

    For outputs `h_p` (C channels at position p), the score of p is
    `query . h_p` and the result is `sum_p softmax(scores)_p * h_p`. The query
    starts at zero, so the pool starts out as mean pooling.

    Args:
        channels: Number of channels C of the pooled tensor (the body's C_out).
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            raise ValueError(f"channels must be an int >= 1, got {channels!r}.")
        self.query = nn.Parameter(torch.zeros(channels))

    def forward(self, y: Tensor) -> Tensor:
        """
        Pool a materialized tensor over all its spatial positions.

        Args:
            y: (B, C, *spatial).

        Returns:
            (B, C).
        """
        y = y.flatten(2)  # (B, C, P)
        weights = torch.einsum("bcp,c->bp", y, self.query.to(y.dtype)).softmax(dim=1)
        return torch.einsum("bcp,bp->bc", y, weights)

    def extra_repr(self) -> str:
        return f"channels={self.query.shape[0]}"


ReduceOp = Literal["sum", "mean", "logsumexp"] | AttentionPool

_NAMED_OPS = ("sum", "mean", "logsumexp")


def check_op(op: ReduceOp) -> None:
    if not (isinstance(op, AttentionPool) or (isinstance(op, str) and op in _NAMED_OPS)):
        raise ValueError(
            f"op must be one of {', '.join(map(repr, _NAMED_OPS))} or a cmpool.AttentionPool, "
            f"got {op!r}."
        )


def tile_partial(op: ReduceOp, y: Tensor, invalid: Tensor) -> tuple[Tensor, ...]:
    """
    Reduce one tile to the small statistics `combine` needs.

    Runs in at least float32, outside autocast, whatever the body's output dtype.

    Args:
        y: (B, C, P) body output of the tile, positions flattened.
        invalid: (B, P) bool, True at positions to leave out.

    Returns:
        sum/mean: (sum (B, C),). logsumexp: (logsumexp (B, C),), -inf where a
        sample has no valid position in the tile. Attention: (max score (B,),
        sum of exp(score - max) (B,), sum of exp(score - max) * y (B, C)).
    """
    invalid = invalid.unsqueeze(1)  # (B, 1, P)
    dtype = torch.promote_types(y.dtype, torch.float32)
    with torch.autocast(y.device.type, enabled=False):
        y = y.to(dtype)
        if op in ("sum", "mean"):
            return (y.masked_fill(invalid, 0).sum(dim=2),)
        if op == "logsumexp":
            return (y.masked_fill(invalid, -torch.inf).logsumexp(dim=2),)
        assert isinstance(op, AttentionPool)
        if op.query.shape[0] != y.shape[1]:
            raise ValueError(
                f"AttentionPool has {op.query.shape[0]} channels, but the body outputs "
                f"{y.shape[1]}. Use AttentionPool({y.shape[1]})."
            )
        y = y.masked_fill(invalid, 0)
        # NOTE: multiply and sum rather than einsum: einsum's bmm costs far more
        # host time on these shapes, which left the device idle (M8a profile).
        scores = (y * op.query.to(dtype).view(1, -1, 1)).sum(dim=1)  # (B, P)
        scores = scores.masked_fill(invalid.squeeze(1), -torch.inf)
        # NOTE: the max only keeps exp() in range; the result does not depend on
        # it, so it needs no gradient. A tile with no valid position gets the
        # lowest finite max, so its weights are exp(-inf) = 0 rather than NaN.
        best = scores.detach().amax(dim=1).clamp(min=torch.finfo(dtype).min)  # (B,)
        weights = (scores - best.unsqueeze(1)).exp()  # (B, P)
        return best, weights.sum(dim=1), (y * weights.unsqueeze(1)).sum(dim=2)


def merge(op: ReduceOp, partials: Sequence[tuple[Tensor, ...]]) -> tuple[Tensor, ...]:
    """
    Merge the partials of several tiles into one partial of the same form.

    Args:
        partials: `tile_partial` (or `merge`) results.

    Returns:
        One partial covering all their positions.
    """
    stacked = [torch.stack(parts) for parts in zip(*partials, strict=True)]  # (T, B, ...)
    if op in ("sum", "mean"):
        return (stacked[0].sum(dim=0),)
    if op == "logsumexp":
        return (stacked[0].logsumexp(dim=0),)
    best, total, weighted = stacked  # (T, B), (T, B), (T, B, C)
    top = best.amax(dim=0)  # (B,)
    scale = (best - top).exp()  # (T, B)
    return top, (scale * total).sum(dim=0), (scale.unsqueeze(2) * weighted).sum(dim=0)


def finish(op: ReduceOp, partial: tuple[Tensor, ...], counts: Tensor) -> Tensor:
    """
    Turn the partial of all positions into the reduction.

    Args:
        partial: `merge` result over all tiles.
        counts: (B,) number of valid positions per sample (used by mean).

    Returns:
        (B, C).
    """
    if op == "mean":
        return partial[0] / counts.unsqueeze(1).to(partial[0].dtype)
    if isinstance(op, AttentionPool):
        _, total, weighted = partial
        return weighted / total.unsqueeze(1)
    return partial[0]
