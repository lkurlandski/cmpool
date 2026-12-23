"""
Dense reductions over output positions (tile checkpointing): sum, mean,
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
from torch.nn import functional as F

__all__ = [
    "AttentionPool",
    "ReduceOp",
]


class AttentionPool(nn.Module):
    """
    Attention pooling with learned queries: softmax-weighted averages over positions.

    For outputs `h_p` (C channels at position p), position p gets the score
    `query . f(h_p)`, and the result is `sum_p softmax(scores)_p * h_p`: always
    an average of the features themselves, whatever `f` is:

    - `hidden=None`: `f(h) = h`.
    - `hidden=L`: `f(h) = tanh(V h + b)`, L channels.
    - `hidden=L, gated=True`: `f(h) = tanh(V h + b) * sigmoid(U h + c)`.

    The last two are the attention and gated attention of Ilse et al., ICML
    2018, plus the biases `b` and `c`.

    A single query (`queries=None`) starts at zero, so the pool starts out as
    mean pooling. Several queries start random, since equal ones could stay equal.

    `V, b` and `U, c` are the `nn.Linear` submodules `tanh` and `gate` (None if
    unused). Their weights are used directly, so forward hooks on them do not run.

    Args:
        channels: Number of channels C of the pooled tensor (the body's C_out).
        hidden: Width L of the scoring layer, or None to score the features directly.
        gated: Multiply the scoring layer by a sigmoid gate. Requires `hidden`.
        queries: None for one query and output (B, C). An int Q gives (B, C, Q),
            one average per query (`queries=1` gives (B, C, 1)).
    """

    def __init__(
        self,
        channels: int,
        *,
        hidden: int | None = None,
        gated: bool = False,
        queries: int | None = None,
    ) -> None:
        super().__init__()
        for name, value in [("channels", channels), ("hidden", hidden), ("queries", queries)]:
            if value is None and name != "channels":
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an int >= 1, got {value!r}.")
        if gated and hidden is None:
            raise ValueError("gated=True needs a scoring layer to gate. Pass hidden, its width.")
        self.channels = channels
        self.tanh = None if hidden is None else nn.Linear(channels, hidden)
        self.gate = nn.Linear(channels, hidden) if gated and hidden is not None else None
        size = channels if hidden is None else hidden
        if queries is None:
            self.query = nn.Parameter(torch.zeros(size))
        else:
            self.query = nn.Parameter(torch.randn(queries, size) * size**-0.5)

    def forward(self, y: Tensor) -> Tensor:
        """
        Pool a materialized tensor over all its spatial positions.

        Args:
            y: (B, C, *spatial).

        Returns:
            (B, C), or (B, C, Q) with `queries=Q`.
        """
        y = y.flatten(2)  # (B, C, P)
        out = y @ self._scores(y).softmax(dim=1).to(y.dtype)  # (B, C, Q)
        return out.squeeze(2) if self.query.ndim == 1 else out

    def _scores(self, y: Tensor) -> Tensor:
        """
        Score every position for every query, before the softmax.

        Args:
            y: (B, C, P).

        Returns:
            (B, P, Q), with Q = 1 for `queries=None`.
        """
        query = self.query.to(y.dtype)
        if self.tanh is None and query.ndim == 1:
            # NOTE: multiply and sum rather than a matrix product: its bmm costs far more
            # host time on these shapes, which left the device idle (profiled).
            return (y * query.view(1, -1, 1)).sum(dim=1).unsqueeze(2)
        features = y.mT  # (B, P, C)
        if self.tanh is not None:
            features = _linear(self.tanh, y.mT).tanh()  # (B, P, L)
            if self.gate is not None:
                features = features * _linear(self.gate, y.mT).sigmoid()
        return features @ query.view(-1, features.shape[2]).mT

    def extra_repr(self) -> str:
        parts = [f"channels={self.channels}"]
        if self.tanh is not None:
            parts.append(f"hidden={self.tanh.out_features}")
        if self.gate is not None:
            parts.append("gated=True")
        if self.query.ndim == 2:
            parts.append(f"queries={self.query.shape[0]}")
        return ", ".join(parts)


def _linear(layer: nn.Linear, x: Tensor) -> Tensor:
    """
    Apply `layer` in the dtype of `x`, whatever the layer's own.
    """
    return F.linear(x, layer.weight.to(x.dtype), layer.bias.to(x.dtype))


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
        sample has no valid position in the tile. Attention, for Q queries (1 for
        `queries=None`): (max score (B, Q), sum of exp(score - max) (B, Q),
        sum of exp(score - max) * y (B, C, Q)).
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
        if op.channels != y.shape[1]:
            raise ValueError(
                f"AttentionPool has {op.channels} channels, but the body outputs "
                f"{y.shape[1]}. Use AttentionPool({y.shape[1]})."
            )
        y = y.masked_fill(invalid, 0)
        scores = op._scores(y).masked_fill(invalid.mT, -torch.inf)  # (B, P, Q)
        # NOTE: the max only keeps exp() in range; the result does not depend on
        # it, so it needs no gradient. A tile with no valid position gets the
        # lowest finite max, so its weights are exp(-inf) = 0 rather than NaN.
        best = scores.detach().amax(dim=1).clamp(min=torch.finfo(dtype).min)  # (B, Q)
        weights = (scores - best.unsqueeze(1)).exp()  # (B, P, Q)
        if weights.shape[2] == 1:  # as in `AttentionPool._scores`, cheaper than bmm
            weighted = (y * weights.mT).sum(dim=2, keepdim=True)  # (B, C, 1)
        else:
            weighted = y @ weights  # (B, C, Q)
        return best, weights.sum(dim=1), weighted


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
    best, total, weighted = stacked  # (T, B, Q), (T, B, Q), (T, B, C, Q)
    top = best.amax(dim=0)  # (B, Q)
    scale = (best - top).exp()  # (T, B, Q)
    return top, (scale * total).sum(dim=0), (scale.unsqueeze(2) * weighted).sum(dim=0)


def finish(op: ReduceOp, partial: tuple[Tensor, ...], counts: Tensor) -> Tensor:
    """
    Turn the partial of all positions into the reduction.

    Args:
        partial: `merge` result over all tiles.
        counts: (B,) number of valid positions per sample (used by mean).

    Returns:
        (B, C), or (B, C, Q) for an `AttentionPool` with `queries=Q`.
    """
    if op == "mean":
        return partial[0] / counts.unsqueeze(1).to(partial[0].dtype)
    if isinstance(op, AttentionPool):
        _, total, weighted = partial
        out = weighted / total.unsqueeze(1)  # (B, C, Q)
        return out.squeeze(2) if op.query.ndim == 1 else out
    return partial[0]
