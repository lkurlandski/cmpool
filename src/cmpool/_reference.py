"""
Naive reference semantics: per-sample, unbatched, fully materialized.

This is the oracle for every equivalence test and for `cmpool.verify`.
It is deliberately simple. Do not optimize it.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator

import torch
from torch import Tensor
from torch import nn
from torch.nn import functional as F

from cmpool._geometry import Geometry
from cmpool._reductions import AttentionPool
from cmpool._reductions import ReduceOp

__all__ = [
    "as_lengths",
    "normalize_lengths",
    "reference_max_pool",
    "reference_reduce",
]


def as_lengths(lengths: Tensor) -> Tensor:
    """
    `lengths` as an int64 CPU tensor (a copy). Raises for fractions and bools.
    """
    # NOTE: the device is spelled out in case of `torch.set_default_device`.
    lengths = torch.as_tensor(lengths, device="cpu")
    # An empty list becomes a float tensor.
    if lengths.numel() and (
        lengths.dtype == torch.bool or lengths.is_floating_point() or lengths.is_complex()
    ):
        raise ValueError(f"lengths must be integers, got dtype {lengths.dtype}.")
    return lengths.to(torch.int64, copy=True)


def normalize_lengths(lengths: Tensor | None, x: Tensor) -> Tensor:
    """
    Valid extent of each sample as an int64 CPU tensor of shape (B, ndim).

    Args:
        lengths: None (full extent), (B,) for 1D inputs, or (B, ndim).
        x: Input of shape (B, C, *N).
    """
    B = x.shape[0]
    spatial = tuple(x.shape[2:])
    ndim = len(spatial)
    if ndim == 0:
        raise ValueError(f"Expected input of shape (B, C, *spatial), got {tuple(x.shape)}.")

    # NOTE: the device is spelled out in case of `torch.set_default_device`.
    full = torch.tensor(spatial, dtype=torch.int64, device="cpu")
    if lengths is None:
        return full.expand(B, ndim).clone()

    lengths = as_lengths(lengths)
    if lengths.dim() == 1 and ndim == 1:
        lengths = lengths.unsqueeze(1)
    if tuple(lengths.shape) != (B, ndim):
        raise ValueError(
            f"Expected lengths of shape ({B},) for 1D or ({B}, {ndim}), got {tuple(lengths.shape)}."
        )
    if bool((lengths < 1).any()) or bool((lengths > full).any()):
        raise ValueError(f"lengths must lie in [1, {list(spatial)}] per dim.")
    return lengths


def _sample_outputs(
    body: nn.Module,
    x: Tensor,
    lengths: Tensor | None,
    pad_value: float | None,
    geometry: Geometry | None,
    op: ReduceOp | None = None,
) -> Iterator[tuple[int, list[int], Tensor]]:
    """
    Yield (b, extent, body output (1, C_out, *m)) for each sample, cropped to
    its extent and padded to `geometry.min_size` if needed.
    """
    if pad_value is not None and geometry is None:
        raise ValueError("pad_value requires geometry.")
    extents = normalize_lengths(lengths, x)
    ndim = extents.shape[1]
    modules = [body, op] if isinstance(op, nn.Module) else [body]
    device = next((t for m in modules for t in (*m.parameters(), *m.buffers())), x).device
    for b in range(x.shape[0]):
        extent = extents[b].tolist()
        xb = x[(slice(b, b + 1), slice(None), *(slice(0, n) for n in extent))]
        xb = xb.to(device, copy=True)  # the body may write to its input

        if geometry is not None:
            short = [max(0, m - n) for m, n in zip(geometry.min_size, extent, strict=True)]
            if any(short) and pad_value is None:
                raise ValueError(
                    f"Sample {b} (extent {extent}) is shorter than {list(geometry.min_size)}, "
                    f"the shortest input with an output. Pass pad_value to pad short samples."
                )
            if any(short):
                pad = []
                for s in reversed(short):  # F.pad starts from the last dim.
                    pad += [0, s]
                xb = F.pad(xb, pad, value=pad_value)

        out = body(xb)  # (1, C_out, *m)
        if out.dim() != ndim + 2 or out.shape[0] != 1:
            raise ValueError(
                f"Expected body output of shape (1, C_out, *spatial), got {tuple(out.shape)}."
            )
        yield b, extent, out


def reference_max_pool(
    body: nn.Module,
    x: Tensor,
    *,
    k: int | None = None,
    output_size: tuple[int, ...] | None = None,
    lengths: Tensor | None = None,
    pad_value: float | None = None,
    geometry: Geometry | None = None,
) -> tuple[Tensor, Tensor]:
    """
    Global, top-k or adaptive-grid max pooling over `body`, computed naively one sample at a time.

    Ties go to the earliest position in raster order.

    Args:
        body: Maps (1, C_in, *n) to (1, C_out, *m).
        x: Input of shape (B, C_in, *N), any device. Samples are moved to the
            device of the body's parameters.
        k: None for global max, else top-k.
        output_size: None, or one bin count per spatial dim for adaptive max
            pooling (bins as in `torch.nn.AdaptiveMaxPool*d`). Excludes `k`.
        lengths: (B,) or (B, ndim) valid extents. None means full extent.
        pad_value: Pad samples shorter than `geometry.min_size` to it with this
            value (requires `geometry`). If None, short samples raise.
        geometry: If given, short samples are detected before running the body.

    Returns:
        values: (B, C_out), (B, C_out, k) sorted descending, or
            (B, C_out, *output_size). Carries gradients.
        indices: int64 output positions, (B, C_out, ndim), (B, C_out, k, ndim)
            or (B, C_out, *output_size, ndim).
    """
    if k is not None and k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    if output_size is not None:
        if k is not None:
            raise ValueError("Pass k or output_size, not both.")
        return _reference_grid(body, x, output_size, lengths, pad_value, geometry)
    topk = 1 if k is None else k

    values = []
    indices = []
    for b, extent, out in _sample_outputs(body, x, lengths, pad_value, geometry):
        spatial_out = tuple(out.shape[2:])
        flat = out[0].flatten(1)  # (C_out, P)
        if flat.shape[1] < topk:
            raise ValueError(
                f"Sample {b} (extent {extent}) has {flat.shape[1]} output positions, "
                f"need at least {topk}. Pass pad_value to pad short samples."
            )

        vals, order = torch.sort(flat, dim=1, descending=True, stable=True)
        order = order[:, :topk]  # (C_out, k)
        values.append(vals[:, :topk])
        indices.append(
            torch.stack(torch.unravel_index(order, spatial_out), dim=-1)
        )  # (C_out, k, ndim)

    v = torch.stack(values)  # (B, C_out, k)
    i = torch.stack(indices).to(torch.int64)  # (B, C_out, k, ndim)
    if k is None:
        return v.squeeze(2), i.squeeze(2)
    return v, i


def _reference_grid(
    body: nn.Module,
    x: Tensor,
    output_size: tuple[int, ...],
    lengths: Tensor | None,
    pad_value: float | None,
    geometry: Geometry | None,
) -> tuple[Tensor, Tensor]:
    """
    Adaptive max pooling with explicit bins: bin i of n positions split into G
    is [floor(i*n/G), ceil((i+1)*n/G)).
    """
    values = []
    indices = []
    for _, _, out in _sample_outputs(body, x, lengths, pad_value, geometry):
        spatial_out = tuple(out.shape[2:])
        vals = torch.empty((out.shape[1], *output_size), dtype=out.dtype, device=out.device)
        shape = (out.shape[1], *output_size, len(output_size))
        idx = torch.empty(shape, dtype=torch.int64, device="cpu")
        for cell in itertools.product(*map(range, output_size)):
            starts = [i * n // g for i, n, g in zip(cell, spatial_out, output_size, strict=True)]
            stops = [
                -(-(i + 1) * n // g) for i, n, g in zip(cell, spatial_out, output_size, strict=True)
            ]
            box = out[(0, slice(None), *map(slice, starts, stops))]
            v, local = box.flatten(1).max(dim=1)  # first maximum: earliest in raster order
            coords = torch.stack(torch.unravel_index(local, box.shape[1:]), dim=-1)
            vals[(slice(None), *cell)] = v
            idx[(slice(None), *cell)] = coords.cpu() + torch.tensor(starts, device="cpu")
        values.append(vals)
        indices.append(idx)
    return torch.stack(values), torch.stack(indices).to(next(iter(values)).device)


def reference_reduce(
    body: nn.Module,
    x: Tensor,
    *,
    op: ReduceOp,
    lengths: Tensor | None = None,
    pad_value: float | None = None,
    geometry: Geometry | None = None,
) -> Tensor:
    """
    Dense reduction over `body`, computed naively one sample at a time.

    Args:
        body, x, lengths, pad_value, geometry: As for `reference_max_pool`.
        op: "sum", "mean", "logsumexp" or an `AttentionPool`.

    Returns:
        (B, C_out), or (B, C_out, Q) for attention with `queries=Q`, in the
        body's output dtype. Carries gradients.
    """
    values = []
    for _, _, out in _sample_outputs(body, x, lengths, pad_value, geometry, op):
        flat = out[0].flatten(1)  # (C_out, P)
        if op == "sum":
            values.append(flat.sum(dim=1))
        elif op == "mean":
            values.append(flat.mean(dim=1))
        elif op == "logsumexp":
            values.append(flat.logsumexp(dim=1))
        else:
            assert isinstance(op, AttentionPool)
            values.append(op(out)[0])
    return torch.stack(values)
