"""
Constant-memory pooling over a local body: the functional core.

Max pooling runs in two passes (design.md section 3). The search pass runs the
body tile by tile under no_grad and keeps the running top-k winners per (b, c).
The recompute pass runs the body with grad enabled on just the winners' input
windows. Peak device memory is one tile plus the winner windows, independent of
the input size.

Dense reductions (design.md section 5) reduce each tile to small partials under
non-reentrant checkpointing, then combine the partials with plain autograd.
Backward recomputes one tile at a time.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from collections.abc import Sequence
from typing import Any
from typing import Literal
from typing import overload

import torch
from torch import Tensor
from torch import nn
from torch.utils.checkpoint import checkpoint

from cmpool._geometry import Geometry
from cmpool._geometry import Tile
from cmpool._geometry import input_extent
from cmpool._reductions import ReduceOp
from cmpool._reductions import check_op
from cmpool._reductions import finish
from cmpool._reductions import merge
from cmpool._reductions import tile_partial
from cmpool._tiling import Fill
from cmpool._tiling import beyond
from cmpool._tiling import body_runner
from cmpool._tiling import fill_beyond
from cmpool._tiling import prefetch
from cmpool._tiling import prepare
from cmpool._tiling import run_body
from cmpool._tiling import run_tile
from cmpool._tiling import tile_plan
from cmpool._tiling import to_device
from cmpool._tiling import valid_output_counts

__all__ = [
    "max_pool",
    "merge_topk",
    "reduce",
]


################################################################################
# Max pooling
################################################################################


@overload
def max_pool(
    body: nn.Module,
    x: Tensor,
    *,
    geometry: Geometry | None = None,
    strict: bool = True,
    traced: bool = False,
    k: int | None = None,
    output_size: int | Sequence[int] | None = None,
    lengths: Tensor | None = None,
    pad_value: float | None = None,
    tile_size: int | Sequence[int] | None = None,
    compile_options: dict[str, Any] | bool | None = None,
    return_indices: Literal[False] = False,
) -> Tensor: ...


@overload
def max_pool(
    body: nn.Module,
    x: Tensor,
    *,
    geometry: Geometry | None = None,
    strict: bool = True,
    traced: bool = False,
    k: int | None = None,
    output_size: int | Sequence[int] | None = None,
    lengths: Tensor | None = None,
    pad_value: float | None = None,
    tile_size: int | Sequence[int] | None = None,
    compile_options: dict[str, Any] | bool | None = None,
    return_indices: Literal[True],
) -> tuple[Tensor, Tensor]: ...


@overload
def max_pool(
    body: nn.Module,
    x: Tensor,
    *,
    geometry: Geometry | None = None,
    strict: bool = True,
    traced: bool = False,
    k: int | None = None,
    output_size: int | Sequence[int] | None = None,
    lengths: Tensor | None = None,
    pad_value: float | None = None,
    tile_size: int | Sequence[int] | None = None,
    compile_options: dict[str, Any] | bool | None = None,
    return_indices: bool = False,
) -> Tensor | tuple[Tensor, Tensor]: ...


def max_pool(
    body: nn.Module,
    x: Tensor,
    *,
    geometry: Geometry | None = None,
    strict: bool = True,
    traced: bool = False,
    k: int | None = None,
    output_size: int | Sequence[int] | None = None,
    lengths: Tensor | None = None,
    pad_value: float | None = None,
    tile_size: int | Sequence[int] | None = None,
    compile_options: dict[str, Any] | bool | None = None,
    return_indices: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """
    Global, top-k or adaptive-grid max pooling over `body(x)` in constant memory.

    Matches the reference semantics (design.md section 2): each sample is pooled
    over its own valid extent (input past its end, even NaN or inf, changes
    neither values nor gradients), a NaN beats every number as in `torch.max`,
    and ties (NaNs included) go to the earliest position in raster order.

    Every limit and rough edge is listed in docs/limits.md; the ones cmpool
    cannot detect are repeated under the argument they concern. Check a pool
    with `cmpool.verify` in your tests: it catches wrong results on its inputs.

    Args:
        body: Valid body (body-validation.md) mapping (B, C_in, *n) to
            (B, C_out, *m). Must be in a state where BatchNorm and Dropout are
            in eval mode. NOT DETECTED (docs/limits.md section 2):
            1. Static analysis runs once per body and is cached: a layer
               replaced or a Python attribute `forward` branches on changed
               afterwards is not re-checked (`traced=True` notices replaced
               layers). Make a new pool after changing the body.
            2. With traced=False, a branch on `self.training` is checked only
               in the mode the body was first analyzed in.
            3. The body runs once per tile and once on the winner windows:
               hooks and side effects see tiles and windows, several times.
            4. Random tensors made only from constants (`torch.randn(4, 1)`)
               look like constants to the analysis; `check` catches them.
        x: Input of shape (B, C_in, *N) on any device (CPU, pinned and
            memory-mapped tensors included). Tiles and winner windows are
            moved to the compute device, that of the body's first parameter
            or buffer (else that of `x`); `x` itself is never copied whole.
        geometry: Receptive field and stride of `body`. None infers them by
            static analysis (body-validation.md); if given, they must match the
            inferred ones. The analysis runs once per body and is cached.
        strict: If True, the body must be proven valid by static analysis. If
            False, operations the analysis cannot follow are allowed with a
            warning (known-invalid ones are still rejected); `geometry` is then
            required, and empirical probes check the body on the first input
            at least as large as the receptive field (cached per body, geometry,
            dtype and device). Probes are evidence, not proof: behavior that
            depends on the data can pass them. A body the analysis proves valid
            is never probed by itself: `@cmpool.local` declarations in it are
            trusted (NOT DETECTED if wrong; probe with `pool.check(x)`).
        traced: Run the body as its traced graph (torch.fx) instead of calling
            it. Required for bodies that pad (conv padding, ceil_mode pools,
            constant pads): the graph applies the padding at each sample's real
            end. Not needed for unpadded bodies; cannot be combined with
            `strict=False`. The graph is a snapshot, as with `torch.jit.trace`.
            cmpool raises on train/eval branches, attribute writes during
            tracing and hooks on the body module, and traces again when a
            submodule, parameter or `forward` is replaced. NOT DETECTED
            (docs/limits.md section 2):
            1. A Python setting `forward` branches on, changed after the pool
               was made, is ignored: the traced branch keeps running. Make a
               new pool (`cmpool.verify` catches it on its inputs).
            2. Python side effects in `forward` (print, logging, counters) run
               only while tracing, not on each call.
            A padded max pool window holding only padding (dilation) gives
            -inf, as torch does.
        k: None for global max pooling. An int keeps the `k` largest values
            per channel, sorted descending; the recompute pass then runs
            B * C_out * k windows.
        output_size: None for global pooling. An int (broadcast to all
            spatial dims) or one int per dim gives adaptive max pooling over a
            grid of that size: bins follow `torch.nn.AdaptiveMaxPool*d` over
            each sample's valid output positions. The recompute pass then runs
            B * C_out * prod(output_size) windows. Cannot be combined with `k`.
        lengths: Valid extent per sample, (B,) for 1D or (B, ndim). None means
            the full extent. Output positions whose window crosses a sample's
            extent are ignored.
        pad_value: Pad samples too short to have an output position (shorter
            than `geometry.min_size`, the receptive field for an unpadded body)
            up to that size with this value. If None, such samples raise.
        tile_size: Tile size in input elements per spatial dim (an int is
            broadcast), rounded down to whole output positions. None picks a
            default.
        compile_options: How to compile the body. The pool itself always
            runs eagerly and a compiled caller graph-breaks at it. None:
            compile the body with default options when the caller is being
            compiled. A dict: always compile with these `torch.compile`
            options (needed for non-default options, or when the pool is
            nested where dynamo does not trace, e.g. under checkpoint). False:
            never compile. Compiled shapes depend on the batch size but not on
            the input size: keep batches the same size, and run a ragged last
            batch uncompiled (e.g. under `torch.compiler.set_stance("force_eager")`).
            Each body has its own budget of `torch._dynamo.config.recompile_limit`
            compiled versions. `fullgraph=True` across the pool is not
            supported. Do not wrap the pool in activation checkpointing: it
            would re-run the search in backward.
        return_indices: Also return the winners' output positions. Exact ties
            inside the body (max or avg pools, constant pads) and near-ties
            under reduced precision can pick a different winner of equal or
            near-equal value than a naive run, through float noise between
            tile and whole-input kernels.

    Returns:
        values: (B, C_out), (B, C_out, k) for top-k, or (B, C_out, *output_size)
            for a grid, on the compute device, in the body's output dtype.
            Carries gradients to the body's parameters and to `x`.
        indices: If `return_indices`, int64 output positions of shape
            (B, C_out, ndim), (B, C_out, k, ndim) for top-k, or
            (B, C_out, *output_size, ndim) for a grid, on the compute device.
            Map them to input windows with `geometry.input_window`.

    Raises:
        ValueError: On bad arguments, a body that static analysis cannot prove
            valid (the message names the layer and a fix) or, with
            `strict=False`, that fails a probe, a too-short sample
            without `pad_value`, a sample with fewer than `k` output
            positions, train-mode BatchNorm or Dropout in `body`, or
            body output shapes that contradict the geometry.
    """
    # NOTE: evaluated in the traced part: a constant True under dynamo, False in eager.
    compiling = torch.compiler.is_compiling()
    return _max_pool(
        body, x, geometry=geometry, strict=strict, traced=traced, k=k, output_size=output_size,
        lengths=lengths, pad_value=pad_value, tile_size=tile_size,
        compile_options=compile_options, compiling=compiling, return_indices=return_indices,
    )  # fmt: skip


@torch.compiler.disable
def _max_pool(
    body: nn.Module,
    x: Tensor,
    *,
    geometry: Geometry | None,
    strict: bool,
    traced: bool,
    k: int | None,
    output_size: int | Sequence[int] | None,
    lengths: Tensor | None,
    pad_value: float | None,
    tile_size: int | Sequence[int] | None,
    compile_options: dict[str, Any] | bool | None,
    compiling: bool,
    return_indices: bool,
) -> Tensor | tuple[Tensor, Tensor]:
    if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k < 1):
        raise ValueError(f"k must be None or an int >= 1, got {k!r}.")
    if k is not None and output_size is not None:
        raise ValueError("Pass k or output_size, not both: top-k per grid bin is not supported.")
    geometry, device, extents, fill, graph = prepare(
        body, x, geometry, strict, traced, lengths, pad_value
    )
    grid = None if output_size is None else _grid(output_size, geometry.ndim)
    topk = 1 if k is None else k
    for b, extent in enumerate(extents.tolist()):
        count = math.prod(geometry.num_outputs(extent))
        if count < topk:
            raise ValueError(
                f"Sample {b} (extent {extent}) has {count} output positions, but k={k}. "
                f"Lower k, or drop or lengthen short samples."
            )

    # NOTE: with traced=True the pool runs the masked traced graph (analysis.py)
    # in place of the body, passing each sample's end; otherwise `ends` is None
    # and the body is called as usual.
    target = body if graph is None else graph
    ends = None if graph is None else extents.to(device)
    run = body_runner(target, compile_options, compiling)
    with torch.no_grad():
        winners = _search(
            run, target, x, geometry, extents, fill, ends, tile_size, topk, grid, device
        )
    values = _recompute(run, target, x, geometry, winners, fill, ends, device)
    if grid is not None:
        B, C_out = values.shape[:2]
        values, winners = values.view(B, C_out, *grid), winners.view(B, C_out, *grid, -1)
    elif k is None:
        values, winners = values.squeeze(2), winners.squeeze(2)
    if return_indices:
        return values, winners
    return values


def _grid(output_size: int | Sequence[int], ndim: int) -> tuple[int, ...]:
    """
    Validate `output_size` and return it as one int per spatial dim.
    """
    if isinstance(output_size, int):
        grid = (output_size,) * ndim
    elif isinstance(output_size, Sequence):
        grid = tuple(output_size)
    else:
        grid = ()
    if len(grid) != ndim or any(
        isinstance(g, bool) or not isinstance(g, int) or g < 1 for g in grid
    ):
        raise ValueError(
            f"output_size must be an int >= 1 or {ndim} such ints (one per spatial dim), got "
            f"{output_size!r}."
        )
    return grid


################################################################################
# Dense reductions
################################################################################


def reduce(
    body: nn.Module,
    x: Tensor,
    *,
    op: ReduceOp = "mean",
    geometry: Geometry | None = None,
    strict: bool = True,
    traced: bool = False,
    lengths: Tensor | None = None,
    pad_value: float | None = None,
    tile_size: int | Sequence[int] | None = None,
    compile_options: dict[str, Any] | bool | None = None,
) -> Tensor:
    """
    Reduce `body(x)` over all valid output positions in near-constant memory.

    Each tile is moved to the device, run through the body and reduced to
    small partials under non-reentrant `torch.utils.checkpoint`, so autograd
    keeps no tile activations; backward recomputes the tiles one at a time
    (about 2x forward compute). Device memory is one tile's activations plus
    a few (B, C_out) partials per tile.

    As with any activation checkpointing, NOT DETECTED: parameters changed in
    place between forward and backward (e.g. an optimizer step) give wrong
    gradients, since backward recomputes the tiles with the new values. A
    compiled body whose guards change in between (it mutates Python state)
    raises in backward. The limits of `cmpool.functional.max_pool`'s `body`,
    `strict` and `traced` apply too (docs/limits.md).

    Args:
        body: Valid body (body-validation.md) mapping (B, C_in, *n) to
            (B, C_out, *m), with BatchNorm and Dropout in eval mode.
        x: Input of shape (B, C_in, *N) on any device; see
            `cmpool.functional.max_pool`.
        op: "sum", "mean" or "logsumexp" over each sample's valid output
            positions, per channel, or a `cmpool.AttentionPool(C_out)` (its
            query gets gradients).
        geometry, strict, traced, lengths, pad_value, tile_size,
            compile_options: As for `cmpool.functional.max_pool`.

    Returns:
        (B, C_out) on the compute device, in float32, or float64 if the body
        outputs float64 (the partials never use reduced precision). Carries
        gradients to the body's parameters, to `x` and to the op's query.

    Raises:
        ValueError: On a bad `op`, an AttentionPool whose channels differ from
            C_out, and as for `cmpool.functional.max_pool`.
    """
    # NOTE: evaluated in the traced part: a constant True under dynamo, False in eager.
    compiling = torch.compiler.is_compiling()
    return _reduce(
        body, x, op=op, geometry=geometry, strict=strict, traced=traced, lengths=lengths,
        pad_value=pad_value, tile_size=tile_size, compile_options=compile_options,
        compiling=compiling,
    )  # fmt: skip


@torch.compiler.disable
def _reduce(
    body: nn.Module,
    x: Tensor,
    *,
    op: ReduceOp,
    geometry: Geometry | None,
    strict: bool,
    traced: bool,
    lengths: Tensor | None,
    pad_value: float | None,
    tile_size: int | Sequence[int] | None,
    compile_options: dict[str, Any] | bool | None,
    compiling: bool,
) -> Tensor:
    check_op(op)
    geometry, device, extents, fill, graph = prepare(
        body, x, geometry, strict, traced, lengths, pad_value
    )
    target = body if graph is None else graph  # see _max_pool
    ends = None if graph is None else extents.to(device)
    run = body_runner(target, compile_options, compiling)
    plan = tile_plan(geometry, x, tile_size)
    valid_outputs = valid_output_counts(geometry, extents, device)  # (B, ndim)

    def partial(x: Tensor, tile: Tile, moved: Tensor | None = None) -> tuple[Tensor, ...]:
        y = run_tile(run, target, x, plan, tile, fill, ends, device, moved)
        invalid = beyond(tile.out_start, valid_outputs, y.shape[2:])  # (B, *outputs)
        return tile_partial(op, y.flatten(2), invalid.flatten(1))

    if torch.is_grad_enabled():
        # NOTE: no prefetch here: the checkpoint would save each prefetched
        # tile input for the backward, so memory would grow with the input.
        # NOTE: bodies hold no randomness (train-mode Dropout is rejected), so
        # the RNG state need not be replayed. Replaying it also fails when
        # compiling the body first touches the device inside the checkpoint.
        partials = [
            checkpoint(partial, x, tile, use_reentrant=False, preserve_rng_state=False)
            for tile in plan
        ]
    else:
        partials = [partial(x, tile, moved) for tile, moved in prefetch(x, plan, device)]
    return finish(op, merge(op, partials), valid_outputs.prod(dim=1))


################################################################################
# Search pass
################################################################################


def _search(
    run: Callable[..., Tensor],
    body: nn.Module,
    x: Tensor,
    geometry: Geometry,
    extents: Tensor,
    fill: Fill | None,
    ends: Tensor | None,
    tile_size: int | Sequence[int] | None,
    k: int,
    grid: tuple[int, ...] | None,
    device: torch.device,
) -> Tensor:
    """
    Run `body` tile by tile and return the winning output positions per channel.

    Returns:
        (B, C_out, K, ndim) int64 on `device`: the `k` winners best first
        (K = k), or with a `grid`, the winner of each grid bin in raster order
        (K = prod(grid)).
    """
    ndim = geometry.ndim
    plan = tile_plan(geometry, x, tile_size)
    num_outputs = plan.num_outputs
    valid_outputs = valid_output_counts(geometry, extents, device)
    # Raster-order strides over the output grid, for tie-breaking across tiles.
    raster = tuple(math.prod(num_outputs[d + 1 :]) for d in range(ndim))
    bins = None if grid is None else _adaptive_bins(valid_outputs, grid)

    best: tuple[Tensor, Tensor] | None = None
    for tile, moved in prefetch(x, plan, device):
        y = run_tile(run, body, x, plan, tile, fill, ends, device, moved)
        if bins is None:
            invalid = beyond(tile.out_start, valid_outputs, y.shape[2:])  # (B, *outputs)
            best = merge_topk(best, y, tile.out_start, invalid, k, raster)
        else:
            best = _merge_bins(best, y, tile.out_start, bins, raster)

    assert best is not None
    return torch.stack(_unravel(best[1], num_outputs), dim=-1)


def _unravel(flat: Tensor, shape: Sequence[int]) -> list[Tensor]:
    """
    Coordinates of raster-order flat positions in a box of `shape`, one tensor per dim.

    NOTE: unlike `torch.unravel_index`, this does not check bounds, which would
    synchronize with the device.
    """
    coords = []
    for n in reversed(shape):
        coords.append(flat % n)
        flat = flat // n
    return coords[::-1]


def _gather_clamped(x: Tensor, batch: Tensor, starts: Tensor, size: Sequence[int]) -> Tensor:
    """
    (T, C_in, *size) windows of x for samples `batch` (T,) at `starts`
    (T, ndim), with positions past the end of x clamped to its last element.
    """
    T, ndim = starts.shape
    index: list[Tensor] = []
    for d in range(ndim):
        position = starts[:, d : d + 1] + torch.arange(size[d], device=starts.device)
        shape = [T] + [1] * ndim
        shape[1 + d] = size[d]
        index.append(position.clamp(max=x.shape[2 + d] - 1).view(shape))
    # Advanced indices around a slice put their dims first: (T, *size, C_in).
    return x[(batch.view(T, *[1] * ndim), slice(None), *index)].movedim(-1, 1)


# Added to the flat position of a candidate that is not a valid position, so
# that merges, which order equal values by position, rank it after every
# valid one (a valid output can be -inf too). Flat positions stay far below.
_INVALID = 2**62


def _first_max(values: Tensor, valid: Tensor, dim: int) -> tuple[Tensor, Tensor, Tensor]:
    """
    Max over `dim` among valid positions; ties go to the first one.

    A valid -inf beats every invalid position, and a NaN wins as in `torch.max`.

    Args:
        values: Any shape.
        valid: Bool, broadcastable to `values`.
        dim: Dim to reduce.

    Returns:
        (max, index of the first valid position holding it, any valid
        position), `dim` removed. Without valid positions: -inf at index 0.
    """
    best = values.masked_fill(~valid, -math.inf).amax(dim=dim, keepdim=True)
    hit = valid & ((values == best) | (values.isnan() & best.isnan()))
    index = hit.to(torch.uint8).argmax(dim=dim)  # argmax returns the first maximum
    return best.squeeze(dim), index, hit.any(dim=dim)


def merge_topk(
    best: tuple[Tensor, Tensor] | None,
    y: Tensor,
    out_start: Sequence[int],
    invalid: Tensor,
    k: int,
    raster: Sequence[int],
) -> tuple[Tensor, Tensor]:
    """
    Merge one tile's outputs into the running top-k per (b, c).

    Ties go to the earliest position in global raster order.

    Args:
        best: Running (values (B, C_out, k'), flat positions (B, C_out, k'))
            sorted best first, or None before the first tile.
        y: (B, C_out, *per_tile) body output of the tile.
        out_start: Global output position of the tile's first element.
        invalid: (B, *per_tile) bool, True at positions to leave out.
        k: Number of winners to keep.
        raster: Raster-order strides over the global output grid, ndim ints.

    Returns:
        The updated running (values, flat positions); only `k` are kept.
    """
    per_tile = tuple(y.shape[2:])
    # NOTE: within a tile, local raster order agrees with global raster
    # order, so the first maximum and a stable sort break ties correctly.
    # Across tiles it does not in N-d, so the merge compares positions
    # explicitly. Invalid positions rank below every valid one, even a valid
    # -inf (see `_first_max` and `_INVALID`).
    # NOTE: torch.topk does not promise which tied elements it returns or
    # their order, hence the full stable sort for k > 1. It costs more than
    # topk on large tiles; if profiling shows it matters, add an opt-in flag
    # for native topk with ties broken arbitrarily (D46).
    y = y.flatten(2)  # (B, C_out, P)
    invalid = invalid.flatten(1).unsqueeze(1)  # (B, 1, P)
    if k == 1:
        values, local, _ = _first_max(y, ~invalid, dim=2)
        values, local = values.unsqueeze(2), local.unsqueeze(2)  # (B, C_out, 1)
    else:
        # Valid positions first, each group in raster order, so the stable
        # sort puts a valid -inf before an invalid one.
        order = invalid.to(torch.uint8).argsort(dim=2, stable=True)  # (B, 1, P)
        y = y.masked_fill(invalid, -math.inf).gather(2, order.expand_as(y))
        values, local = torch.sort(y, dim=2, descending=True, stable=True)
        values, local = values[..., :k], local[..., :k]  # (B, C_out, k')
        local = order.expand_as(y).gather(2, local)
    coords = _unravel(local, per_tile)  # ndim of (B, C_out, k')
    flat = sum((c + s) * r for c, s, r in zip(coords, out_start, raster, strict=True))
    assert isinstance(flat, Tensor)  # (B, C_out, k')
    flat = flat + invalid.expand(*y.shape[:2], -1).gather(2, local) * _INVALID
    if best is None:
        return values, flat
    # Order candidates by position, then stably by value: ties keep the earliest.
    values = torch.cat([best[0], values], dim=2)
    flat = torch.cat([best[1], flat], dim=2)
    order = flat.argsort(dim=2)
    values, flat = values.gather(2, order), flat.gather(2, order)
    order = values.argsort(dim=2, descending=True, stable=True)[..., :k]
    return values.gather(2, order), flat.gather(2, order)


def _adaptive_bins(valid_outputs: Tensor, grid: tuple[int, ...]) -> list[tuple[Tensor, Tensor]]:
    """
    Adaptive pooling bins per sample and dim, as in `torch.nn.AdaptiveMaxPool*d`.

    Bin i of n positions split into G bins is [floor(i*n/G), ceil((i+1)*n/G)).
    Bins of neighbors overlap when G does not divide n, and repeat when n < G.

    Args:
        valid_outputs: (B, ndim) int64 valid output positions per sample.
        grid: Number of bins per dim.

    Returns:
        Per dim d, (start, stop) of shape (B, grid[d]) int64, stop exclusive.
    """
    bins = []
    for d, G in enumerate(grid):
        n = valid_outputs[:, d : d + 1]  # (B, 1)
        i = torch.arange(G, device=n.device)  # (G,)
        bins.append(((i * n) // G, ((i + 1) * n + G - 1) // G))
    return bins


def _merge_bins(
    best: tuple[Tensor, Tensor] | None,
    y: Tensor,
    out_start: tuple[int, ...],
    bins: list[tuple[Tensor, Tensor]],
    raster: Sequence[int],
) -> tuple[Tensor, Tensor]:
    """
    Merge one tile's outputs into the running winner of each adaptive grid bin.

    Ties go to the earliest position in global raster order.

    Args:
        best: Running (values, flat positions), each (B, C_out, prod(grid)) in
            raster order over the grid, or None before the first tile.
        y: (B, C_out, *per_tile) body output of the tile.
        out_start: Global output position of the tile's first element.
        bins: Per dim, (start, stop) of shape (B, G_d); see `_adaptive_bins`.
        raster: Raster-order strides over the global output grid, ndim ints.

    Returns:
        The updated running (values, flat positions). A bin that has met no
        position yet holds -inf at a position offset by `_INVALID`.
    """
    B = y.shape[0]
    ndim = len(bins)
    # Bins are boxes, so the max over a bin is a max over one dim at a time.
    # Reduce the last dim first: each step keeps the first maximum among the
    # bin's members along its dim (`_first_max`), so the result is the
    # earliest in raster order, and positions outside the bin never win, even
    # against a valid -inf. A bin this tile misses holds -inf at a position
    # offset by `_INVALID`, which the merge ranks last.
    # NOTE: the first step materializes G_last copies of the tile output.
    values = y  # (B, C_out, *t_<d, t_d, *G_>d), then (B, C_out, *t_<d, G_d, *G_>d)
    coords: Tensor | None = None  # (B, C_out, *t_<d, t_d, *G_>d, ndim - 1 - d) local coordinates
    seen: Tensor | None = None  # (B, *G_>=d): the bin holds a position of this tile
    for d in reversed(range(ndim)):
        start, stop = bins[d]  # (B, G_d)
        G, t = start.shape[1], values.shape[2 + d]
        pos = out_start[d] + torch.arange(t, device=y.device)  # (t_d,)
        member = (start.unsqueeze(2) <= pos) & (pos < stop.unsqueeze(2))  # (B, G_d, t_d)
        hits = member.any(dim=2).view(B, G, *([1] * (ndim - 1 - d)))
        seen = hits if seen is None else hits & seen.unsqueeze(1)  # (B, G_d, *G_>d)
        member = member.view(B, 1, *([1] * d), G, t, *([1] * (ndim - 1 - d)))
        # _first_max masks non-members; its masked_fill broadcasts to G_d copies.
        values, arg, _ = _first_max(values.unsqueeze(2 + d), member, dim=3 + d)
        if coords is None:
            coords = arg.unsqueeze(-1)
        else:
            shape = (*coords.shape[: 2 + d], G, *coords.shape[2 + d :])
            index = (
                arg.unsqueeze(3 + d).unsqueeze(-1).expand(*arg.shape[: 3 + d], 1, *shape[4 + d :])
            )
            found = coords.unsqueeze(2 + d).expand(shape).gather(3 + d, index).squeeze(3 + d)
            coords = torch.cat([arg.unsqueeze(-1), found], dim=-1)
    assert coords is not None
    values, coords = values.flatten(2), coords.flatten(2, -2)  # (B, C_out, K), (B, C_out, K, ndim)
    flat = sum((coords[..., d] + out_start[d]) * raster[d] for d in range(ndim))
    assert isinstance(flat, Tensor) and seen is not None  # (B, C_out, K)
    flat = flat + (~seen).flatten(1).unsqueeze(1) * _INVALID
    if best is None:
        return values, flat
    # A NaN beats every number, as in `_first_max`; equal values (NaN too) go by position.
    nan, best_nan = values.isnan(), best[0].isnan()
    tied = (values == best[0]) | (nan & best_nan)
    better = (values > best[0]) | (nan & ~best_nan) | (tied & (flat < best[1]))
    return torch.where(better, values, best[0]), torch.where(better, flat, best[1])


################################################################################
# Recompute pass
################################################################################


def _recompute(
    run: Callable[..., Tensor],
    body: nn.Module,
    x: Tensor,
    geometry: Geometry,
    winners: Tensor,
    fill: Fill | None,
    ends: Tensor | None,
    device: torch.device,
) -> Tensor:
    """
    Run `body` with grad on each winner's input window and return its value.

    Args:
        winners: (B, C_out, k, ndim) output positions on `device`.
        ends: As for `run_tile`.

    Returns:
        (B, C_out, k) values on `device`.

    Every winner gets its own window, so the body always sees B * C_out * k
    windows of one size (one fixed shape for compile, D31). A window is the
    slice for its one output (`_geometry.input_slice`): unpadded, exactly the
    receptive field; padded, it starts on the stride grid and also covers
    outputs next to the winner.
    """
    B, C_out, K, ndim = winners.shape
    U = B * C_out * K
    spatial = x.shape[2:]
    size = input_extent(geometry, (1,) * ndim)
    # First output of each window, on the stride grid (or 0).
    lead = [-(-left // s) for (left, _), s in zip(geometry.padding, geometry.stride, strict=True)]
    first = (winners - torch.tensor(lead, device=device)).clamp(min=0)  # (B, C_out, K, ndim)
    starts = (first * torch.tensor(geometry.stride, device=device)).reshape(U, ndim)

    # Gather the windows where x lives, then move only them to the device. An
    # unpadded window lies inside x: a view of x as (B, *window starts, C_in,
    # *window) needs one index per window, not per element. A padded window can
    # run past the end of x (as can any window when x is shorter than one), so it
    # is gathered element by element, repeating x's last element; masks (ends,
    # fill) hide what lies past each sample's end.
    host_starts = starts.to(x.device)
    batch = torch.arange(B, device=x.device).view(B, 1, 1).expand(B, C_out, K).reshape(U)
    if not geometry.padded and all(n >= w for n, w in zip(spatial, size, strict=True)):
        windows = x
        for d in range(ndim):
            windows = windows.unfold(2 + d, size[d], geometry.stride[d])
        windows = windows.movedim(1, 1 + ndim)  # (B, *starts, C_in, *window)
        windows = windows[(batch, *first.reshape(U, ndim).to(x.device).unbind(-1))]
    else:
        windows = _gather_clamped(x, batch, host_starts, size)  # (U, C_in, *window)
    windows = to_device(windows.contiguous(), device)  # one layout for compile
    # An unpadded window of a valid output lies inside its sample (unless padded to min_size).
    if fill is not None and fill.needed() and (geometry.padded or fill.padded):
        limits = fill.limits.view(B, 1, 1, ndim).expand(B, C_out, K, ndim).reshape(U, ndim)
        windows = fill_beyond(windows, starts, limits, size, fill.value)
    if ends is not None:
        ends = ends.view(B, 1, 1, ndim).expand(B, C_out, K, ndim).reshape(U, ndim) - starts

    y = run_body(run, body, windows, geometry, ends)  # (U, C_out, *outputs per window)
    # Window (b, c, j) contributes channel c at the winner's place in the window.
    channel = torch.arange(C_out, device=device).view(1, C_out, 1).expand(B, C_out, K)
    place = (winners - first).reshape(U, ndim)
    return y[(torch.arange(U, device=device), channel.reshape(U), *place.unbind(-1))].view(
        B, C_out, K
    )
