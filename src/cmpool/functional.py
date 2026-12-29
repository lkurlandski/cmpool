"""
Constant-memory pooling over a local body: the functional core.

Two algorithms. Tile checkpointing, for every op: each tile is reduced to
small partials (max: its top-k or grid-bin candidates) under non-reentrant
checkpointing, and the partials are combined with plain autograd; backward
recomputes one tile at a time. The window recompute, for max only, generalizes
Raff et al., "Classifying Sequences of Extreme Length with Constant Memory
Applied to Malware Detection", AAAI 2021: a search pass runs the body tile by
tile under no_grad and keeps the running winners per (b, c), then the body
runs with grad on just the winners' input windows. Peak device memory is one
tile's activations, or one tile plus the winner windows, independent of the
input size.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Sequence
from contextlib import contextmanager
from contextlib import nullcontext
from itertools import zip_longest
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import overload

import torch
from torch import Tensor
from torch import nn
from torch._C import _autograd
from torch.nn.functional import pad
from torch.utils.checkpoint import checkpoint

from cmpool._distributed import agreement
from cmpool._distributed import gather
from cmpool._distributed import resolve_group
from cmpool._distributed import signature
from cmpool._distributed import tile_share
from cmpool._dropout import Masks
from cmpool._dropout import draw_seed
from cmpool._geometry import Geometry
from cmpool._geometry import Tile
from cmpool._geometry import TilePlan
from cmpool._geometry import as_int
from cmpool._geometry import input_extent
from cmpool._reductions import ReduceOp
from cmpool._reductions import check_op
from cmpool._reductions import finish
from cmpool._reductions import merge
from cmpool._reductions import tile_partial
from cmpool._tiling import SIGNED
from cmpool._tiling import Fill
from cmpool._tiling import Staging
from cmpool._tiling import beyond
from cmpool._tiling import body_runner
from cmpool._tiling import ends_inside
from cmpool._tiling import fill_beyond
from cmpool._tiling import prefetch
from cmpool._tiling import prepare
from cmpool._tiling import run_body
from cmpool._tiling import run_tile
from cmpool._tiling import tile_plan
from cmpool._tiling import valid_output_counts
from cmpool._tiling import warn_if_slow_copy

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

__all__ = [
    "max_pool",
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
    algorithm: Algorithm = "windows",
    process_group: ProcessGroup | None = None,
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
    algorithm: Algorithm = "windows",
    process_group: ProcessGroup | None = None,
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
    algorithm: Algorithm = "windows",
    process_group: ProcessGroup | None = None,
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
    algorithm: Algorithm = "windows",
    process_group: ProcessGroup | None = None,
    return_indices: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """
    Global, top-k or adaptive-grid max pooling over `body(x)` in constant memory.

    Matches running the body on each sample alone: each sample is pooled
    over its own valid extent (input past its end, even NaN or inf, changes
    neither values nor gradients), a NaN beats every number as in `torch.max`,
    and ties (NaNs included) go to the earliest position in raster order.

    The window recompute (the default) is the method of Raff et al., AAAI 2021,
    generalized to N-d tiles, top-k and grids, ragged batches and padded bodies.

    Limits and rough edges are listed under the argument they concern; the
    documentation ("Limitations") has the main ones. Check a pool with `cmpool.verify` in your
    tests: it catches wrong results on its inputs.

    Args:
        body: Valid body mapping (B, C_in, *n) to floating-point (B, C_out, *m): local (each
            output position depends only on a bounded input window, the same
            way everywhere), batch-independent and deterministic, apart from
            dropout layers. BatchNorm must be in eval mode, and Dropout in
            train mode needs `traced=True`. Rejected: plain functions (wrap them
            in an `nn.Module`), normalization or reductions over space,
            attention, recurrent layers, adaptive pools, positional embeddings,
            resampling (transposed convs, `nn.Upsample`, `F.interpolate`),
            reflect, replicate and circular padding, negative `F.pad`,
            functional `F.dropout` and `F.batch_norm`, random operations, the input's
            size or batch size used as a number, `out=` arguments, and a tensor
            modified in place while another view of its memory is used later;
            also, unless `strict=False`, `view`, `reshape`, untraceable control
            flow and unknown operations. NOT DETECTED:

            1. Static analysis runs once per body and is cached until
               a layer or its `forward` is replaced. A layer's setting or a
               Python attribute `forward` branches on, changed afterwards, is
               not re-checked, nor is anything replaced inside a
               `@cmpool.local` module or with strict=False. Make a new
               `cmpool.MaxPool` or `cmpool.Reduce` after changing the body,
               which analyzes it again, also for this function.
            2. With traced=False, a branch on `self.training` is checked only
               in the mode the body was first analyzed in.
            3. The body runs once per tile and once on the winner windows:
               hooks and side effects see tiles and windows, several times.
            4. Random tensors made only from constants (`torch.randn(4, 1)`)
               look like constants to the analysis; `check` catches them.
        x: Input of shape (B, C_in, *N) on any device (CPU, pinned and
            memory-mapped tensors included). Tiles and winner windows are
            moved to the compute device, that of the body's first parameter
            or buffer (if it has none, that of the `AttentionPool`, else that
            of `x`); `x` itself is never copied whole.
            An `x` already on the GPU still takes up its own size there.
            Tiles of a pinned, row-major host `x` are copied straight from
            it to a CUDA device; any other host `x` has each tile gathered
            on the CPU first, which is slower and warns once per body (set
            CMPOOL_NO_SLOW_COPY_WARNING=1 to silence it). An empty batch (B = 0)
            gives an empty result, if the body can run on one.
        geometry: Receptive field and stride of `body`. None infers them by
            static analysis; if given, they must match the
            inferred ones. The analysis is cached per body until a new pool is
            made or a layer is replaced.
        strict: If True, the body must be proven valid by static analysis. If
            False, operations the analysis cannot follow are allowed with a
            warning (known-invalid ones are still rejected); `geometry` is then
            required, and empirical probes check the body on the first input
            at least as large as the receptive field (cached per body, geometry,
            dtype and device). Probes are evidence, not proof: behavior that
            depends on the data can pass them. A body the analysis proves valid
            is never probed by itself: `@cmpool.local` declarations in it are
            trusted (NOT DETECTED if wrong; probe with `pool.check(x)`). The
            exception is a body with forward hooks, which the analysis does not
            see: it is probed on the first input, and again if hooks are added.
        traced: Run the body as its traced graph (torch.fx) instead of calling
            it. Required for bodies that pad (conv padding, ceil_mode pools,
            constant pads): the graph applies the padding at each sample's real
            end. Also required for dropout layers in train mode: a call draws
            one seed from torch's default CPU generator, and each mask element
            is a hash of it, the layer, the sample, the channel and the
            position, so the result is that of one randomly thinned network,
            whatever the tile size. The masks are not those `body(x)` would
            draw. Dropout inside `@cmpool.local` modules, hooks on an active
            dropout layer, and channel-wise dropout on another layout than
            channels-first raise. Not needed for other bodies; cannot be
            combined with `strict=False`. The graph is a snapshot, as with `torch.jit.trace`.
            cmpool raises on train/eval branches, attribute writes during
            tracing and hooks on the body module, and traces again when a
            submodule, parameter or `forward` is replaced. NOT DETECTED:

            1. A Python setting `forward` branches on, changed after the pool
               was made, is ignored: the traced branch keeps running. Make a
               new pool (`cmpool.verify` catches it on its inputs).
            2. Python side effects in `forward` (print, logging, counters) run
               only while tracing, not on each call.

            A padded max pool window holding only padding (dilation) gives
            -inf, as torch does. With kernel size 2, dilation and samples of
            different sizes, such windows can also make gradients NaN.
        k: None for global max pooling. An int keeps the `k` largest values
            per channel, sorted descending; the window recompute then runs
            B * C_out * k windows.
        output_size: None for global pooling. An int (broadcast to all
            spatial dims) or one int per dim gives adaptive max pooling over a
            grid of that size: bins follow `torch.nn.AdaptiveMaxPool*d` over
            each sample's valid output positions. The window recompute then
            runs B * C_out * prod(output_size) windows. Cannot be combined with `k`.
        lengths: Valid extent per sample, integers, (B,) for 1D or (B, ndim).
            None means the full extent. Output positions whose window crosses a sample's
            extent are ignored.
        pad_value: Pad samples too short to have an output position (shorter
            than `geometry.min_size`, the receptive field for an unpadded body)
            up to that size with this value, which the dtype of `x` must be able to
            hold. If None, such samples raise.
        tile_size: Tile size in input elements per spatial dim (an int is
            broadcast), rounded down to whole output positions. Larger tiles
            can be faster but use more memory. None picks a default, which
            favors memory.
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
            supported, and CUDA graphs are split at it. Do not wrap the pool
            in activation checkpointing: it would re-run the search in backward.
        algorithm: How the pool saves memory when gradients are needed
            (documentation, "How It Works"). Both first find the
            winners tile by tile. "windows": find them under no_grad, then run
            the body again with grad on each winner's receptive field:
            B * C_out * K windows (K = 1, k or prod(output_size)); fast when
            these are small, but their memory grows with C_out, K and the
            receptive field (overlapping windows are not shared). "tiles": run each
            tile under activation checkpointing, keeping only its candidates; backward runs each
            tile again (two forwards and one backward of the whole input,
            like `cmpool.functional.reduce`), memory one tile's activations;
            without grad, the search alone. Pick "tiles" for wide bodies with
            large receptive fields, where the windows do not fit. With
            "tiles", the limits of `reduce`'s checkpointing
            apply (parameters changed between forward and backward raise; other
            changes in between, listed there, are not detected),
            and NOT DETECTED: a non-deterministic kernel can move
            a near-tie when backward runs a tile again, so the gradient may
            reach a position whose value differs from the returned one by
            float noise.
        process_group: None runs all tiles here. A `torch.distributed` group
            splits them over its ranks (one process and device each), which
            saves time, not memory: every rank must make the same call with
            the same whole `x`, and gets the full result (with the first
            rank's dropout masks). Gradients are exact once averaged over the
            group's ranks, as `DistributedDataParallel` does: without it,
            average them yourself. That includes the gradient of an `x` that is a leaf,
            which DistributedDataParallel does not average. With "windows",
            every rank recomputes all winner windows. Each call starts by
            comparing the ranks' settings, so an invalid call or a mismatch
            raises on all of them. NOT DETECTED:

            1. Different values in `x` or in the parameters give wrong results.
            2. A rank that never makes the call, skips the backward pass, or
               fails after the comparison (e.g. out of memory) leaves the others
               waiting until the group's timeout.

            Not supported: a body wrapped in FSDP (it communicates in every call,
            and ranks can run different numbers of tiles, so they can hang), and
            with "tiles", second-order gradients (raises).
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
            positions, train-mode BatchNorm in `body` (or Dropout without
            `traced=True`), or body output shapes that contradict the geometry.
        RuntimeError: With `algorithm="tiles"`, if gradients are enabled and
            the body modifies in place a tensor that backward needs. (With
            "windows", PyTorch raises for this in backward.)
    """
    # NOTE: evaluated in the traced part: a constant True under dynamo, False in eager.
    compiling = torch.compiler.is_compiling()
    return _max_pool(
        body, x, geometry=geometry, strict=strict, traced=traced, k=k, output_size=output_size,
        lengths=lengths, pad_value=pad_value, tile_size=tile_size,
        compile_options=compile_options, algorithm=algorithm, process_group=process_group,
        compiling=compiling, return_indices=return_indices,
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
    algorithm: Algorithm,
    process_group: ProcessGroup | None,
    compiling: bool,
    return_indices: bool,
) -> Tensor | tuple[Tensor, Tensor]:
    group = resolve_group(process_group)
    with agreement(group, body, x) as settings:
        k = _check_k(k)
        if k is not None and output_size is not None:
            raise ValueError(
                "Pass k or output_size, not both: top-k per grid bin is not supported."
            )
        if algorithm not in _ALGORITHMS:
            raise ValueError(
                f"algorithm must be one of {', '.join(map(repr, _ALGORITHMS))}, got {algorithm!r}."
            )
        geometry, device, extents, fill, graph, dropout = prepare(
            body, x, geometry, strict, traced, lengths, pad_value
        )
        warn_if_slow_copy(body, x, device)
        grid = None if output_size is None else _grid(output_size, geometry.ndim)
        topk = 1 if k is None else k
        _check_topk(geometry, extents, k)
        # NOTE: with traced=True the pool runs the masked traced graph (analysis.py)
        # in place of the body, passing each sample's end; otherwise `ends` is None
        # and the body is called as usual.
        target = body if graph is None else graph
        ends = None if graph is None else extents.to(device)
        run = body_runner(target, compile_options, compiling)
        plan = tile_plan(geometry, x, tile_size)
        if group is not None:
            kind = ("max", algorithm, topk, grid)
            settings.update(_settings(body, x, extents, plan, pad_value, device, dropout, kind))

    seed = draw_seed(device, group) if dropout else None
    tiles, idle = tile_share(plan, group)
    valid_outputs = valid_output_counts(geometry, extents, device)
    if idle:  # no position of the tile it runs counts
        valid_outputs = torch.zeros_like(valid_outputs)
    if algorithm == "tiles":
        values, winners = _search(
            run, target, x, plan, tiles, valid_outputs, fill, ends, seed, topk, grid, device, group
        )
    else:
        with torch.no_grad():
            _, winners = _search(
                run,
                target,
                x,
                plan,
                tiles,
                valid_outputs,
                fill,
                ends,
                seed,
                topk,
                grid,
                device,
                group,
            )
        values = _recompute(run, target, x, geometry, winners, fill, ends, seed, device)
    if grid is not None:
        B, C_out = values.shape[:2]
        values, winners = values.view(B, C_out, *grid), winners.view(B, C_out, *grid, geometry.ndim)
    elif k is None:
        values, winners = values.squeeze(2), winners.squeeze(2)
    if return_indices:
        return values, winners
    return values


Algorithm = Literal["windows", "tiles"]

_ALGORITHMS = ("windows", "tiles")


def _settings(
    body: nn.Module,
    x: Tensor,
    extents: Tensor,
    plan: TilePlan,
    pad_value: float | None,
    device: torch.device,
    dropout: tuple[tuple[str, float], ...],
    kind: object,
) -> dict[str, object]:
    """
    One value per name in `_distributed.SETTINGS`, for the ranks to compare.
    """
    autocast = torch.is_autocast_enabled(device.type)
    return {
        "input shape": tuple(x.shape),
        "input dtype": x.dtype,
        "lengths": extents.tolist(),
        "geometry": plan.geometry,
        "kind of pool": kind,
        "tile size": plan.outputs_per_tile,
        "pad_value": pad_value,
        "parameters": signature(body.parameters()),
        "dropout": dropout,
        "grad mode": (torch.is_grad_enabled(), x.requires_grad),
        "autocast": torch.get_autocast_dtype(device.type) if autocast else None,
    }


def _check_k(k: int | None) -> int | None:
    """
    Validate `k` and return it as an int or None.
    """
    count = None if k is None else as_int(k)
    if k is not None and (count is None or count < 1):
        raise ValueError(f"k must be None or an int >= 1, got {k!r}.")
    return count


def _check_topk(geometry: Geometry, extents: Tensor, k: int | None) -> None:
    """
    Raise if a sample of `extents` (B, ndim) has fewer than `k` (None: 1) output positions.
    """
    for b, extent in enumerate(extents.tolist()):
        count = math.prod(geometry.num_outputs(extent))
        if count < (1 if k is None else k):
            raise ValueError(
                f"Sample {b} (extent {extent}) has {count} output positions, but k={k}. "
                f"Lower k, or drop or lengthen short samples."
            )


def _grid(output_size: int | Sequence[int], ndim: int) -> tuple[int, ...]:
    """
    Validate `output_size` and return it as one int per spatial dim.
    """
    one = as_int(output_size)
    if one is not None:
        sizes = [one] * ndim
    else:
        sizes = list(map(as_int, output_size)) if isinstance(output_size, Sequence) else []
    grid = tuple(g for g in sizes if g is not None and g >= 1)
    if len(sizes) != ndim or len(grid) != ndim:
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
    process_group: ProcessGroup | None = None,
) -> Tensor:
    """
    Reduce `body(x)` over all valid output positions in near-constant memory.

    Each tile is moved to the device, run through the body and reduced to
    small partials under non-reentrant `torch.utils.checkpoint`, so autograd
    keeps no tile activations; backward recomputes the tiles one at a time
    (about 2x forward compute). Device memory is one tile's activations plus
    a few (B, C_out) partials per tile, or (B, C_out, Q) for attention with Q queries.

    Backward runs the tiles again, so it raises if a parameter changed since the
    forward (e.g. an optimizer step, or `torch.func.functional_call`). NOT
    DETECTED, with wrong gradients: a buffer modified in place, a parameter
    modified through `.data`, a setting or hook of a layer changed (e.g. dropout's
    `p`), or the memory of `x` overwritten where autograd cannot see it (`.data`, or
    the NumPy array it was made from). A
    compiled body whose guards change in between (it mutates Python state)
    raises in backward. The limits of `cmpool.functional.max_pool`'s `body`,
    `strict` and `traced` apply too.

    Args:
        body: Valid body (see `max_pool`) mapping (B, C_in, *n) to
            (B, C_out, *m).
        x: Input of shape (B, C_in, *N) on any device; see
            `cmpool.functional.max_pool`.
        op: "sum", "mean" or "logsumexp" over each sample's valid output
            positions, per channel, or a `cmpool.AttentionPool(C_out)` (its
            parameters get gradients).
        geometry: As for `cmpool.functional.max_pool`.
        strict: As for `cmpool.functional.max_pool`.
        traced: As for `cmpool.functional.max_pool`.
        lengths: As for `cmpool.functional.max_pool`.
        pad_value: As for `cmpool.functional.max_pool`.
        tile_size: As for `cmpool.functional.max_pool`.
        compile_options: As for `cmpool.functional.max_pool`.
        process_group: As for `cmpool.functional.max_pool` with
            `algorithm="tiles"`; the op's parameters, too, must be equal on
            all ranks and have their gradients averaged.

    Returns:
        (B, C_out), or (B, C_out, Q) for an AttentionPool with `queries=Q`, on
        the compute device, in float32, or float64 if the body outputs float64
        (the partials never use reduced precision). Carries gradients to the
        parameters of the body and the op, and to `x`.

    Raises:
        ValueError: On a bad `op`, an AttentionPool whose channels differ from
            C_out, and as for `cmpool.functional.max_pool`.
        RuntimeError: If gradients are enabled and the body modifies in place a
            tensor that backward needs. PyTorch raises for this in backward.
    """
    # NOTE: evaluated in the traced part: a constant True under dynamo, False in eager.
    compiling = torch.compiler.is_compiling()
    return _reduce(
        body, x, op=op, geometry=geometry, strict=strict, traced=traced, lengths=lengths,
        pad_value=pad_value, tile_size=tile_size, compile_options=compile_options,
        process_group=process_group, compiling=compiling,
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
    process_group: ProcessGroup | None,
    compiling: bool,
) -> Tensor:
    group = resolve_group(process_group)
    scorer = op if isinstance(op, nn.Module) else None
    with agreement(group, body, x, scorer) as settings:
        check_op(op)
        geometry, device, extents, fill, graph, dropout = prepare(
            body, x, geometry, strict, traced, lengths, pad_value, scorer
        )
        warn_if_slow_copy(body, x, device)
        target = body if graph is None else graph  # see _max_pool
        ends = None if graph is None else extents.to(device)
        run = body_runner(target, compile_options, compiling)
        plan = tile_plan(geometry, x, tile_size)
        if group is not None:
            kind = op if isinstance(op, str) else (repr(op), signature(op.parameters()))
            settings.update(_settings(body, x, extents, plan, pad_value, device, dropout, kind))

    seed = draw_seed(device, group) if dropout else None
    tiles, idle = tile_share(plan, group)
    valid_outputs = valid_output_counts(geometry, extents, device)  # (B, ndim)
    counts = valid_outputs.prod(dim=1)
    if idle:  # no position of the tile it runs counts
        valid_outputs = torch.zeros_like(valid_outputs)
    staging = Staging(device)

    def partial(x: Tensor, tile: Tile, moved: Tensor | None = None) -> tuple[Tensor, ...]:
        y = run_tile(run, target, x, plan, tile, fill, ends, seed, staging, moved)
        invalid = beyond(tile.out_start, valid_outputs, y.shape[2:])  # (B, *outputs)
        return tile_partial(op, y.flatten(2), invalid.flatten(1))

    if torch.is_grad_enabled():
        # NOTE: no prefetch here: the checkpoint would save each prefetched
        # tile input for the backward, so memory would grow with the input.
        state = _State(target) if isinstance(op, str) else _State(target, op)
        checked = _tiles_to_check(run, plan, tiles, fill)
        partials = [
            _checkpoint_tile(partial, body, state, x, tile, i in checked)
            for i, tile in enumerate(tiles)
        ]
    else:
        partials = [partial(x, tile, moved) for tile, moved in prefetch(x, tiles, staging)]
    total = merge(op, partials)
    if group is not None:
        ranks = [gather(part, group).unbind(0) for part in total]  # per part, one per rank
        total = merge(op, list(zip(*ranks, strict=True)))
    return finish(op, total, counts)


################################################################################
# Checkpointed tiles
################################################################################


class _State:
    """
    The parameters and buffers of `modules` during a call's forward.

    Backward runs the tiles again, so gradients would be silently wrong if a
    parameter had changed. NOT DETECTED: buffers changed in place (the same
    values may just be written again, as DistributedDataParallel does) and
    writes through `.data`, which autograd does not see either.
    """

    def __init__(self, *modules: nn.Module) -> None:
        self.modules = modules
        self.before = self._now()

    def _now(self) -> list[tuple[str, Tensor, int]]:
        out = []
        for module in self.modules:
            for name, p in module.named_parameters():
                out.append((name, p, 0 if p.is_inference() else p._version))
            out += [(name, b, 0) for name, b in module.named_buffers()]
        return out

    # A context manager to run a tile again in. Not a generator: with `retain_graph`,
    # torch enters it once per backward.
    def __enter__(self) -> None:
        """
        Raise if a tensor was replaced, or a parameter modified.
        """
        for old, new in zip_longest(self.before, self._now()):
            if old is not None and new is not None and old[1] is new[1] and old[2] == new[2]:
                continue
            name = (old or new)[0]
            raise RuntimeError(
                f"A parameter or buffer of the body ({name!r}) changed between the forward and "
                f"backward passes. Backward runs the body again, so the gradients would be wrong. "
                f"Call backward before the optimizer step. torch.func.functional_call puts the "
                f"original parameters back when it returns; use MaxPool with "
                f"algorithm='windows' with it."
            )

    def __exit__(self, *error: object) -> None:
        pass


def _tiles_to_check(
    run: Callable[..., Tensor], plan: TilePlan, tiles: Sequence[Tile], fill: Fill | None
) -> set[int]:
    """
    Indices of the tiles to check for in-place writes. All tiles run the same
    operations, except that only some run the traced graph's masks, which copy
    their input: so the first tile with them and the first without.
    """
    first: dict[bool, int] = {}
    for i, tile in enumerate(tiles):
        first.setdefault(ends_inside(run, plan, tile, fill), i)
    return set(first.values())


def _checkpoint_tile(
    run: Callable[..., tuple[Tensor, ...]],
    body: nn.Module,
    state: _State,
    x: Tensor,
    tile: Tile,
    check: bool,
) -> tuple[Tensor, ...]:
    """
    `run(x, tile)` under activation checkpointing. Backward raises if `state`
    changed. With `check`, raise if the body modifies in place a tensor that
    backward needs.
    """

    # NOTE: bodies draw no random numbers (dropout masks depend only on the
    # call's seed), so the RNG state need not be replayed. Replaying it also fails
    # when compiling the body first touches the device inside the checkpoint.
    # NOTE: the check keeps the tile's activations until its forward ends.
    def contexts() -> tuple[Any, Any]:  # for the forward, and for running it again
        return _check_in_place(body) if check else nullcontext(), state

    return checkpoint(
        run, x, tile, use_reentrant=False, preserve_rng_state=False, context_fn=contexts
    )


@contextmanager
def _check_in_place(body: nn.Module) -> Generator[None, None, None]:
    """
    Raise if a tensor that autograd saves in this context is modified in it.

    Autograd raises for this in backward, but not under `torch.utils.checkpoint`,
    whose hooks replace the saved tensors, and gradients would be silently wrong.
    """
    # NOTE: only the innermost hooks run, so these must call the checkpoint's own.
    # torch has no public way to get those; its checkpoint uses this function too.
    hooks = _autograd._top_saved_tensors_default_hooks(True)
    assert hooks is not None
    pack, unpack = hooks
    saved: list[tuple[Tensor, int]] = []

    def record(t: Tensor) -> Any:
        saved.append((t, t._version))
        return pack(t)

    with torch.autograd.graph.saved_tensors_hooks(record, unpack):
        yield
    modified = any(t._version != version for t, version in saved)
    saved.clear()  # the hooks may live until backward, but the activations must not
    if modified:
        layers = [
            f"{f'body.{name}' if name else 'body'} ({type(m).__name__})"
            for name, m in body.named_modules()
            if getattr(m, "inplace", False)
        ]
        found = f" Layers with inplace=True: {', '.join(layers)}." if layers else ""
        raise RuntimeError(
            f"The body modifies in place a tensor that an earlier operation needs to compute "
            f"gradients, so they would be wrong (PyTorch raises for this too).{found} Use "
            f"inplace=False, or the out-of-place version of the operation. If you need no "
            f"gradients, call the pool under torch.no_grad()."
        )


################################################################################
# Search pass
################################################################################


def _search(
    run: Callable[..., Tensor],
    body: nn.Module,
    x: Tensor,
    plan: TilePlan,
    tiles: Sequence[Tile],
    valid_outputs: Tensor,
    fill: Fill | None,
    ends: Tensor | None,
    seed: Tensor | None,
    k: int,
    grid: tuple[int, ...] | None,
    device: torch.device,
    group: ProcessGroup | None,
) -> tuple[Tensor, Tensor]:
    """
    Run `body` tile by tile and return the winners per channel.

    `tiles` are the tiles of `plan` to run here. With a `group`, the winners
    are then those over the tiles of all its ranks.

    With grad enabled, each tile runs under non-reentrant checkpointing and
    returns only its candidates (whose values carry gradients), so autograd
    keeps no tile activations; backward runs each tile again. Otherwise tile
    inputs are prefetched and nothing is recorded.

    Returns:
        values (B, C_out, K) in the body's output dtype and output positions
        (B, C_out, K, ndim) int64, on `device`: the `k` winners best first
        (K = k), or with a `grid`, the winner of each grid bin in raster
        order (K = prod(grid)).
    """
    ndim = plan.geometry.ndim
    num_outputs = plan.num_outputs
    # Raster-order strides over the output grid, for tie-breaking across tiles.
    raster = tuple(math.prod(num_outputs[d + 1 :]) for d in range(ndim))
    bins = None if grid is None else _adaptive_bins(valid_outputs, grid)
    staging = Staging(device)

    def candidates(x: Tensor, tile: Tile, moved: Tensor | None = None) -> tuple[Tensor, Tensor]:
        y = run_tile(run, body, x, plan, tile, fill, ends, seed, staging, moved)
        if bins is not None:
            return _tile_bins(y, tile.out_start, bins, raster)
        invalid = beyond(tile.out_start, valid_outputs, y.shape[2:])  # (B, *outputs)
        return _tile_topk(y, tile.out_start, invalid, k, raster)

    def merge(best: tuple | None, found: tuple) -> tuple:
        if best is None:
            return found
        return _merge_topk(best, found, k) if bins is None else _merge_bin_winners(best, found)

    best: tuple | None = None
    if torch.is_grad_enabled():
        # NOTE: the merges run without grad, carrying each candidate's index in
        # `kept`; the winners' values are gathered from `kept` once at the end.
        # Autograd then keeps only the candidate values of each tile (as
        # `_reduce` keeps partials), not a merge graph per tile.
        # NOTE: no prefetch, as in `_reduce`.
        kept: list[Tensor] = []
        state = _State(body)
        offset = 0
        checked = _tiles_to_check(run, plan, tiles, fill)
        for i, tile in enumerate(tiles):
            values, flat = _checkpoint_tile(candidates, body, state, x, tile, i in checked)
            source = offset + torch.arange(values.shape[2], device=device).expand_as(flat)
            offset += values.shape[2]
            kept.append(values)
            best = merge(best, (values.detach(), flat, source))
        assert best is not None
        values = torch.cat(kept, dim=2).gather(2, best[2])
    else:
        for tile, moved in prefetch(x, tiles, staging):
            best = merge(best, candidates(x, tile, moved))
        assert best is not None
        values = best[0]
    flat = best[1]
    if group is not None:
        # Every position belongs to one tile, so the order by value and position is
        # total and the winners do not depend on how the tiles are split.
        if bins is None:  # few tiles can hold fewer than k positions
            missing = k - values.shape[2]
            values = pad(values, (0, missing), value=-math.inf)
            flat = pad(flat, (0, missing), value=_INVALID)
        ranks, flats = gather(values, group), gather(flat, group)  # (T, B, C_out, K)
        K = values.shape[2]
        best = None
        for r in range(ranks.shape[0]):
            source = (r * K + torch.arange(K, device=device)).expand_as(flat)
            best = merge(best, (ranks[r].detach(), flats[r], source))
        assert best is not None
        values = torch.cat(ranks.unbind(0), dim=2).gather(2, best[2])
        flat = best[1]
    return values, torch.stack(_unravel(flat, num_outputs), dim=-1)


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


def _check_floating(y: Tensor) -> None:
    if not y.is_floating_point():
        raise ValueError(
            f"Max pooling needs a body with floating-point output, but it outputs {y.dtype}. "
            f"Convert it at the end of the body, e.g. with `h.float()`."
        )


def _first_max(values: Tensor, valid: Tensor, dim: int) -> tuple[Tensor, Tensor, Tensor]:
    """
    Max over `dim` among valid positions; ties go to the first one.

    A valid -inf beats every invalid position, and a NaN wins as in `torch.max`.
    The max carries the gradient of the chosen position only.

    Args:
        values: Any shape.
        valid: Bool, broadcastable to `values`.
        dim: Dim to reduce.

    Returns:
        (max, index of the first valid position holding it, any valid
        position), `dim` removed. Without valid positions: -inf at index 0.
    """
    masked = values.masked_fill(~valid, -math.inf)
    best = masked.detach().amax(dim=dim, keepdim=True)
    hit = valid & ((masked == best) | (masked.isnan() & best.isnan()))
    index = hit.to(torch.uint8).argmax(dim=dim)  # argmax returns the first maximum
    # NOTE: gather rather than amax for the value, so that a gradient reaches
    # only the chosen position (amax splits it among ties).
    return masked.gather(dim, index.unsqueeze(dim)).squeeze(dim), index, hit.any(dim=dim)


def _tile_topk(
    y: Tensor, out_start: Sequence[int], invalid: Tensor, k: int, raster: Sequence[int]
) -> tuple[Tensor, Tensor]:
    """
    One tile's top-k per (b, c) as (values, flat positions), sorted best first.

    Ties go to the earliest position in global raster order. Each value
    carries the gradient of its own position only.

    Args:
        y: (B, C_out, *per_tile) body output of the tile.
        out_start: Global output position of the tile's first element.
        invalid: (B, *per_tile) bool, True at positions to leave out.
        k: Number of winners to keep.
        raster: Raster-order strides over the global output grid, ndim ints.
    """
    _check_floating(y)
    per_tile = tuple(y.shape[2:])
    # NOTE: within a tile, local raster order agrees with global raster
    # order, so the first maximum and a stable sort break ties correctly.
    # Across tiles it does not in N-d, so the merge compares positions
    # explicitly. Invalid positions rank below every valid one, even a valid
    # -inf (see `_first_max` and `_INVALID`).
    # NOTE: torch.topk does not promise which tied elements it returns or
    # their order, hence the full stable sort for k > 1. It costs more than
    # topk on large tiles; if profiling shows it matters, add an opt-in flag
    # for native topk with ties broken arbitrarily.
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
        # NOTE: copies, not views, which would keep the whole sorted tile alive.
        values, local = values[..., :k].clone(), local[..., :k].clone()  # (B, C_out, k')
        local = order.expand_as(y).gather(2, local)
    coords = _unravel(local, per_tile)  # ndim of (B, C_out, k')
    flat = sum((c + s) * r for c, s, r in zip(coords, out_start, raster, strict=True))
    assert isinstance(flat, Tensor)  # (B, C_out, k')
    flat = flat + invalid.expand(*y.shape[:2], -1).gather(2, local) * _INVALID
    return values, flat


def _merge_topk(best: tuple[Tensor, ...], candidates: tuple[Tensor, ...], k: int) -> tuple:
    """
    Merge two (values, flat positions, *more) top-k lists into the top `k`.

    Ties go to the earlier position. Further tensors of the same shape (B,
    C_out, k') follow their candidates.
    """
    merged = [torch.cat([a, b], dim=2) for a, b in zip(best, candidates, strict=True)]
    # Order candidates by position, then stably by value: ties keep the earliest.
    order = merged[1].argsort(dim=2)
    merged = [t.gather(2, order) for t in merged]
    order = merged[0].argsort(dim=2, descending=True, stable=True)[..., :k]
    return tuple(t.gather(2, order) for t in merged)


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


def _tile_bins(
    y: Tensor,
    out_start: tuple[int, ...],
    bins: list[tuple[Tensor, Tensor]],
    raster: Sequence[int],
) -> tuple[Tensor, Tensor]:
    """
    One tile's winner per adaptive grid bin as (values, flat positions).

    Ties go to the earliest position in global raster order. Each value
    carries the gradient of its own position only.

    Args:
        y: (B, C_out, *per_tile) body output of the tile.
        out_start: Global output position of the tile's first element.
        bins: Per dim, (start, stop) of shape (B, G_d); see `_adaptive_bins`.
        raster: Raster-order strides over the global output grid, ndim ints.

    Returns:
        (values, flat positions), each (B, C_out, prod(grid)) in raster order
        over the grid. A bin this tile misses holds -inf at a position offset
        by `_INVALID`.
    """
    _check_floating(y)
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
    return values, flat


def _merge_bin_winners(best: tuple[Tensor, ...], candidates: tuple[Tensor, ...]) -> tuple:
    """
    Per grid bin, the better of two (values, flat positions, *more) winners.

    Ties go to the earlier position. Further tensors of the same shape follow
    their winners.
    """
    values, flat = candidates[:2]
    # A NaN beats every number, as in `_first_max`; equal values (NaN too) go by position.
    nan, best_nan = values.isnan(), best[0].isnan()
    tied = (values == best[0]) | (nan & best_nan)
    better = (values > best[0]) | (nan & ~best_nan) | (tied & (flat < best[1]))
    return tuple(torch.where(better, c, b) for b, c in zip(best, candidates, strict=True))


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
    seed: Tensor | None,
    device: torch.device,
) -> Tensor:
    """
    Run `body` with grad on each winner's input window and return its value.

    Args:
        winners: (B, C_out, k, ndim) output positions on `device`.
        ends, seed: As for `run_tile`.

    Returns:
        (B, C_out, k) values on `device`.

    Every winner gets its own window, so the body always sees B * C_out * k
    windows of one size (one fixed shape for compile). A window is the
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
    # NOTE: torch cannot index uint16, uint32 and uint64 on the GPU, but the same bits as signed.
    dtype = x.dtype
    if dtype in SIGNED:  # only then: `view` to a dtype drops the gradient
        x = x.view(SIGNED[dtype])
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
    if dtype in SIGNED:
        windows = windows.view(dtype)
    windows = Staging(device).move(windows.contiguous())  # one layout for compile
    # An unpadded window of a valid output lies inside its sample (unless padded to min_size).
    if fill is not None and (geometry.padded or fill.padded):
        limits = fill.limits.view(B, 1, 1, ndim).expand(B, C_out, K, ndim).reshape(U, ndim)
        windows = fill_beyond(windows, starts, limits, size, fill.value)
    if ends is not None:
        ends = ends.view(B, 1, 1, ndim).expand(B, C_out, K, ndim).reshape(U, ndim) - starts

    masks = None
    if seed is not None:  # the masks of the search pass
        masks = Masks(seed, batch.to(device), starts)
    slices = None if ends is None else starts
    y = run_body(
        run, body, windows, geometry, ends, masks, slices
    )  # (U, C_out, *outputs per window)
    # Window (b, c, j) contributes channel c at the winner's place in the window.
    channel = torch.arange(C_out, device=device).view(1, C_out, 1).expand(B, C_out, K)
    place = (winners - first).reshape(U, ndim)
    return y[(torch.arange(U, device=device), channel.reshape(U), *place.unbind(-1))].view(
        B, C_out, K
    )
