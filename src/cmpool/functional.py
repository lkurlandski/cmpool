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
import types
import weakref
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Sequence
from typing import Any
from typing import Literal
from typing import NamedTuple
from typing import overload

import torch
from torch import Tensor
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from cmpool._analysis import analyze
from cmpool._analysis import refresh
from cmpool._geometry import Geometry
from cmpool._geometry import Tile
from cmpool._geometry import TilePlan
from cmpool._reductions import ReduceOp
from cmpool._reductions import check_op
from cmpool._reductions import finish
from cmpool._reductions import merge
from cmpool._reductions import tile_partial
from cmpool._reference import normalize_lengths
from cmpool._validation import probe

__all__ = [
    "max_pool",
    "reduce",
]

# Default tile side in input elements, by number of spatial dims (D27, D56): the
# fastest tile in the M8a sweep for each number of dims.
_DEFAULT_TILE_SIDE = {1: 2**19, 2: 2048, 3: 352}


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
    device: torch.device | str | None = None,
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
    device: torch.device | str | None = None,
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
    device: torch.device | str | None = None,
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
    device: torch.device | str | None = None,
    compile_options: dict[str, Any] | bool | None = None,
    return_indices: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """
    Global, top-k or adaptive-grid max pooling over `body(x)` in constant memory.

    Matches the reference semantics (design.md section 2): each sample is pooled
    over its own valid extent (input past its end, even NaN or inf, changes
    neither values nor gradients), a NaN beats every number as in `torch.max`,
    and ties (NaNs included) go to the earliest position in raster order.

    Args:
        body: Valid body (body-validation.md) mapping (B, C_in, *n) to
            (B, C_out, *m). Must be in a state where BatchNorm and Dropout are
            in eval mode.
        x: Input of shape (B, C_in, *N) on any device (CPU, pinned and
            memory-mapped tensors included). Tiles and winner windows are
            moved to the compute device; `x` itself is never copied whole.
        geometry: Receptive field and stride of `body`. None infers them by
            static analysis (body-validation.md); if given, they must match the
            inferred ones. The analysis runs once per body and is cached.
        strict: If True, the body must be proven valid by static analysis. If
            False, operations the analysis cannot follow are allowed with a
            warning (known-invalid ones are still rejected); `geometry` is then
            required, and empirical probes check the body on the first input
            at least as large as the receptive field (cached per body, geometry,
            dtype and device).
        traced: Run the body as its traced graph (torch.fx) instead of calling
            it. Required for bodies that pad (conv padding, ceil_mode pools,
            constant pads): the graph applies the padding at each sample's real
            end. Not needed for unpadded bodies; cannot be combined with
            `strict=False`. The graph is a snapshot, as with `torch.jit.trace`.
            cmpool raises on train/eval branches, attribute writes during
            tracing and hooks on the body module, and traces again when a
            submodule, parameter or `forward` is replaced. ROUGH EDGES (not
            detected; body-validation.md section 6):
            1. A Python setting `forward` branches on, changed after the pool
               was made, is ignored: the traced branch keeps running. Make a
               new pool (`cmpool.verify` catches it on its inputs).
            2. Python side effects in `forward` (print, logging, counters) run
               only while tracing, not on each call.
            3. A padded max pool window holding only padding (dilation) gives
               -inf, as torch does.
            4. Pools and constant pads can make outputs tie exactly; float
               noise can then pick a different winner of equal value than
               running the body on the whole input.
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
        device: Compute device. Defaults to the device of the body's
            parameters, else that of `x`.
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
            compiled versions.
        return_indices: Also return the winners' output positions.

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
        body, x, geometry, strict, traced, k, output_size, lengths, pad_value, tile_size, device,
        compile_options, compiling, return_indices,
    )  # fmt: skip


@torch.compiler.disable
def _max_pool(
    body: nn.Module,
    x: Tensor,
    geometry: Geometry | None,
    strict: bool,
    traced: bool,
    k: int | None,
    output_size: int | Sequence[int] | None,
    lengths: Tensor | None,
    pad_value: float | None,
    tile_size: int | Sequence[int] | None,
    device: torch.device | str | None,
    compile_options: dict[str, Any] | bool | None,
    compiling: bool,
    return_indices: bool,
) -> Tensor | tuple[Tensor, Tensor]:
    if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k < 1):
        raise ValueError(f"k must be None or an int >= 1, got {k!r}.")
    if k is not None and output_size is not None:
        raise ValueError("Pass k or output_size, not both: top-k per grid bin is not supported.")
    geometry, device, extents, fill, graph = _prepare(
        body, x, geometry, strict, traced, lengths, pad_value, device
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
    run = _body_runner(target, compile_options, compiling)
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


def _call(body: nn.Module, x: Tensor, ends: Tensor | None = None) -> Tensor:
    return body(x) if ends is None else body(x, ends)


# body -> options key -> compiled copy of _call. Weak keys: an entry dies with its body.
_COMPILED_CALLS: weakref.WeakKeyDictionary[nn.Module, dict[str, Callable]] = (
    weakref.WeakKeyDictionary()
)


def _body_runner(
    body: nn.Module, compile_options: dict[str, Any] | bool | None, compiling: bool
) -> Callable[..., Tensor]:
    """
    Function that runs a body, compiled or not.

    Each body gets its own copy of `_call` (a fresh code object) per set of
    options, compiled with the body as an argument. dynamo caps compiled
    versions per code object (`recompile_limit`), so a shared function would
    make all pools in a process share one budget (D43). Nothing is stored on the
    body, so state_dict and deepcopy stay clean. The body sees one tile shape
    and one recompute shape per batch size, so it compiles a bounded number of
    times whatever the input sizes.
    """
    if compile_options is True:
        raise TypeError("compile_options must be None, False or a dict of torch.compile options.")
    if compile_options is False or (compile_options is None and not compiling):
        return _call
    options = compile_options or {}
    key = repr(sorted(options.items()))
    compiled = _COMPILED_CALLS.setdefault(body, {})
    if key not in compiled:
        fresh = types.FunctionType(_call.__code__.replace(), _call.__globals__, _call.__name__)
        compiled[key] = torch.compile(fresh, **options)
    return compiled[key]


def _beyond(starts: Tensor | Sequence[int], limits: Tensor, shape: Sequence[int]) -> Tensor:
    """
    Mask of a box of positions that lie at or beyond a per-row limit in any dim.

    Args:
        starts: (U, ndim) global position of each box's first element, or one
            position (ndim ints) shared by all rows.
        limits: (U, ndim) exclusive limit per row and dim.
        shape: Box shape, ndim entries.

    Returns:
        (U, *shape) bool, True where some coordinate is >= its limit.
    """
    U, ndim = limits.shape
    out = torch.zeros((U, *shape), dtype=torch.bool, device=limits.device)
    for d in range(ndim):
        start = starts[:, d : d + 1] if isinstance(starts, Tensor) else starts[d]
        pos = start + torch.arange(shape[d], device=limits.device)  # (U, n_d) or (n_d,)
        view = [U] + [1] * ndim
        view[1 + d] = shape[d]
        out = out | (pos >= limits[:, d : d + 1]).view(view)
    return out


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
    device: torch.device | str | None = None,
    compile_options: dict[str, Any] | bool | None = None,
) -> Tensor:
    """
    Reduce `body(x)` over all valid output positions in near-constant memory.

    Each tile is moved to the device, run through the body and reduced to
    small partials under non-reentrant `torch.utils.checkpoint`, so autograd
    keeps no tile activations; backward recomputes the tiles one at a time
    (about 2x forward compute). Device memory is one tile's activations plus
    a few (B, C_out) partials per tile.

    Args:
        body: Valid body (body-validation.md) mapping (B, C_in, *n) to
            (B, C_out, *m), with BatchNorm and Dropout in eval mode.
        x: Input of shape (B, C_in, *N) on any device; see
            `cmpool.functional.max_pool`.
        op: "sum", "mean" or "logsumexp" over each sample's valid output
            positions, per channel, or a `cmpool.AttentionPool(C_out)` (its
            query gets gradients).
        geometry, strict, traced, lengths, pad_value, tile_size, device,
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
        body, x, op, geometry, strict, traced, lengths, pad_value, tile_size, device,
        compile_options, compiling,
    )  # fmt: skip


@torch.compiler.disable
def _reduce(
    body: nn.Module,
    x: Tensor,
    op: ReduceOp,
    geometry: Geometry | None,
    strict: bool,
    traced: bool,
    lengths: Tensor | None,
    pad_value: float | None,
    tile_size: int | Sequence[int] | None,
    device: torch.device | str | None,
    compile_options: dict[str, Any] | bool | None,
    compiling: bool,
) -> Tensor:
    check_op(op)
    geometry, device, extents, fill, graph = _prepare(
        body, x, geometry, strict, traced, lengths, pad_value, device
    )
    target = body if graph is None else graph  # see _max_pool
    ends = None if graph is None else extents.to(device)
    run = _body_runner(target, compile_options, compiling)
    plan = _tile_plan(geometry, x, tile_size)
    valid_outputs = _valid_outputs(geometry, extents, device)  # (B, ndim)

    def partial(x: Tensor, tile: Tile, moved: Tensor | None = None) -> tuple[Tensor, ...]:
        y = _run_tile(run, target, x, plan, tile, fill, ends, device, moved)
        invalid = _beyond(tile.out_start, valid_outputs, y.shape[2:])  # (B, *outputs)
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
        partials = [partial(x, tile, moved) for tile, moved in _prefetch(x, plan, device)]
    return finish(op, merge(op, partials), valid_outputs.prod(dim=1))


################################################################################
# Setup and tiling (shared by max pooling and dense reductions)
################################################################################


def _prepare(
    body: nn.Module,
    x: Tensor,
    geometry: Geometry | None,
    strict: bool,
    traced: bool,
    lengths: Tensor | None,
    pad_value: float | None,
    device: torch.device | str | None,
) -> tuple[Geometry, torch.device, Tensor, _Fill | None, nn.Module | None]:
    """
    Validate the arguments common to all pools and resolve them.

    Returns:
        geometry: The body's (inferred or checked) geometry.
        device: The compute device.
        extents: (B, ndim) int64 CPU valid extent per sample, padded up to
            `geometry.min_size` for short samples when `pad_value` is given.
        fill: A `_Fill` when some sample is shorter than `x` or padded,
            else None.
        graph: With `traced`, the traced graph to run in place of the body
            (`Analysis.graph`, called as graph(x, ends)); else None.
    """
    if x.dim() < 3 or (geometry is not None and x.dim() != geometry.ndim + 2):
        dims = "at least 1" if geometry is None else f"{geometry.ndim}"
        raise ValueError(
            f"Expected input of shape (B, C_in, *spatial) with {dims} spatial dims, got "
            f"{tuple(x.shape)}."
        )
    ndim = x.dim() - 2
    if traced:  # the body may have changed since the cached analysis: refresh, then compare
        analysis = refresh(body, analyze(body, ndim=ndim, strict=strict, traced=True))
        if geometry is not None and analysis.geometry != geometry:
            raise ValueError(
                f"The body changed since its pool was made: its geometry is now "
                f"{analysis.geometry}, not {geometry}. Make a new pool for the new body."
            )
    else:
        analysis = analyze(body, ndim=ndim, geometry=geometry, strict=strict)
    geometry = analysis.geometry
    for path, module in analysis.mode_sensitive:
        if module.training:
            raise ValueError(
                f"{path} ({type(module).__name__}) is in train mode, which makes outputs "
                f"depend on the batch or on randomness, so tiles would disagree with the "
                f"full input. Call .eval() on it (frozen BatchNorm is fine), or remove it."
            )
    if device is None:
        param = next(body.parameters(), None)
        device = x.device if param is None else param.device
    device = torch.device(device)
    if not analysis.proven:
        probe(body, geometry, x, device=device)

    extents = normalize_lengths(lengths, x)  # (B, ndim) int64 on CPU
    min_size = torch.tensor(geometry.min_size, dtype=torch.int64)
    short = extents < min_size
    if pad_value is None and bool(short.any()):
        b = int(short.any(dim=1).nonzero()[0, 0])
        raise ValueError(
            f"Sample {b} (extent {extents[b].tolist()}) is shorter than "
            f"{list(geometry.min_size)}, the shortest input with an output position. Pass "
            f"pad_value to pad short samples."
        )
    fill = None
    padded = pad_value is not None and bool(short.any())
    if padded or bool((extents < torch.tensor(x.shape[2:])).any()):
        lowest = tuple(extents.min(dim=0).values.tolist())
        fill = _Fill(extents.to(device), lowest, 0.0 if pad_value is None else pad_value, padded)
    if padded:
        extents = torch.maximum(extents, min_size)
    return geometry, device, extents, fill, (analysis.graph if traced else None)


class _Fill(NamedTuple):
    """
    Input beyond each sample's true extent reads as `value`.

    Short samples padded up to min_size (`padded`) read pad_value there. Past
    the end of other samples, the input feeds no valid output, so its values
    never matter; but it is junk that may be NaN or inf, and 0 * inf in the
    backward of a layer that reads it gives NaN gradients. So it reads as
    `value` whenever gradients flow; without them it is left alone (cheaper).
    """

    limits: Tensor  # (B, ndim) true extents on the compute device
    lowest: tuple[int, ...]  # smallest true extent per dim
    value: float  # pad_value, else 0
    padded: bool  # some sample is padded up to min_size

    def needed(self) -> bool:
        return self.padded or torch.is_grad_enabled()

    def reaches(self, start: Sequence[int], extent: Sequence[int]) -> bool:
        """
        Whether a box at `start` of size `extent` reaches past some sample's end.
        """
        return any(a + e > m for a, e, m in zip(start, extent, self.lowest, strict=True))


def _tile_plan(geometry: Geometry, x: Tensor, tile_size: int | Sequence[int] | None) -> TilePlan:
    # Padded short samples may read past the end of `x` (when all of x is too short).
    spatial = tuple(x.shape[2:])
    input_size = tuple(max(n, m) for n, m in zip(spatial, geometry.min_size, strict=True))
    return TilePlan(geometry, input_size, _tile_size(geometry, tile_size))


def _tile_size(geometry: Geometry, tile_size: int | Sequence[int] | None) -> int | Sequence[int]:
    """
    The tile size to use: `tile_size`, or the default if None.
    """
    if tile_size is not None:
        return tile_size
    side = _DEFAULT_TILE_SIDE.get(geometry.ndim, _DEFAULT_TILE_SIDE[3])
    # At least 4 halos per dim, so overlapping inputs stay a modest share of the tile.
    one = geometry.input_extent((1,) * geometry.ndim)
    return tuple(
        max(side, 4 * (r - s), e)
        for r, s, e in zip(geometry.receptive_field, geometry.stride, one, strict=True)
    )


def _valid_outputs(geometry: Geometry, extents: Tensor, device: torch.device) -> Tensor:
    """
    (B, ndim) int64 number of valid output positions per sample and dim, on `device`.
    """
    counts = [geometry.num_outputs(e) for e in extents.tolist()]
    return torch.tensor(counts, dtype=torch.int64).to(device)


def _run_tile(
    run: Callable[..., Tensor],
    body: nn.Module,
    x: Tensor,
    plan: TilePlan,
    tile: Tile,
    fill: _Fill | None,
    ends: Tensor | None,
    device: torch.device,
    moved: Tensor | None = None,
) -> Tensor:
    """
    Move a tile's input to `device` and run the body on it.

    A compiled body gets every tile padded to the full tile shape. An eager body
    gets a last tile (per dim) cut to the outputs it holds. A padded body also
    computes outputs next to the slice's edges; they are cropped off.

    Args:
        ends: (B, ndim) end of each sample on `device` for the traced graph, or
            None to call the body as usual.
        moved: The tile's input already on `device` (from `_prefetch`), or None.

    Returns:
        (B, C_out, *outputs) body output: `plan.outputs_per_tile` for a full
        tile, `tile.out_stop - tile.out_start` for a cut one.
    """
    # NOTE: a compiled body always sees the full tile shape, even for an input
    # smaller than one tile, so the input size never changes a compiled shape
    # (D43). An eager body has no such constraint, and padding wastes up to a
    # tile per dim (D53).
    per_tile = plan.outputs_per_tile
    if run is _call:
        per_tile = tuple(b - a for a, b in zip(tile.out_start, tile.out_stop, strict=True))
    tile_extent = plan.geometry.input_extent(per_tile)
    stop = _tile_stop(x, tile)
    xt = _to_device(_tile_input(x, tile), device) if moved is None else moved
    pad = []
    for a, b, e in zip(reversed(tile.in_start), reversed(stop), reversed(tile_extent), strict=True):
        pad += [0, e - (b - a)]
    xt = F.pad(xt, pad)
    if fill is not None and fill.needed() and fill.reaches(tile.in_start, tile_extent):
        xt = xt.masked_fill(
            _beyond(tile.in_start, fill.limits, tile_extent).unsqueeze(1), fill.value
        )
    if ends is not None:
        ends = _relative(ends, tile.in_start)
    y = _run_body(run, body, xt, plan.geometry, ends)
    if any(tile.out_offset) or tuple(y.shape[2:]) != per_tile:
        crop = (slice(o, o + n) for o, n in zip(tile.out_offset, per_tile, strict=True))
        y = y[(slice(None), slice(None), *crop)]
    return y


def _relative(ends: Tensor, start: Sequence[int]) -> Tensor:
    """
    Sample ends relative to a slice start (python ints: no host-to-device copy).
    """
    return torch.stack([ends[:, d] - a for d, a in enumerate(start)], dim=1)


def _tile_stop(x: Tensor, tile: Tile) -> tuple[int, ...]:
    # A slice can start past the end of x (outputs that read only padding).
    return tuple(
        max(a, min(b, n)) for a, b, n in zip(tile.in_start, tile.in_stop, x.shape[2:], strict=True)
    )


def _tile_input(x: Tensor, tile: Tile) -> Tensor:
    """
    The part of `x` a tile reads (cut at the end of `x`), as a view.
    """
    return x[(slice(None), slice(None), *map(slice, tile.in_start, _tile_stop(x, tile)))]


def _prefetch(
    x: Tensor, plan: TilePlan, device: torch.device
) -> Iterator[tuple[Tile, Tensor | None]]:
    """
    Yield each tile of `plan` with its input already on `device`, or with None
    when `x` is not on the host or `device` is not a CUDA device.

    The next tile's input is copied on a side stream while the caller runs the
    current tile. Only for code that does not record autograd history.
    """
    if device.type != "cuda" or x.device.type != "cpu":
        for tile in plan:
            yield tile, None
        return
    compute = torch.cuda.current_stream(device)
    side = torch.cuda.Stream(device)

    def start(tile: Tile) -> Tensor:
        with torch.cuda.stream(side):
            return _to_device(_tile_input(x, tile), device)

    tiles = list(plan)
    pending = start(tiles[0])
    for i, tile in enumerate(tiles):
        compute.wait_stream(side)  # the copy of tile i, enqueued before that of i + 1
        moved = pending
        moved.record_stream(compute)  # its memory comes from the side stream's pool
        if i + 1 < len(tiles):
            pending = start(tiles[i + 1])
        yield tile, moved


def _to_device(x: Tensor, device: torch.device) -> Tensor:
    """
    Copy `x` to `device` without blocking the host where possible.

    A copy from host memory to a CUDA device is asynchronous only from pinned,
    contiguous memory, so other host tensors (slices of pinned input, pageable
    or memory-mapped input) are first staged in a pinned buffer. The buffer
    comes from torch's caching host allocator, which reuses it only after the
    copy has finished.
    """
    to_cuda = device.type == "cuda" and x.device.type == "cpu"
    if to_cuda and not (x.is_contiguous() and x.is_pinned()):
        x = torch.empty(x.shape, dtype=x.dtype, pin_memory=True).copy_(x)
    return x.to(device, non_blocking=True)


def _run_body(
    run: Callable[..., Tensor],
    body: nn.Module,
    xt: Tensor,
    geometry: Geometry,
    ends: Tensor | None = None,
) -> Tensor:
    """
    Run the body on an input slice `xt` on the compute device and check the
    output shape against the geometry.

    Returns:
        (B, C_out, *geometry.num_outputs(xt's spatial size)) body output.
    """
    y = run(body, xt, ends)
    want = geometry.num_outputs(tuple(xt.shape[2:]))
    if y.dim() != geometry.ndim + 2 or y.shape[0] != xt.shape[0] or tuple(y.shape[2:]) != want:
        raise ValueError(
            f"body mapped an input of shape {tuple(xt.shape)} to {tuple(y.shape)}, but "
            f"{geometry} predicts (B, C_out, *{list(want)}). Check the geometry, and that the "
            f"body keeps the batch dim."
        )
    return y


################################################################################
# Search pass
################################################################################


def _search(
    run: Callable[..., Tensor],
    body: nn.Module,
    x: Tensor,
    geometry: Geometry,
    extents: Tensor,
    fill: _Fill | None,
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
    plan = _tile_plan(geometry, x, tile_size)
    num_outputs = plan.num_outputs
    valid_outputs = _valid_outputs(geometry, extents, device)
    # Raster-order strides over the output grid, for tie-breaking across tiles.
    raster = tuple(math.prod(num_outputs[d + 1 :]) for d in range(ndim))
    bins = None if grid is None else _adaptive_bins(valid_outputs, grid)

    best: tuple[Tensor, Tensor] | None = None
    for tile, moved in _prefetch(x, plan, device):
        y = _run_tile(run, body, x, plan, tile, fill, ends, device, moved)
        if bins is None:
            invalid = _beyond(tile.out_start, valid_outputs, y.shape[2:])  # (B, *outputs)
            best = _merge_topk(best, y, tile.out_start, invalid, k, raster)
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


def _merge_topk(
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
    values = y  # (B, C_out, *t_<d, t_d, *G_>d)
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
        values = torch.where(member, values.unsqueeze(2 + d), -math.inf)  # G_d copies
        values, arg, _ = _first_max(values, member, dim=3 + d)  # (B, C_out, *t_<d, G_d, *G_>d)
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
    fill: _Fill | None,
    ends: Tensor | None,
    device: torch.device,
) -> Tensor:
    """
    Run `body` with grad on each winner's input window and return its value.

    Args:
        winners: (B, C_out, k, ndim) output positions on `device`.
        ends: As for `_run_tile`.

    Returns:
        (B, C_out, k) values on `device`.

    Every winner gets its own window, so the body always sees B * C_out * k
    windows of one size (one fixed shape for compile, D31). A window is the
    slice for its one output (`Geometry.input_slice`): unpadded, exactly the
    receptive field; padded, it starts on the stride grid and also covers
    outputs next to the winner.
    """
    B, C_out, K, ndim = winners.shape
    U = B * C_out * K
    spatial = x.shape[2:]
    size = geometry.input_extent((1,) * ndim)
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
    windows = _to_device(windows.contiguous(), device)  # one layout for compile
    # An unpadded window of a valid output lies inside its sample (unless padded to min_size).
    if fill is not None and fill.needed() and (geometry.padded or fill.padded):
        limits = fill.limits.view(B, 1, 1, ndim).expand(B, C_out, K, ndim).reshape(U, ndim)
        windows = windows.masked_fill(_beyond(starts, limits, size).unsqueeze(1), fill.value)
    if ends is not None:
        ends = ends.view(B, 1, 1, ndim).expand(B, C_out, K, ndim).reshape(U, ndim) - starts

    y = _run_body(run, body, windows, geometry, ends)  # (U, C_out, *outputs per window)
    # Window (b, c, j) contributes channel c at the winner's place in the window.
    channel = torch.arange(C_out, device=device).view(1, C_out, 1).expand(B, C_out, K)
    place = (winners - first).reshape(U, ndim)
    return y[(torch.arange(U, device=device), channel.reshape(U), *place.unbind(-1))].view(
        B, C_out, K
    )
