"""
The runtime shared by every pool: argument setup, tiles, host-to-device
transfer and running the body (compiled or not).

`cmpool.functional` (max pooling and dense reductions) and streams use it. The
geometry of tiles is in `_geometry` (torch-free); this module runs them.
"""

from __future__ import annotations

import itertools
import types
import weakref
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Sequence
from typing import Any
from typing import NamedTuple

import torch
from torch import Tensor
from torch import nn
from torch.nn import functional as F

from cmpool._analysis import analyze
from cmpool._analysis import refresh
from cmpool._geometry import Geometry
from cmpool._geometry import Tile
from cmpool._geometry import TilePlan
from cmpool._geometry import input_extent
from cmpool._reference import normalize_lengths
from cmpool._validation import probe

__all__ = [
    "Fill",
    "Staging",
    "beyond",
    "body_runner",
    "call_body",
    "compute_device",
    "prefetch",
    "prepare",
    "resolve_tile_size",
    "run_body",
    "run_tile",
    "tile_plan",
    "valid_output_counts",
]

# Default tile side in input elements, by number of spatial dims: the smallest
# tile within 1.2x of the fastest in a tile-size sweep on the benchmark bodies,
# for max and mean.
_DEFAULT_TILE_SIDE = {1: 2**20, 2: 2048, 3: 384}


################################################################################
# Setup
################################################################################


def prepare(
    body: nn.Module,
    x: Tensor,
    geometry: Geometry | None,
    strict: bool,
    traced: bool,
    lengths: Tensor | None,
    pad_value: float | None,
) -> tuple[Geometry, torch.device, Tensor, Fill | None, nn.Module | None]:
    """
    Validate the arguments common to all pools and resolve them.

    Returns:
        geometry: The body's (inferred or checked) geometry.
        device: The compute device (`compute_device`).
        extents: (B, ndim) int64 CPU valid extent per sample, padded up to
            `geometry.min_size` for short samples when `pad_value` is given.
        fill: A `Fill` when some sample is shorter than `x` or padded,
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
    device = compute_device(body, x)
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
        fill = Fill(extents.to(device), lowest, 0.0 if pad_value is None else pad_value, padded)
    if padded:
        extents = torch.maximum(extents, min_size)
    return geometry, device, extents, fill, (analysis.graph if traced else None)


def compute_device(body: nn.Module, x: Tensor) -> torch.device:
    """
    The device a pool runs `body` on: that of its first parameter or buffer,
    else that of `x` (a body without tensors).
    """
    tensor = next(itertools.chain(body.parameters(), body.buffers()), None)
    return x.device if tensor is None else tensor.device


class Fill(NamedTuple):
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


def tile_plan(geometry: Geometry, x: Tensor, tile_size: int | Sequence[int] | None) -> TilePlan:
    # Padded short samples may read past the end of `x` (when all of x is too short).
    spatial = tuple(x.shape[2:])
    input_size = tuple(max(n, m) for n, m in zip(spatial, geometry.min_size, strict=True))
    return TilePlan(geometry, input_size, resolve_tile_size(geometry, tile_size))


def resolve_tile_size(
    geometry: Geometry, tile_size: int | Sequence[int] | None
) -> int | Sequence[int]:
    """
    The tile size to use: `tile_size`, or the default if None.
    """
    if tile_size is not None:
        return tile_size
    side = _DEFAULT_TILE_SIDE.get(geometry.ndim, _DEFAULT_TILE_SIDE[3])
    # At least 4 halos per dim, so overlapping inputs stay a modest share of the tile.
    one = input_extent(geometry, (1,) * geometry.ndim)
    return tuple(
        max(side, 4 * (r - s), e)
        for r, s, e in zip(geometry.receptive_field, geometry.stride, one, strict=True)
    )


def valid_output_counts(geometry: Geometry, extents: Tensor, device: torch.device) -> Tensor:
    """
    (B, ndim) int64 number of valid output positions per sample and dim, on `device`.
    """
    counts = [geometry.num_outputs(e) for e in extents.tolist()]
    return torch.tensor(counts, dtype=torch.int64).to(device)


################################################################################
# Running tiles
################################################################################


def run_tile(
    run: Callable[..., Tensor],
    body: nn.Module,
    x: Tensor,
    plan: TilePlan,
    tile: Tile,
    fill: Fill | None,
    ends: Tensor | None,
    staging: Staging,
    moved: Tensor | None = None,
) -> Tensor:
    """
    Move a tile's input to the compute device and run the body on it.

    A compiled body gets every tile padded to the full tile shape. An eager body
    gets a last tile (per dim) cut to the outputs it holds. A padded body also
    computes outputs next to the slice's edges; they are cropped off.

    Args:
        staging: Moves the tile's input to the compute device.
        ends: (B, ndim) end of each sample on the compute device for the traced
            graph, or None to call the body as usual.
        moved: The tile's input already on the compute device (from
            `prefetch`), or None.

    Returns:
        (B, C_out, *outputs) body output: `plan.outputs_per_tile` for a full
        tile, `tile.out_stop - tile.out_start` for a cut one.
    """
    # NOTE: a compiled body always sees the full tile shape, even for an input
    # smaller than one tile, so the input size never changes a compiled shape.
    # An eager body has no such constraint, and padding wastes up to a
    # tile per dim.
    per_tile = plan.outputs_per_tile
    if run is call_body:
        per_tile = tuple(b - a for a, b in zip(tile.out_start, tile.out_stop, strict=True))
    tile_extent = input_extent(plan.geometry, per_tile)
    stop = _tile_stop(x, tile)
    xt = staging.move(_tile_input(x, tile)) if moved is None else moved
    pad = []
    for a, b, e in zip(reversed(tile.in_start), reversed(stop), reversed(tile_extent), strict=True):
        pad += [0, e - (b - a)]
    xt = F.pad(xt, pad)
    if fill is not None and fill.needed() and fill.reaches(tile.in_start, tile_extent):
        xt = fill_beyond(xt, tile.in_start, fill.limits, tile_extent, fill.value)
    if ends is not None:
        ends = _relative(ends, tile.in_start)
    y = run_body(run, body, xt, plan.geometry, ends)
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


def fill_beyond(
    x: Tensor, starts: Tensor | Sequence[int], limits: Tensor, shape: Sequence[int], value: float
) -> Tensor:
    """
    `x` (U, C, *shape) with the positions `beyond` marks set to `value`.

    NOTE: torch.where, not masked_fill, which torch lacks for uint16, uint32 and uint64.
    """
    mask = beyond(starts, limits, shape).unsqueeze(1)
    return torch.where(mask, x.new_full((), value), x)


def beyond(starts: Tensor | Sequence[int], limits: Tensor, shape: Sequence[int]) -> Tensor:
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


def run_body(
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
# Host-to-device transfer
################################################################################


def prefetch(x: Tensor, plan: TilePlan, staging: Staging) -> Iterator[tuple[Tile, Tensor | None]]:
    """
    Yield each tile of `plan` with its input already on the staging device, or
    with None when `x` is not on the host or the device is not a CUDA device.

    The next tile's input is copied on a side stream while the caller runs the
    current tile. Only for code that does not record autograd history.
    """
    device = staging.device
    if device.type != "cuda" or x.device.type != "cpu":
        for tile in plan:
            yield tile, None
        return
    compute = torch.cuda.current_stream(device)
    side = torch.cuda.Stream(device)

    def start(tile: Tile) -> Tensor:
        with torch.cuda.stream(side):
            return staging.move(_tile_input(x, tile))

    tiles = list(plan)
    pending = start(tiles[0])
    for i, tile in enumerate(tiles):
        compute.wait_stream(side)  # the copy of tile i, enqueued before that of i + 1
        moved = pending
        moved.record_stream(compute)  # its memory comes from the side stream's pool
        if i + 1 < len(tiles):
            pending = start(tiles[i + 1])
        yield tile, moved


class Staging:
    """
    Copies host tensors to `device` through two pinned buffers, used in turn.

    A copy from host memory to a CUDA device is asynchronous only from pinned,
    contiguous memory, so other host tensors (slices of pinned input, pageable
    or memory-mapped input) are first staged in a pinned buffer. A buffer is
    refilled only once its last copy has finished, so pinned memory stays at
    two tiles' worth and the host runs at most two copies ahead.

    NOTE: not a fresh pinned buffer per copy from torch's caching host
    allocator: its pool grew by about a block per call, so host memory grew
    without bound over training steps.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._buffers: list[Tensor | None] = [None, None]
        self._copied: list[torch.cuda.Event | None] = [None, None]
        self._turn = 0

    def move(self, x: Tensor) -> Tensor:
        """
        `x` on `device`, copied without blocking the host where possible.
        """
        to_cuda = self.device.type == "cuda" and x.device.type == "cpu"
        if not to_cuda or (x.is_contiguous() and x.is_pinned()):
            return x.to(self.device, non_blocking=True)
        slot = self._turn
        self._turn = 1 - slot
        copied = self._copied[slot]
        if copied is not None:
            copied.synchronize()
        buffer = self._buffers[slot]
        if buffer is None or buffer.dtype != x.dtype or buffer.numel() < x.numel():
            buffer = torch.empty(x.numel(), dtype=x.dtype, pin_memory=True)
            self._buffers[slot] = buffer
        staged = buffer[: x.numel()].view(x.shape).copy_(x)
        moved = staged.to(self.device, non_blocking=True)
        copied = self._copied[slot] = torch.cuda.Event()
        copied.record(torch.cuda.current_stream(self.device))
        return moved


################################################################################
# Body runner (compiled or eager)
################################################################################


def call_body(body: nn.Module, x: Tensor, ends: Tensor | None = None) -> Tensor:
    return body(x) if ends is None else body(x, ends)


# body -> options key -> compiled copy of call_body. Weak keys: an entry dies with its body.
_COMPILED_CALLS: weakref.WeakKeyDictionary[nn.Module, dict[str, Callable]] = (
    weakref.WeakKeyDictionary()
)


def body_runner(
    body: nn.Module, compile_options: dict[str, Any] | bool | None, compiling: bool
) -> Callable[..., Tensor]:
    """
    Function that runs a body, compiled or not.

    Each body gets its own copy of `call_body` (a fresh code object) per set of
    options, compiled with the body as an argument. dynamo caps compiled
    versions per code object (`recompile_limit`), so a shared function would
    make all pools in a process share one budget. Nothing is stored on the
    body, so state_dict and deepcopy stay clean. The body sees one tile shape
    and one recompute shape per batch size, so it compiles a bounded number of
    times whatever the input sizes.
    """
    if compile_options is True:
        raise TypeError("compile_options must be None, False or a dict of torch.compile options.")
    if compile_options is False or (compile_options is None and not compiling):
        return call_body
    options = compile_options or {}
    key = repr(sorted(options.items()))
    compiled = _COMPILED_CALLS.setdefault(body, {})
    if key not in compiled:
        fresh = types.FunctionType(
            call_body.__code__.replace(), call_body.__globals__, call_body.__name__
        )
        compiled[key] = torch.compile(fresh, **options)
    return compiled[key]
