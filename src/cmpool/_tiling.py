"""
The runtime shared by every pool: argument setup, tiles, host-to-device
transfer and running the body (compiled or not).

`cmpool.functional` (max pooling and dense reductions) and streams use it. The
geometry of tiles is in `_geometry` (torch-free); this module runs them.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import functools
import itertools
import math
import os
import sys
import types
import warnings
import weakref
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from typing import Any
from typing import NamedTuple

import torch
from torch import Tensor
from torch import nn
from torch.nn import functional as F
from torch.nn.modules.dropout import _DropoutNd

from cmpool._analysis import analyze
from cmpool._analysis import forget
from cmpool._analysis import has_spectral_norm
from cmpool._analysis import hook_kinds
from cmpool._analysis import refresh
from cmpool._analysis import replaced
from cmpool._dropout import Masks
from cmpool._dropout import is_active
from cmpool._geometry import Geometry
from cmpool._geometry import Tile
from cmpool._geometry import TilePlan
from cmpool._geometry import input_extent
from cmpool._reference import normalize_lengths
from cmpool._validation import forward_hooks
from cmpool._validation import probe

__all__ = [
    "SIGNED",
    "Fill",
    "Staging",
    "beyond",
    "body_runner",
    "call_body",
    "check_pad_value",
    "compute_device",
    "ends_inside",
    "pad_short",
    "prefetch",
    "prepare",
    "resolve_tile_size",
    "run_body",
    "run_tile",
    "tile_plan",
    "valid_output_counts",
    "warn_if_slow_copy",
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
    op: nn.Module | None = None,
) -> tuple[
    Geometry, torch.device, Tensor, Fill | None, nn.Module | None, tuple[tuple[str, float], ...]
]:
    """
    Validate the arguments common to all pools and resolve them. `op` is a
    reduction with parameters, if the pool has one.

    Returns:
        geometry: The body's (inferred or checked) geometry.
        device: The compute device (`compute_device`).
        extents: (B, ndim) int64 CPU valid extent per sample, padded up to
            `geometry.min_size` for short samples when `pad_value` is given.
        fill: A `Fill` when some sample is shorter than `x` or padded,
            else None.
        graph: With `traced`, the traced graph to run in place of the body
            (`Analysis.graph`, called as graph(x, ends, masks, starts)); else None.
        dropout: (path, p) of each call of an active dropout layer. If there
            are any, the caller draws a seed (`_dropout.draw_seed`).
    """
    if x.dim() < 3 or (geometry is not None and x.dim() != geometry.ndim + 2):
        dims = "at least 1" if geometry is None else f"{geometry.ndim}"
        raise ValueError(
            f"Expected input of shape (B, C_in, *spatial) with {dims} spatial dims, got "
            f"{tuple(x.shape)}."
        )
    check_pad_value(pad_value, x.dtype)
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
        if replaced(body, analysis):  # raises if the new layers are not valid
            forget(body)
            analysis = analyze(body, ndim=ndim, geometry=geometry, strict=strict)
    geometry = analysis.geometry
    for path, module in analysis.mode_sensitive:
        where = f"{path} ({type(module).__name__})"
        if isinstance(module, _DropoutNd):
            if is_active(module):
                raise ValueError(
                    f"{where} is in train mode in a part of the body that cmpool cannot see "
                    f"into (@cmpool.local or strict=False), so it cannot give overlapping tiles "
                    f"the same mask. Call .eval() on it, or make that part analyzable."
                )
        elif has_spectral_norm(module):
            if module.training:
                raise ValueError(
                    f"{path} has spectral_norm in train mode, which updates its estimate at every "
                    f"call of the layer, so every tile would see other weights. Update it once per "
                    f"step yourself (with torch.nn.utils.parametrizations.spectral_norm, read "
                    f"`layer.weight` once in train mode), then call .eval() on the layer."
                )
        elif module.training:
            raise ValueError(
                f"{where} is in train mode, which makes outputs depend on the batch, so tiles "
                f"would disagree with the full input. Call .eval() on it (frozen BatchNorm is "
                f"fine), or remove it."
            )
    dropout = []
    for path, layer, problem in ((d.path, d.layer, d.problem) for d in analysis.dropouts):
        if not is_active(layer):
            continue
        where = f"{path} ({type(layer).__name__})"
        if not traced:
            raise ValueError(
                f"{where} is in train mode. Active dropout needs traced=True: cmpool then runs "
                f"the body as its traced graph, which gives overlapping tiles the same mask. "
                f"Pass traced=True to the pool (and read its rules), or call .eval() on the layer."
            )
        if problem is not None:
            raise ValueError(
                f"{where} {problem}. Use the matching dropout layer on a channels-first input, "
                f"or nn.Dropout, or call .eval() on it."
            )
        for kind in hook_kinds(layer):
            raise ValueError(
                f"{where} has {kind} hooks, which would not run: in train mode cmpool computes "
                f"the dropout itself. Register them on the layer before or after it."
            )
        dropout.append((path, float(layer.p)))  # ty: ignore[invalid-argument-type]
    device = compute_device(body, x, op)
    graph = analysis.graph if traced else None
    hooked = [path for path, module in body.named_modules() if forward_hooks(module)]
    if hooked:  # static analysis does not see what hooks on layers do
        try:
            probe(body, geometry, x, device=device, graph=graph)
        except ValueError as error:
            raise ValueError(
                f"{f'body.{hooked[0]}'.rstrip('.')} has forward hooks, and the body with its hooks "
                f"is not valid. {error}"
            ) from error
    elif not analysis.proven:
        probe(body, geometry, x, device=device)

    extents = normalize_lengths(lengths, x)  # (B, ndim) int64 on CPU
    extents, fill = pad_short(geometry, extents, tuple(x.shape[2:]), pad_value, device)
    return geometry, device, extents, fill, graph, tuple(dropout)


def pad_short(
    geometry: Geometry,
    extents: Tensor,
    spatial: tuple[int, ...],
    pad_value: float | None,
    device: torch.device,
) -> tuple[Tensor, Fill | None]:
    """
    The extents and `Fill` that `prepare` returns, for true `extents` (B, ndim)
    of samples in an input of size `spatial`. Raises for short samples without a
    `pad_value`.
    """
    # NOTE: the device is spelled out in case of `torch.set_default_device`.
    min_size = torch.tensor(geometry.min_size, dtype=torch.int64, device="cpu")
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
    if padded or bool((extents < torch.tensor(spatial, device="cpu")).any()):
        lowest = tuple(extents.min(dim=0).values.tolist())
        fill = Fill(extents.to(device), lowest, 0.0 if pad_value is None else pad_value, padded)
    if padded:
        extents = torch.maximum(extents, min_size)
    return extents, fill


def check_pad_value(pad_value: float | None, dtype: torch.dtype) -> None:
    """
    Raise if input of `dtype` cannot hold `pad_value`: torch would truncate
    it, make it infinite or fail. Rounding to a floating-point dtype is fine.
    """
    if pad_value is None:
        return
    try:
        held = torch.tensor(pad_value, dtype=dtype, device="cpu").item()
        rounds = dtype.is_floating_point and not (math.isfinite(pad_value) and math.isinf(held))
        fits = rounds or dtype.is_complex or held == pad_value
    except (RuntimeError, OverflowError, ValueError):
        fits = False
    if not fits:
        raise ValueError(
            f"pad_value={pad_value} does not fit the input's dtype, {dtype}. Pass a value that "
            f"the input can hold, or convert the input."
        )


def compute_device(body: nn.Module, x: Tensor, op: nn.Module | None = None) -> torch.device:
    """
    The device a pool runs `body` on: that of the first parameter or buffer of
    the body, else of `op`, else that of `x`.
    """
    for module in (body, op):
        if module is not None:
            for tensor in itertools.chain(module.parameters(), module.buffers()):
                return tensor.device
    return x.device


class Fill(NamedTuple):
    """
    Input beyond each sample's true extent reads as `value`.

    Short samples padded up to min_size (`padded`) read pad_value there. Past
    the end of other samples, the input feeds no valid output, but it is junk
    that may be NaN, inf or huge, and it would still reach valid outputs: 0 * inf
    in the backward of a layer that reads it is NaN, and fast convolution
    algorithms (Winograd, in cuDNN and oneDNN) mix nearby positions, so junk
    outside an output's window makes it NaN or inaccurate. So it always reads as
    `value`, without gradients too (0-2% slower than leaving it on an L40S, 4-5%
    for a body of one small 1D conv; free if all samples have the size of `x`).
    """

    limits: Tensor  # (B, ndim) true extents on the compute device
    lowest: tuple[int, ...]  # smallest true extent per dim
    value: float  # pad_value, else 0
    padded: bool  # some sample is padded up to min_size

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
    return torch.tensor(counts, dtype=torch.int64, device="cpu").view(extents.shape).to(device)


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
    seed: Tensor | None,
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
            graph, or None to call the body as usual. If the tile `ends_inside`
            every sample, the graph skips the masks of padded layers.
        seed: The seed of active dropout's masks (`_dropout.draw_seed`), or None.
        moved: The tile's input, cut at the end of `x`, already on the compute
            device (from `prefetch` or a stream; `x` is then not read), or None.

    Returns:
        (B, C_out, *outputs) body output: `plan.outputs_per_tile` for a full
        tile, `tile.out_stop - tile.out_start` for a cut one.
    """
    # NOTE: a compiled body always sees the full tile shape, even for an input
    # smaller than one tile, so the input size never changes a compiled shape.
    # An eager body has no such constraint, and padding wastes up to a
    # tile per dim.
    per_tile = _outputs_run(run, plan, tile)
    tile_extent = input_extent(plan.geometry, per_tile)
    xt = moved
    if xt is None:
        # NOTE: outputs next to the start read padding, so `tile.in_stop` can come before the
        # end of the slice. Zeros there would be harmless in the forward, but the body can have
        # infinite derivatives at them (`_analysis._masked_graph`), so read the real input.
        box = (
            slice(a, max(a, min(a + e, n)))
            for a, e, n in zip(tile.in_start, tile_extent, x.shape[2:], strict=True)
        )
        xt = staging.move(x[(slice(None), slice(None), *box)])
    pad = []
    for n, e in zip(reversed(xt.shape[2:]), reversed(tile_extent), strict=True):
        pad += [0, e - n]
    xt = F.pad(xt, pad)
    if fill is not None and fill.reaches(tile.in_start, tile_extent):
        xt = fill_beyond(xt, tile.in_start, fill.limits, tile_extent, fill.value)
    starts = None
    if ends is not None:
        inside = ends_inside(run, plan, tile, fill)
        # NOTE: `new_full`, not a tensor made from the ints: that copies from the host and syncs.
        starts = torch.stack([ends.new_full(ends.shape[:1], a) for a in tile.in_start], dim=1)
        ends = None if inside else ends - starts
        if run is call_body:  # ints save building masks; compiled, they would be constants
            lowest = plan.input_size if fill is None else fill.lowest
            shared = inside or fill is None
            starts = tuple(
                (a, n - a if shared else None) for a, n in zip(tile.in_start, lowest, strict=True)
            )
    masks = None
    if seed is not None:
        samples = torch.arange(xt.shape[0], device=seed.device)
        origin = torch.stack([torch.full_like(samples, a) for a in tile.in_start], dim=1)
        masks = Masks(seed, samples, origin)
    y = run_body(run, body, xt, plan.geometry, ends, masks, starts)
    if any(tile.out_offset) or tuple(y.shape[2:]) != per_tile:
        crop = (slice(o, o + n) for o, n in zip(tile.out_offset, per_tile, strict=True))
        y = y[(slice(None), slice(None), *crop)]
    return y


def _outputs_run(run: Callable[..., Tensor], plan: TilePlan, tile: Tile) -> tuple[int, ...]:
    """
    Outputs per dim that `run_tile` computes for a tile.
    """
    if run is not call_body:
        return plan.outputs_per_tile
    return tuple(b - a for a, b in zip(tile.out_start, tile.out_stop, strict=True))


def ends_inside(run: Callable[..., Tensor], plan: TilePlan, tile: Tile, fill: Fill | None) -> bool:
    """
    Whether an eager body's tile ends before every sample does, so that the
    traced graph needs no masks past the samples' ends.
    """
    # NOTE: never for a compiled body: skipping the masks would compile it twice.
    if run is not call_body:
        return False
    lowest = plan.input_size if fill is None else fill.lowest
    extent = input_extent(plan.geometry, _outputs_run(run, plan, tile))
    return all(a + e <= m for a, e, m in zip(tile.in_start, extent, lowest, strict=True))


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


# The same bits as signed, for operations that torch lacks for these dtypes.
SIGNED = {torch.uint16: torch.int16, torch.uint32: torch.int32, torch.uint64: torch.int64}


def fill_beyond(
    x: Tensor, starts: Tensor | Sequence[int], limits: Tensor, shape: Sequence[int], value: float
) -> Tensor:
    """
    `x` (U, C, *shape) with the positions `beyond` marks set to `value`.

    NOTE: torch before 2.13 cannot fill uint16, uint32 and uint64, but the same bits as signed.
    """
    mask = beyond(starts, limits, shape).unsqueeze(1)
    fill = x.new_full((), value)
    signed = SIGNED.get(x.dtype)
    if signed is not None:
        return torch.where(mask, fill.view(signed), x.view(signed)).view(x.dtype)
    return torch.where(mask, fill, x)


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
    masks: Masks | None = None,
    starts: Tensor | tuple[tuple[int, int | None], ...] | None = None,
) -> Tensor:
    """
    Run the body on an input slice `xt` on the compute device and check the
    output shape against the geometry.

    Returns:
        (B, C_out, *geometry.num_outputs(xt's spatial size)) body output.
    """
    y = run(body, xt, ends, masks, starts)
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


def prefetch(
    x: Tensor, tiles: Iterable[Tile], staging: Staging
) -> Iterator[tuple[Tile, Tensor | None]]:
    """
    Yield each of `tiles` with its input already on the staging device, or
    with None when `x` is not on the host or the device is not a CUDA device.

    The next tile's input is copied on a side stream while the caller runs the
    current tile. Only for code that does not record autograd history.
    """
    device = staging.device
    if device.type != "cuda" or x.device.type != "cpu":
        for tile in tiles:
            yield tile, None
        return
    compute = torch.cuda.current_stream(device)
    side = torch.cuda.Stream(device)

    def start(tile: Tile) -> Tensor:
        with torch.cuda.stream(side):
            return staging.move(_tile_input(x, tile))

    tiles = list(tiles)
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
    Copies host tensors to `device`, without blocking the host where possible.

    A tile of pinned host input that does not record autograd history is
    copied straight from the input by the device's copy engine (`_copy_box`),
    on a side stream, so the copy overlaps with the work before it. Other
    host tensors are first gathered in one of two pinned buffers, used in
    turn: a copy from host memory is asynchronous only from pinned,
    contiguous memory. A buffer is refilled only once its last copy has
    finished, so pinned memory stays at two tiles' worth and the host runs at
    most two copies ahead.

    NOTE: not a fresh pinned buffer per copy from torch's caching host
    allocator: its pool grew by about a block per call, so host memory grew
    without bound over training steps.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._buffers: list[Tensor | None] = [None, None]
        self._copied: list[torch.cuda.Event | None] = [None, None]
        self._turn = 0
        self._side: torch.cuda.Stream | None = None

    def move(self, x: Tensor) -> Tensor:
        """
        `x` on `device`, copied without blocking the host where possible.
        """
        to_cuda = self.device.type == "cuda" and x.device.type == "cpu"
        if not to_cuda or (x.is_contiguous() and x.is_pinned()):
            return x.to(self.device, non_blocking=True)
        if x.is_pinned() and not (x.requires_grad and torch.is_grad_enabled()):
            moved = self._move_direct(x)
            if moved is not None:
                return moved
        slot = self._turn
        self._turn = 1 - slot
        copied = self._copied[slot]
        if copied is not None:
            copied.synchronize()
        buffer = self._buffers[slot]
        if buffer is None or buffer.dtype != x.dtype or buffer.numel() < x.numel():
            buffer = torch.empty(x.numel(), dtype=x.dtype, device="cpu", pin_memory=True)
            self._buffers[slot] = buffer
        staged = buffer[: x.numel()].view(x.shape).copy_(x)
        moved = staged.to(self.device, non_blocking=True)
        copied = self._copied[slot] = torch.cuda.Event()
        copied.record(torch.cuda.current_stream(self.device))
        return moved

    def _move_direct(self, x: Tensor) -> Tensor | None:
        """
        Pinned `x` copied straight to `device` on a side stream, or None if the
        CUDA runtime is unavailable or `x`'s layout is not a box of rows.
        """
        cudart = _cudart()
        if cudart is None or x.stride(-1) != 1 or x.numel() == 0:
            return None
        compute = torch.cuda.current_stream(self.device)
        if self._side is None:
            self._side = torch.cuda.Stream(self.device)
        with torch.cuda.device(self.device), torch.cuda.stream(self._side):
            moved = torch.empty(x.shape, dtype=x.dtype, device=self.device)
            if not _copy_box(cudart, moved, x, self._side.cuda_stream):
                return None
            # NOTE: torch's caching host allocator keeps a pinned block from
            # reuse until the copies that torch made from it are done, but it
            # does not see _copy_box's. One element copied by torch after them,
            # on the same stream, holds x's block until they are done too.
            x[(0,) * x.dim()].to(self.device, non_blocking=True)
        compute.wait_stream(self._side)
        moved.record_stream(compute)  # its memory comes from the side stream's pool
        return moved


# Set to 1 to silence the warning that tiles take the slower copy path.
_QUIET_ENV = "CMPOOL_NO_SLOW_COPY_WARNING"


# body -> reasons it has warned about. Weak keys: an entry dies with its body.
_WARNED: weakref.WeakKeyDictionary[nn.Module, set[str]] = weakref.WeakKeyDictionary()


def warn_if_slow_copy(body: nn.Module, x: Tensor, device: torch.device) -> None:
    """
    Warn when tiles of host input `x` cannot be copied straight to a CUDA
    `device`, once per body and reason.
    """
    if device.type != "cuda" or x.device.type != "cpu":
        return
    if os.environ.get(_QUIET_ENV, "") not in ("", "0"):
        return
    if _cudart() is None:
        reason = "cmpool could not load the CUDA runtime library (libcudart) that torch uses."
    elif not x.is_pinned():
        reason = (
            "The input is not in pinned memory. Pin it (x.pin_memory(), or a DataLoader "
            "with pin_memory=True)."
        )
    elif x.stride(-1) != 1:
        reason = "The input's last dim is not contiguous. Pass x.contiguous().pin_memory()."
    else:
        return
    warned = _WARNED.setdefault(body, set())
    if reason in warned:
        return
    warned.add(reason)
    warnings.warn(
        f"cmpool copies tiles of this host input to the device through a slower path: each "
        f"tile is first gathered on the CPU. {reason} Set {_QUIET_ENV}=1 to silence this "
        f"warning.",
        stacklevel=_user_stacklevel(),
    )


_INTERNAL_DIRS = tuple(os.path.dirname(f) + os.sep for f in (__file__, torch.__file__))


def _user_stacklevel() -> int:
    """
    The `stacklevel` with which the caller's warning points at the innermost
    frame outside cmpool and torch, i.e., the user's code.
    """
    level, frame = 1, sys._getframe(1)
    while frame.f_back is not None and frame.f_code.co_filename.startswith(_INTERNAL_DIRS):
        level, frame = level + 1, frame.f_back
    return level


class _Pos(ctypes.Structure):
    _fields_ = [("x", ctypes.c_size_t), ("y", ctypes.c_size_t), ("z", ctypes.c_size_t)]


class _PitchedPtr(ctypes.Structure):
    _fields_ = [
        ("ptr", ctypes.c_void_p),
        ("pitch", ctypes.c_size_t),
        ("xsize", ctypes.c_size_t),
        ("ysize", ctypes.c_size_t),
    ]


class _Extent(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_size_t),
        ("height", ctypes.c_size_t),
        ("depth", ctypes.c_size_t),
    ]


class _Memcpy3DParms(ctypes.Structure):
    _fields_ = [
        ("srcArray", ctypes.c_void_p),
        ("srcPos", _Pos),
        ("srcPtr", _PitchedPtr),
        ("dstArray", ctypes.c_void_p),
        ("dstPos", _Pos),
        ("dstPtr", _PitchedPtr),
        ("extent", _Extent),
        ("kind", ctypes.c_int),
    ]


_HOST_TO_DEVICE = 1  # cudaMemcpyHostToDevice


@functools.cache
def _cudart() -> ctypes.CDLL | None:
    """
    The CUDA runtime library torch loaded, with the two copy functions typed;
    None without CUDA or when it cannot be found.

    NOTE: torch does not expose strided (2D/3D) host-to-device copies, which
    let the copy engine read a tile straight from the input.
    """
    if torch.version.cuda is None:
        return None
    paths = []
    try:
        with open("/proc/self/maps") as maps:  # Linux: the copy torch loaded
            paths = sorted({line.split()[-1] for line in maps if "/libcudart.so" in line})
    except OSError:
        pass
    found = ctypes.util.find_library("cudart")
    for path in [*paths, *([found] if found else [])]:
        try:
            lib = ctypes.CDLL(path)
            copy2d, copy3d = lib.cudaMemcpy2DAsync, lib.cudaMemcpy3DAsync
        except (OSError, AttributeError):
            continue
        size, pointer = ctypes.c_size_t, ctypes.c_void_p
        copy2d.argtypes = [pointer, size, pointer, size, size, size, ctypes.c_int, pointer]
        copy3d.argtypes = [ctypes.POINTER(_Memcpy3DParms), pointer]
        copy2d.restype = copy3d.restype = ctypes.c_int
        lib.cudaGetErrorString.restype = ctypes.c_char_p
        return lib
    return None


def _copy_box(cudart: ctypes.CDLL, dst: Tensor, src: Tensor, stream: int) -> bool:
    """
    Enqueue copies of pinned host `src` into contiguous device `dst` on `stream`.

    `src` is a box of a larger row-major tensor (rows contiguous, each dim's
    stride a multiple of the next one's), as a tile of the input is. Its dims
    merge into at most three strided levels, each copied by one 2D or 3D copy
    per index of the dims outside them. Returns False (nothing enqueued) for
    any other layout.
    """
    dims: list[list[int]] = []  # [size, stride], merged where src is contiguous across dims
    for size, stride in zip(src.shape, src.stride(), strict=True):
        if size == 1:
            continue
        if dims and dims[-1][1] == stride * size:
            dims[-1] = [dims[-1][0] * size, stride]
        else:
            dims.append([size, stride])
    if src.stride(-1) != 1:
        return False
    if not dims or dims[-1][1] != 1:  # the last dim has size 1: rows one element wide
        dims.append([1, 1])
    if len(dims) == 1:
        dims.insert(0, [1, dims[0][0]])
    item = src.element_size()
    width = dims[-1][0] * item
    rows, pitch = dims[-2]
    if pitch < dims[-1][0]:  # rows overlap, e.g., after `expand`
        return False
    # The 3D copy also needs whole, separate slices of rows.
    three = len(dims) >= 3 and dims[-3][1] % pitch == 0 and dims[-3][1] >= rows * pitch
    inner = dims[-3:] if three else dims[-2:]
    outer = dims[: len(dims) - len(inner)]
    inner_numel = math.prod(size for size, _ in inner)
    for n, index in enumerate(itertools.product(*(range(size) for size, _ in outer))):
        src_ptr = src.data_ptr() + item * sum(i * s for i, (_, s) in zip(index, outer, strict=True))
        dst_ptr = dst.data_ptr() + item * n * inner_numel
        if three:
            params = _Memcpy3DParms(
                srcPtr=_PitchedPtr(src_ptr, pitch * item, pitch, inner[0][1] // pitch),
                dstPtr=_PitchedPtr(dst_ptr, width, dims[-1][0], rows),
                extent=_Extent(width, rows, inner[0][0]),
                kind=_HOST_TO_DEVICE,
            )
            error = cudart.cudaMemcpy3DAsync(ctypes.byref(params), stream)
        else:
            error = cudart.cudaMemcpy2DAsync(
                dst_ptr, width, src_ptr, pitch * item, width, rows, _HOST_TO_DEVICE, stream
            )
        if error:
            message = cudart.cudaGetErrorString(error).decode()
            raise RuntimeError(f"cmpool: copying a tile to the device failed: {message}")
    return True


################################################################################
# Body runner (compiled or eager)
################################################################################


def call_body(
    body: nn.Module,
    x: Tensor,
    ends: Tensor | None = None,
    masks: Masks | None = None,
    starts: Tensor | tuple[tuple[int, int | None], ...] | None = None,
) -> Tensor:
    # Only the traced graph takes the rest.
    whole = ends is None and masks is None and starts is None
    return body(x) if whole else body(x, ends, masks, starts)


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
