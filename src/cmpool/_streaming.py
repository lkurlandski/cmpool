"""
Streaming inference: pool an input that arrives in chunks along its first spatial dim.

The stream collects the input rows of one row of tiles (a band), runs the body
on each tile of the band as soon as it is complete and folds the outputs into a
running state (the max-pool winners, or a reduction partial). Only the rows that
the next band shares are carried over, so device memory does not depend on the
size along the first dim, and a compiled body sees a single input shape.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from collections.abc import Sequence
from typing import Any
from typing import Literal
from typing import NamedTuple
from typing import overload

import torch
from torch import Tensor
from torch import nn

from cmpool._dropout import draw_seed
from cmpool._geometry import Geometry
from cmpool._geometry import TilePlan
from cmpool._reductions import ReduceOp
from cmpool._reductions import finish
from cmpool._reductions import merge
from cmpool._reductions import tile_partial
from cmpool._reference import as_lengths
from cmpool._tiling import Fill
from cmpool._tiling import Staging
from cmpool._tiling import beyond
from cmpool._tiling import body_runner
from cmpool._tiling import check_pad_value
from cmpool._tiling import pad_short
from cmpool._tiling import prepare
from cmpool._tiling import resolve_tile_size
from cmpool._tiling import run_tile
from cmpool._tiling import valid_output_counts
from cmpool.functional import _adaptive_bins
from cmpool.functional import _check_k
from cmpool.functional import _check_topk
from cmpool.functional import _grid
from cmpool.functional import _merge_bin_winners
from cmpool.functional import _merge_topk
from cmpool.functional import _tile_bins
from cmpool.functional import _tile_topk
from cmpool.functional import _unravel

__all__ = [
    "Stream",
]

# Stands in for the size along the first dim while it is unknown. The outputs of
# a complete band do not depend on it.
_UNKNOWN = 2**40


class _Layout(NamedTuple):
    """
    What running a band needs to know about the samples' sizes.
    """

    plan: TilePlan
    valid_outputs: Tensor  # (B, ndim) on the compute device
    fill: Fill | None
    ends: Tensor | None  # as for `run_tile`
    bins: list[tuple[Tensor, Tensor]] | None  # `_adaptive_bins`, for a grid


class Stream:
    """
    Inference over an input that arrives in chunks, matching the non-streaming pool.

    Create one with `cmpool.MaxPool.stream()` or `cmpool.Reduce.stream()`, feed
    it with `update` and read the pooled result with `result`. Chunks are pieces
    of the input along its first spatial dim (positions in 1D, rows of images,
    slices of volumes), whole in the other dims. Runs under no_grad. Max-pool
    values come from the search pass, since there is no recompute.
    The result agrees with the pool's forward on the concatenated input,
    whatever the chunk boundaries, up to floating point rounding.
    Active dropout uses one seed per stream, drawn with the first tile.

    Memory: the stream keeps the input rows of one row of tiles on the compute
    device. That does not grow with the size along the first dim, but does with
    the sizes of the others, e.g., an image's width. A pool with fewer tile rows
    (`tile_size=(rows, cols)`) keeps fewer, down to about the receptive field;
    the closer to it, the more input is run twice.

    Args:
        body: The pool's body.
        geometry: Its geometry.
        op: "max" for max pooling, else the reduction.
        k: For "max": None for global max, or the number of winners.
        output_size: For "max": None, or the size of the adaptive grid.
        lengths: None, or the true size of each sample; see `cmpool.MaxPool.stream`.
        strict, traced, pad_value, tile_size, compile_options: As for the pool.
    """

    def __init__(
        self,
        body: nn.Module,
        *,
        geometry: Geometry,
        op: Literal["max"] | ReduceOp,
        k: int | None,
        output_size: int | Sequence[int] | None,
        lengths: Tensor | None,
        strict: bool,
        traced: bool,
        pad_value: float | None,
        tile_size: int | Sequence[int] | None,
        compile_options: dict[str, Any] | bool | None,
    ) -> None:
        ndim = geometry.ndim
        self.body = body
        self.geometry = geometry
        self.op = op
        self.k = _check_k(k)
        self.strict = strict
        self.traced = traced
        self.pad_value = pad_value
        self.tile_size = resolve_tile_size(geometry, tile_size)
        self.compile_options = compile_options
        self._grid = None if output_size is None else _grid(output_size, ndim)
        if self._grid is not None and lengths is None:
            raise ValueError(
                "Streaming with output_size needs lengths, the full size of each sample: the "
                "grid's bins depend on it. Pass lengths to stream()."
            )
        if lengths is not None:
            # A copy, so later changes to the caller's tensor have no effect.
            lengths = as_lengths(lengths)
            if lengths.dim() == 1 and ndim == 1:
                lengths = lengths.unsqueeze(1)
            if lengths.dim() != 2 or lengths.shape[1] != ndim:
                raise ValueError(
                    f"Expected lengths of shape {'(B,) or ' if ndim == 1 else ''}(B, {ndim}), "
                    f"got {tuple(lengths.shape)}."
                )
            if bool((lengths < 1).any()):
                raise ValueError("lengths must be at least 1 in every dim.")
        self._lengths = lengths  # (B, ndim) int64 on CPU
        # The compute device: the body's, else (set by the first chunk) the input's.
        modules = [body, op] if isinstance(op, nn.Module) else [body]
        tensors = (t for m in modules for t in (*m.parameters(), *m.buffers()))
        self._device = next((t.device for t in tensors), None)
        self._length = 0  # input rows received
        # (B, C_in, rows, *other dims) buffer for the input of the next band of
        # tiles; row 0 is input row `plan.band_start(self._next)`.
        self._band: Tensor | None = None
        self._layout: _Layout | None = None  # set with the buffer, by the first chunk
        self._next = 0  # index of the next band
        self._filled = 0  # rows of the next band received so far
        self._seed: Tensor | None = None  # of active dropout's masks, once needed
        self._state: tuple[Tensor, ...] | None = None  # running winners or reduction partial

    @property
    def length(self) -> int:
        """
        Size of the input received so far along its first spatial dim.
        """
        return self._length

    def update(self, chunk: Tensor) -> None:
        """
        Append the next piece of input and run the body on every tile it completes.

        Args:
            chunk: (B, C_in, t, *other dims), any t >= 0, on any device (CPU,
                pinned and memory-mapped included). All but t must match the
                earlier chunks. Its rows are copied to the compute device
                before `update` returns, so its memory may be reused.
                Input past the largest of the stream's `lengths` is ignored.

        Raises:
            ValueError: If the chunk does not match the earlier ones or
                `lengths`, or a sample is too small (known from the first chunk
                on for the other dims, and for all dims with `lengths`).
        """
        # NOTE: evaluated in the traced part: a constant True under dynamo, False in eager.
        self._update(chunk, torch.compiler.is_compiling())

    @torch.compiler.disable
    def _update(self, chunk: Tensor, compiling: bool) -> None:
        if self._band is None or self._layout is None:
            self._start(chunk)
        band, layout = self._band, self._layout
        assert band is not None and layout is not None
        if (
            chunk.dim() != band.dim()
            or chunk.shape[:2] != band.shape[:2]
            or chunk.shape[3:] != band.shape[3:]
            or chunk.dtype != band.dtype
        ):
            shape = ", ".join(map(str, (*band.shape[:2], "t", *band.shape[3:])))
            raise ValueError(
                f"Chunk of shape {tuple(chunk.shape)} and dtype {chunk.dtype} does not match the "
                f"stream's ({shape}) and dtype {band.dtype}. Start a new stream for a different "
                f"batch."
            )
        offset = self._length  # global input row of chunk[:, :, 0]
        self._length += chunk.shape[2]
        plan = layout.plan
        runner = None  # resolved at the first band this call completes
        with torch.no_grad():
            while self._next < plan.grid[0]:
                # NOTE: with stride > receptive field, the next band can start
                # past the received input; `need` then skips the gap.
                start = plan.band_start(self._next)
                need = start + self._filled - offset
                if need >= chunk.shape[2]:
                    break
                n = min(chunk.shape[2] - need, band.shape[2] - self._filled)
                _copy_rows(
                    band[:, :, self._filled : self._filled + n], chunk[:, :, need : need + n]
                )
                self._filled += n
                if self._filled == band.shape[2]:
                    runner = runner or self._runner(band, compiling)
                    self._state = self._fold(self._state, runner, layout, self._next, band)
                    # Keep the rows that the next band shares.
                    self._next += 1
                    shift = plan.band_start(self._next) - start
                    self._filled = max(self._filled - shift, 0)
                    band[:, :, : self._filled] = band[:, :, shift:].clone()

    def _start(self, chunk: Tensor) -> None:
        """
        Check the first chunk and allocate the band buffer for its sizes.
        """
        ndim = self.geometry.ndim
        if chunk.dim() != ndim + 2:
            dims = "".join(f", N{d}" for d in range(1, ndim))
            raise ValueError(
                f"Expected a chunk of shape (B, C_in, t{dims}), got {tuple(chunk.shape)}."
            )
        check_pad_value(self.pad_value, chunk.dtype)
        B, rest = chunk.shape[0], tuple(chunk.shape[3:])
        if self._lengths is None:
            shortest = self.geometry.min_size[1:]
            if self.pad_value is None and any(n < m for n, m in zip(rest, shortest, strict=True)):
                raise ValueError(
                    f"Chunk of shape {tuple(chunk.shape)} is too small: the dims after the first "
                    f"spatial dim need at least {list(shortest)} positions to have an output "
                    f"position. Pass pad_value to the pool to pad short inputs."
                )
            sizes = [(_UNKNOWN, *rest)] * B
            extents = torch.tensor(sizes, dtype=torch.int64, device="cpu").view(B, ndim)
        else:
            extents = self._lengths
            if extents.shape[0] != B:
                raise ValueError(
                    f"Chunk of shape {tuple(chunk.shape)} has {B} samples, but the stream's "
                    f"lengths have {extents.shape[0]}."
                )
            if bool((extents[:, 1:] > torch.tensor(rest, dtype=torch.int64, device="cpu")).any()):
                raise ValueError(
                    f"The stream's lengths exceed the chunk's spatial sizes {list(rest)} after "
                    f"the first. Chunks must be whole in those dims."
                )
        device = chunk.device if self._device is None else self._device
        layout = self._make_layout(extents, rest, device)
        # NOTE: never an inference tensor, so a stream started under
        # inference_mode can be updated in place outside it.
        with torch.inference_mode(False):
            shape = (*chunk.shape[:2], layout.plan.tile_input_extent[0], *rest)
            self._band = torch.empty(shape, dtype=chunk.dtype, device=device)
        self._layout, self._device = layout, device

    def _make_layout(self, extents: Tensor, rest: tuple[int, ...], device: torch.device) -> _Layout:
        """
        The layout for samples of true sizes `extents` (B, ndim) in an input whose
        dims after the first have sizes `rest`. Raises if a sample is too small.
        """
        geometry = self.geometry
        rows = int(extents[:, 0].max()) if extents.shape[0] else 0
        extents, fill = pad_short(geometry, extents, (rows, *rest), self.pad_value, device)
        if self.op == "max":
            _check_topk(geometry, extents, self.k)
        size = tuple(max(n, m) for n, m in zip((rows, *rest), geometry.min_size, strict=True))
        valid_outputs = valid_output_counts(geometry, extents, device)
        return _Layout(
            plan=TilePlan(geometry, size, self.tile_size),
            valid_outputs=valid_outputs,
            fill=fill,
            ends=extents.to(device) if self.traced else None,
            bins=None if self._grid is None else _adaptive_bins(valid_outputs, self._grid),
        )

    @overload
    def result(self, *, return_indices: Literal[False] = False) -> Tensor: ...

    @overload
    def result(self, *, return_indices: Literal[True]) -> tuple[Tensor, Tensor]: ...

    @overload
    def result(self, *, return_indices: bool = False) -> Tensor | tuple[Tensor, Tensor]: ...

    def result(self, *, return_indices: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        """
        Pool the input received so far. Without `lengths`, this also works in the
        middle of the input: the stream can keep receiving input afterwards.

        Args:
            return_indices: For max pooling, also return the winners' global
                output positions.

        Returns:
            As the pool's forward on the concatenated chunks, with the stream's
            `lengths`: the values, (B, C_out, Q) for attention with `queries=Q`,
            plus int64 indices if `return_indices`. On the compute device.

        Raises:
            ValueError: If no input was received, or less than the stream's
                `lengths` declare; if the input is shorter than
                `geometry.min_size` and `pad_value` is None, or has fewer than
                `k` output positions; or if `return_indices` is set for a
                reduction.
        """
        return self._result(return_indices, torch.compiler.is_compiling())

    @torch.compiler.disable
    def _result(self, return_indices: bool, compiling: bool) -> Tensor | tuple[Tensor, Tensor]:
        if return_indices and self.op != "max":
            raise ValueError("return_indices is only available for max pooling streams.")
        band, layout = self._band, self._layout
        if band is None or layout is None:
            raise ValueError("The stream has received no input. Call update() first.")
        if self._lengths is None:
            size = (self._length, *band.shape[3:])
            sizes = [size] * band.shape[0]
            extents = torch.tensor(sizes, dtype=torch.int64, device="cpu").view(-1, len(size))
            layout = self._make_layout(extents, size[1:], band.device)
        elif self._length < (declared := max(self._lengths[:, 0].tolist(), default=0)):
            raise ValueError(
                f"The stream has received {self._length} of the {declared} input positions along "
                f"the first spatial dim that its lengths declare. Feed it the rest first."
            )

        state, plan = self._state, layout.plan
        # The last, incomplete bands (more than one when a body pads its end by
        # more than the stride). `run_tile` pads their missing rows.
        start, runner = plan.band_start(self._next), None
        with torch.no_grad():
            for index in range(self._next, plan.grid[0]):
                received = band[:, :, : self._filled]
                runner = runner or self._runner(received, compiling)
                rows = received[:, :, plan.band_start(index) - start :]
                state = self._fold(state, runner, layout, index, rows)
            assert state is not None
            if self.op != "max":
                return finish(self.op, state, layout.valid_outputs.prod(dim=1))
        values, flat = state
        if not values.shape[0] and self.k is not None:  # no sample whose size fixed the tiles
            values, flat = (t.new_empty((0, t.shape[1], self.k)) for t in (values, flat))
        indices = torch.stack(_unravel(flat, plan.num_outputs), dim=-1)  # (B, C_out, K, ndim)
        if self._grid is not None:
            B, C_out = values.shape[:2]
            values = values.view(B, C_out, *self._grid)
            indices = indices.view(B, C_out, *self._grid, indices.shape[-1])
        elif self.k is None:
            values, indices = values.squeeze(2), indices.squeeze(2)
        if return_indices:
            return values, indices
        return values

    def _runner(self, x: Tensor, compiling: bool) -> tuple[nn.Module, Callable[..., Tensor]]:
        """
        What to run on the tiles: the body or its traced graph, and the function
        that runs it (compiled or not). Resolved once per `update` or `result`
        call, as the pool does once per forward: the body may change in between.
        `x` is received input, for the probes that `strict=False` and hooks need.
        """
        # NOTE: `x` may be shorter than the body needs (the stream checks the
        # sizes itself), so any pad_value does here.
        _, device, _, _, graph, dropout = prepare(
            self.body, x, self.geometry, self.strict, self.traced, None, 0.0,
            self.op if isinstance(self.op, nn.Module) else None,
        )  # fmt: skip
        if dropout and self._seed is None:
            self._seed = draw_seed(device)
        target = self.body if graph is None else graph  # see functional._max_pool
        return target, body_runner(target, self.compile_options, compiling)

    def _fold(
        self,
        state: tuple[Tensor, ...] | None,
        runner: tuple[nn.Module, Callable[..., Tensor]],
        layout: _Layout,
        index: int,
        rows: Tensor,
    ) -> tuple[Tensor, ...]:
        """
        Run the body on each tile of band `index` and fold the outputs into
        `state`. `rows` is the received input from the band's first row on.
        """
        target, run = runner
        plan, valid_outputs, fill, ends, bins = layout
        # Raster-order strides over the output grid, for tie-breaking across
        # tiles: they do not involve the size along the first dim.
        num_outputs = plan.num_outputs
        raster = tuple(math.prod(num_outputs[d + 1 :]) for d in range(len(num_outputs)))
        staging = Staging(rows.device)
        for tile in plan.band(index):
            box = (slice(0, tile.in_stop[0] - tile.in_start[0]),
                   *map(slice, tile.in_start[1:], tile.in_stop[1:]))  # fmt: skip
            # NOTE: `run_tile` copies its input before the body, which may write to
            # it in place, sees it: neighboring tiles read parts of the same rows.
            xt = rows[(slice(None), slice(None), *box)]
            y = run_tile(run, target, rows, plan, tile, fill, ends, self._seed, staging, xt)
            if bins is not None:
                found = _tile_bins(y, tile.out_start, bins, raster)
                state = found if state is None else _merge_bin_winners(state, found)
                continue
            invalid = beyond(tile.out_start, valid_outputs, y.shape[2:])  # (B, *outputs)
            if self.op == "max":
                k = 1 if self.k is None else self.k
                found = _tile_topk(y, tile.out_start, invalid, k, raster)
                state = found if state is None else _merge_topk(state, found, k)
            else:
                found = tile_partial(self.op, y.flatten(2), invalid.flatten(1))
                state = found if state is None else merge(self.op, [state, found])
        assert state is not None
        return state


def _copy_rows(target: Tensor, rows: Tensor) -> None:
    """
    Copy `rows` (B, C_in, n, *other dims) into `target`, without returning before
    the copy is done, so that callers may reuse a (pinned) chunk buffer.
    """
    if rows.is_contiguous() or rows.device == target.device or not rows.is_pinned():
        target.copy_(rows)
        return
    # NOTE: a chunk cut at a band's edge is contiguous only per channel. Torch
    # copies such a tensor to another device through a temporary, unpinned host
    # copy, which took several times as long in 2D. From memory that is not pinned,
    # copying per channel was no faster in 2D and slower in 1D.
    for part, source in zip(target.flatten(0, 1), rows.flatten(0, 1), strict=True):
        part.copy_(source)
