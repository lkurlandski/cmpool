"""
Streaming inference: pool a 1D input that arrives in chunks.

The stream assembles full tiles from the chunks, runs the body on each tile as
soon as it is complete and folds the outputs into a running state (the top-k
winners, or a reduction partial). Only input not yet covered by a finished
tile is carried over, so device memory is about one tile whatever the stream's
length, and the body sees a single input shape.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from collections.abc import Sequence
from typing import Any
from typing import Literal
from typing import overload

import torch
from torch import Tensor
from torch import nn

from cmpool._geometry import Geometry
from cmpool._geometry import input_extent
from cmpool._geometry import input_slice
from cmpool._geometry import outputs_per_tile
from cmpool._reductions import ReduceOp
from cmpool._reductions import finish
from cmpool._reductions import merge
from cmpool._reductions import tile_partial
from cmpool._tiling import body_runner
from cmpool._tiling import prepare
from cmpool._tiling import resolve_tile_size
from cmpool._tiling import run_body
from cmpool.functional import _merge_topk
from cmpool.functional import _tile_topk

__all__ = [
    "Stream",
]


class Stream:
    """
    Inference over a 1D input that arrives in chunks, matching the non-streaming pool.

    Create one with `cmpool.MaxPool.stream()` or `cmpool.Reduce.stream()`, feed
    it with `update` and read the pooled result with `result`. Every sample in
    the batch receives the same chunks' lengths, so all samples have the same
    length; pool ragged inputs with one stream per sample. Runs under no_grad.
    1D only; no adaptive grid. Max-pool values come
    from the search pass, since there is no recompute.
    The result agrees with the pool's forward on the concatenated input,
    whatever the chunk boundaries, up to floating point rounding.

    Args:
        body: The pool's body.
        geometry: Its (1D) geometry.
        op: "max" for (top-k) max pooling, else the reduction.
        k: For "max": None for global max, or the number of winners.
        strict, traced, pad_value, tile_size, compile_options: As for the pool.
    """

    def __init__(
        self,
        body: nn.Module,
        *,
        geometry: Geometry,
        op: Literal["max"] | ReduceOp,
        k: int | None,
        strict: bool,
        traced: bool,
        pad_value: float | None,
        tile_size: int | Sequence[int] | None,
        compile_options: dict[str, Any] | bool | None,
    ) -> None:
        if geometry.ndim != 1:
            raise ValueError(
                f"Streaming supports 1D bodies only, but this body has {geometry.ndim} spatial "
                f"dims. Call the pool on the whole input instead."
            )
        self.body = body
        self.geometry = geometry
        self.op = op
        self.k = k
        self.strict = strict
        self.traced = traced
        self.pad_value = pad_value
        self._per_tile = outputs_per_tile(geometry, resolve_tile_size(geometry, tile_size))
        self._tile_extent = input_extent(geometry, self._per_tile)[0]
        self.compile_options = compile_options
        # The compute device: the body's, else (set by the first chunk) the input's.
        tensor = next(itertools.chain(body.parameters(), body.buffers()), None)
        self._device = None if tensor is None else tensor.device
        self._length = 0  # input positions received
        self._out_start = 0  # first output position of the next tile
        # (B, C_in, tile_extent) buffer for the next tile; index 0 is input position
        # `self._in_start(self._out_start)`.
        self._tile: Tensor | None = None
        self._filled = 0  # positions of the next tile received so far
        self._state: tuple[Tensor, ...] | None = None  # running top-k or reduction partial

    @property
    def length(self) -> int:
        """
        Number of input positions received so far.
        """
        return self._length

    def update(self, chunk: Tensor) -> None:
        """
        Append the next piece of input and run the body on every tile it completes.

        Args:
            chunk: (B, C_in, t), any t >= 0, on any device (CPU, pinned and
                memory-mapped included). B and C_in must match earlier chunks.
                Only the tiles' parts are moved to the compute device.
        """
        # NOTE: evaluated in the traced part: a constant True under dynamo, False in eager.
        self._update(chunk, torch.compiler.is_compiling())

    @torch.compiler.disable
    def _update(self, chunk: Tensor, compiling: bool) -> None:
        if chunk.dim() != 3:
            raise ValueError(f"Expected a chunk of shape (B, C_in, t), got {tuple(chunk.shape)}.")
        if self._tile is None:
            if self._device is None:
                self._device = chunk.device
            shape = (*chunk.shape[:2], self._tile_extent)
            # NOTE: never an inference tensor, so a stream started under
            # inference_mode can be updated in place outside it.
            with torch.inference_mode(False):
                self._tile = torch.empty(shape, dtype=chunk.dtype, device=self._device)
        tile = self._tile
        if chunk.shape[:2] != tile.shape[:2] or chunk.dtype != tile.dtype:
            raise ValueError(
                f"Chunk of shape {tuple(chunk.shape)} and dtype {chunk.dtype} does not match the "
                f"stream's (B, C_in) = {tuple(tile.shape[:2])} and dtype {tile.dtype}. Start a "
                f"new stream for a different batch."
            )
        offset = self._length  # global input position of chunk[..., 0]
        self._length += chunk.shape[2]
        runner = None  # resolved at the first tile this call completes
        with torch.no_grad():
            while True:
                # NOTE: with stride > receptive field, the next tile can start
                # past the received input; `need` then skips the gap.
                need = self._in_start(self._out_start) + self._filled - offset
                if need >= chunk.shape[2]:
                    break
                n = min(chunk.shape[2] - need, self._tile_extent - self._filled)
                # NOTE: a blocking copy, so callers may reuse a (pinned) chunk buffer.
                tile[:, :, self._filled : self._filled + n].copy_(chunk[:, :, need : need + n])
                self._filled += n
                if self._filled == self._tile_extent:
                    # The tile's outputs never read past its end, so they are the
                    # same whether the input ends there or goes on.
                    runner = runner or self._runner(tile, compiling)
                    self._state = self._fold(
                        self._state, runner, tile, self._out_start, None, self._tile_extent
                    )
                    self._filled = self._advance(tile, self._out_start, self._filled)
                    self._out_start += self._per_tile[0]

    def _in_start(self, out_start: int) -> int:
        """
        Input position of the start of the tile for outputs from `out_start`.
        """
        return input_slice(self.geometry, out_start, out_start + 1)[0][0]

    def _advance(self, tile: Tensor, out_start: int, filled: int) -> int:
        """
        Move `tile` (outputs from `out_start`, `filled` positions received) on to
        the next tile in place, keeping the input they share; returns its filled count.
        """
        shift = self._in_start(out_start + self._per_tile[0]) - self._in_start(out_start)
        keep = max(filled - shift, 0)
        tile[:, :, :keep] = tile[:, :, shift : shift + keep].clone()
        return keep

    @overload
    def result(self, *, return_indices: Literal[False] = False) -> Tensor: ...

    @overload
    def result(self, *, return_indices: Literal[True]) -> tuple[Tensor, Tensor]: ...

    @overload
    def result(self, *, return_indices: bool = False) -> Tensor | tuple[Tensor, Tensor]: ...

    def result(self, *, return_indices: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        """
        Pool all input received so far. The stream can keep receiving input afterwards.

        Args:
            return_indices: For max pooling, also return the winners' global
                output positions.

        Returns:
            As the pool's forward on the concatenated chunks (with
            `lengths=None`): values (B, C_out) or (B, C_out, k), plus int64
            indices (B, C_out[, k], 1) if `return_indices`; for a reduction,
            (B, C_out), or (B, C_out, Q) for attention with `queries=Q`, in at
            least float32. On the compute device.

        Raises:
            ValueError: If no input was received, the input is shorter than
                `geometry.min_size` and `pad_value` is None, it has fewer than
                `k` output positions, or `return_indices` is set for a
                reduction.
        """
        return self._result(return_indices, torch.compiler.is_compiling())

    @torch.compiler.disable
    def _result(self, return_indices: bool, compiling: bool) -> Tensor | tuple[Tensor, Tensor]:
        if return_indices and self.op != "max":
            raise ValueError("return_indices is only available for max pooling streams.")
        if self._tile is None:
            raise ValueError("The stream has received no input. Call update() first.")
        min_size = self.geometry.min_size[0]
        if self._length < min_size and self.pad_value is None:
            raise ValueError(
                f"The stream has {self._length} input positions, fewer than {min_size}, the "
                f"shortest input with an output position. Pass pad_value to the pool to pad "
                f"short inputs."
            )
        length = max(self._length, min_size)  # padded up with pad_value
        num_outputs = self.geometry.num_outputs(length)[0]
        topk = 1 if self.k is None else self.k
        if self.op == "max" and num_outputs < topk:
            raise ValueError(
                f"The stream has {num_outputs} output positions, but k={self.k}. Feed more "
                f"input, or lower k."
            )

        state = self._state
        # The last, partial tiles (more than one when a body pads its end by more
        # than the stride). Input past the end is padding: it reads as pad_value
        # (which matters only for an input shorter than min_size), and outputs
        # past the end are masked.
        last = self._tile.clone()
        runner = None
        filled, out_start = self._filled, self._out_start
        while num_outputs > out_start:
            last[:, :, filled:] = 0 if self.pad_value is None else self.pad_value
            end = length - self._in_start(out_start)
            with torch.no_grad():
                runner = runner or self._runner(last, compiling)
                state = self._fold(state, runner, last, out_start, num_outputs, end)
            filled = self._advance(last, out_start, filled)
            out_start += self._per_tile[0]
        assert state is not None

        if self.op != "max":
            B = self._tile.shape[0]
            counts = torch.full((B,), num_outputs, dtype=torch.int64, device=self._device)
            with torch.no_grad():
                return finish(self.op, state, counts)
        values, positions = state
        indices = positions.unsqueeze(-1)  # (B, C_out, k, 1)
        if self.k is None:
            values, indices = values.squeeze(2), indices.squeeze(2)
        if return_indices:
            return values, indices
        return values

    def _runner(self, xt: Tensor, compiling: bool) -> tuple[nn.Module, Callable[..., Tensor]]:
        """
        What to run on the tiles: the body or its traced graph, and the function
        that runs it (compiled or not). Resolved once per `update` or `result`
        call, as the pool does once per forward: the body may change in between.
        """
        _, _, _, _, graph = prepare(
            self.body, xt, self.geometry, self.strict, self.traced, None, None
        )
        target = self.body if graph is None else graph  # see functional._max_pool
        return target, body_runner(target, self.compile_options, compiling)

    def _fold(
        self,
        state: tuple[Tensor, ...] | None,
        runner: tuple[nn.Module, Callable[..., Tensor]],
        xt: Tensor,
        out_start: int,
        num_outputs: int | None,
        end: int,
    ) -> tuple[Tensor, ...]:
        """
        Run the body on the full tile `xt` for the outputs from `out_start` and
        fold them into `state`. Outputs at or past `num_outputs` (None: no
        limit) are left out; `end` is the input's end relative to the tile.
        """
        target, run = runner
        B = xt.shape[0]
        ends = None
        if self.traced:
            ends = torch.full((B, 1), end, dtype=torch.int64, device=self._device)
        # NOTE: a copy, because the body may write to its input in place, and the
        # next tile keeps part of this one.
        y = run_body(run, target, xt.clone(), self.geometry, ends)
        offset = out_start - self._in_start(out_start) // self.geometry.stride[0]
        y = y[:, :, offset : offset + self._per_tile[0]]
        positions = out_start + torch.arange(self._per_tile[0], device=self._device)
        invalid = torch.zeros(B, self._per_tile[0], dtype=torch.bool, device=self._device)
        if num_outputs is not None:
            invalid |= positions >= num_outputs  # (B, P)
        if self.op == "max":
            best = None if state is None else (state[0], state[1])
            k = 1 if self.k is None else self.k
            found = _tile_topk(y, (out_start,), invalid, k, (1,))
            return found if best is None else _merge_topk(best, found, k)
        partial = tile_partial(self.op, y.flatten(2), invalid)
        return partial if state is None else merge(self.op, [state, partial])
