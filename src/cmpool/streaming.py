"""
Streaming inference (design.md section 7): pool a 1D input that arrives in chunks.

The stream assembles full tiles from the chunks, runs the body on each tile as
soon as it is complete and folds the outputs into a running state (the top-k
winners, or a reduction partial). Only input not yet covered by a finished
tile is carried over, so device memory is about one tile whatever the stream's
length, and the body sees a single input shape.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from typing import Literal
from typing import overload

import torch
from torch import Tensor
from torch import nn

from cmpool._geometry import Geometry
from cmpool.functional import _body_runner
from cmpool.functional import _merge_topk
from cmpool.functional import _prepare
from cmpool.functional import _run_body
from cmpool.functional import _tile_size
from cmpool.reductions import ReduceOp
from cmpool.reductions import finish
from cmpool.reductions import merge
from cmpool.reductions import tile_partial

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
    The result agrees with the pool's forward on the concatenated input,
    whatever the chunk boundaries, up to floating point rounding.

    Args:
        body: The pool's body.
        geometry: Its (1D) geometry.
        op: "max" for (top-k) max pooling, else the reduction.
        k: For "max": None for global max, or the number of winners.
        strict, pad_value, tile_size, compile_options: As for the pool.
    """

    def __init__(
        self,
        body: nn.Module,
        *,
        geometry: Geometry,
        op: Literal["max"] | ReduceOp,
        k: int | None,
        strict: bool,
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
        self.pad_value = pad_value
        self.per_tile = geometry.outputs_per_tile(_tile_size(geometry, tile_size))
        self.tile_extent = geometry.input_extent(self.per_tile)[0]
        self.compile_options = compile_options
        param = next(body.parameters(), None)
        self._device = None if param is None else param.device
        self._length = 0  # input positions received
        self._out_start = 0  # first output position of the next tile
        self._tile: Tensor | None = None  # (B, C_in, tile_extent) buffer for the next tile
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
            shape = (*chunk.shape[:2], self.tile_extent)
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
        stride = self.geometry.stride[0]
        step = self.per_tile[0] * stride  # input positions from one tile's start to the next
        offset = self._length  # global input position of chunk[..., 0]
        self._length += chunk.shape[2]
        with torch.no_grad():
            while True:
                in_start = self._out_start * stride
                # NOTE: with stride > receptive field, the next tile can start
                # past the received input; `need` then skips the gap.
                need = in_start + self._filled - offset  # chunk position needed next
                if need >= chunk.shape[2]:
                    break
                n = min(chunk.shape[2] - need, self.tile_extent - self._filled)
                # NOTE: a blocking copy, so callers may reuse a (pinned) chunk buffer.
                tile[:, :, self._filled : self._filled + n].copy_(chunk[:, :, need : need + n])
                self._filled += n
                if self._filled == self.tile_extent:
                    self._state = self._fold(self._state, tile, None, compiling)
                    keep = max(self.tile_extent - step, 0)
                    tile[:, :, :keep] = tile[:, :, self.tile_extent - keep :].clone()
                    self._filled = keep
                    self._out_start += self.per_tile[0]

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
            (B, C_out) in at least float32. On the compute device.

        Raises:
            ValueError: If no input was received, the input is shorter than
                the receptive field and `pad_value` is None, it has fewer than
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
        receptive_field = self.geometry.receptive_field[0]
        if self._length < receptive_field and self.pad_value is None:
            raise ValueError(
                f"The stream has {self._length} input positions, fewer than the receptive field "
                f"{receptive_field}, so it has no output position. Pass pad_value to the pool "
                f"to pad short inputs."
            )
        num_outputs = self.geometry.num_outputs(max(self._length, receptive_field))[0]
        topk = 1 if self.k is None else self.k
        if self.op == "max" and num_outputs < topk:
            raise ValueError(
                f"The stream has {num_outputs} output positions, but k={self.k}. Feed more "
                f"input, or lower k."
            )

        state = self._state
        if num_outputs > self._out_start:
            # The last, partial tile. Input past the end is padding: it reads
            # as pad_value (which matters only for an input shorter than the
            # receptive field), and outputs past the end are masked.
            last = self._tile.clone()
            last[:, :, self._filled :] = 0 if self.pad_value is None else self.pad_value
            with torch.no_grad():
                state = self._fold(state, last, num_outputs, compiling)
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

    def _fold(
        self,
        state: tuple[Tensor, ...] | None,
        xt: Tensor,
        num_outputs: int | None,
        compiling: bool,
    ) -> tuple[Tensor, ...]:
        """
        Run the body on the full tile `xt` (starting at `self._out_start`) and
        fold its outputs into `state`. Outputs at or past `num_outputs` (None:
        no limit) are left out.
        """
        _prepare(self.body, xt, self.geometry, self.strict, None, None, self._device)
        run = _body_runner(self.body, self.compile_options, compiling)
        y = _run_body(run, self.body, xt, self.geometry, self.per_tile)
        B = xt.shape[0]
        positions = self._out_start + torch.arange(self.per_tile[0], device=self._device)
        invalid = torch.zeros(B, self.per_tile[0], dtype=torch.bool, device=self._device)
        if num_outputs is not None:
            invalid |= positions >= num_outputs  # (B, P)
        if self.op == "max":
            starts = torch.full((B, 1), self._out_start, dtype=torch.int64, device=self._device)
            raster = torch.ones(1, dtype=torch.int64, device=self._device)
            best = None if state is None else (state[0], state[1])
            return _merge_topk(best, y, starts, invalid, 1 if self.k is None else self.k, raster)
        partial = tile_partial(self.op, y.flatten(2), invalid)
        return partial if state is None else merge(self.op, [state, partial])
