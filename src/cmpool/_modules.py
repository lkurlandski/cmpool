"""
nn.Module wrappers around the functional core.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import Any

from torch import Tensor
from torch import nn

from cmpool import functional
from cmpool._analysis import analyze
from cmpool._analysis import forget
from cmpool._analysis import refresh
from cmpool._geometry import Geometry
from cmpool._reductions import ReduceOp
from cmpool._reductions import check_op
from cmpool._streaming import Stream
from cmpool._tiling import compute_device
from cmpool._validation import forget_probes
from cmpool._validation import probe
from cmpool.functional import Algorithm

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

__all__ = [
    "MaxPool",
    "Reduce",
]


class MaxPool(nn.Module):
    """
    Constant-memory global, top-k or adaptive-grid max pooling over `body`.

    See `cmpool.functional.max_pool`, including its limits and rough edges.

    Args:
        body: Valid body (see `cmpool.functional.max_pool`); registered as a submodule.
            Analyzed here, every time a pool is made: NOT DETECTED are changes
            made to it later (a layer's settings, a layer replaced inside a
            `@cmpool.local` module or with strict=False, a Python
            attribute `forward` branches on, including `self.training` with
            traced=False). Make a new pool after changing the body. See
            `cmpool.functional.max_pool`.
        geometry: Receptive field and stride of `body`. None infers them by
            static analysis, which runs here and raises if the body cannot be
            proven valid. If given, they must match the inferred ones.
        strict: If False, allow operations static analysis cannot follow and
            check the body with empirical probes instead (see
            `cmpool.functional.max_pool`); `geometry` is then required.
        traced: Run the body as its traced graph instead of calling it.
            Required for bodies that pad and for dropout in train mode; the
            graph is a snapshot, as with `torch.jit.trace`, with rough edges
            cmpool cannot detect (settings changed after construction are
            ignored; side effects in `forward` run only once). See
            `cmpool.functional.max_pool` for the full list.
        k: None for global max pooling, or the number of largest values to
            keep per channel (sorted descending).
        output_size: None for global pooling, or the adaptive grid size, an
            int or one int per spatial dim. Cannot be combined with `k`.
        pad_value: Pad samples too short to have an output position with this
            value, which the input's dtype must be able to hold. If None, such samples raise.
        tile_size: Tile size in input elements per spatial dim. None picks a
            default.
        compile_options: None (compile the body when the caller is
            compiled), a dict of `torch.compile` options (always compile), or
            False (never). See `cmpool.functional.max_pool`, including the
            note on batch sizes.
        algorithm: "windows" (default) or "tiles": how the pool saves
            memory when gradients are needed. "windows" reruns the body on
            each winner's receptive field (fast while B * C_out * K windows
            are small); "tiles" checkpoints each tile like `Reduce` (memory
            one tile's activations, for wide bodies with large receptive
            fields). See `cmpool.functional.max_pool`.
        process_group: None, or a `torch.distributed` group whose ranks split
            the tiles of each input: every rank passes the same whole input and
            gets the full result, and gradients are exact once averaged over
            the ranks (`DistributedDataParallel` does). See
            `cmpool.functional.max_pool`, including what it cannot detect. A
            pool with a group cannot be deep-copied or pickled whole (its
            `state_dict` can) and does not stream.
    """

    def __init__(
        self,
        body: nn.Module,
        *,
        geometry: Geometry | None = None,
        strict: bool = True,
        traced: bool = False,
        k: int | None = None,
        output_size: int | Sequence[int] | None = None,
        pad_value: float | None = None,
        tile_size: int | Sequence[int] | None = None,
        compile_options: dict[str, Any] | bool | None = None,
        algorithm: Algorithm = "windows",
        process_group: ProcessGroup | None = None,
    ) -> None:
        super().__init__()
        self.body = body
        self.geometry = _analyze_again(body, geometry, strict, traced)
        self.strict = strict
        self.traced = traced
        self.k = k
        self.output_size = output_size
        self.pad_value = pad_value
        self.tile_size = tile_size
        self.compile_options = compile_options
        self.algorithm = algorithm
        self.process_group = process_group

    def forward(
        self,
        x: Tensor,
        *,
        lengths: Tensor | None = None,
        return_indices: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """
        Args:
            x: (B, C_in, *N) on any device.
            lengths: (B,) for 1D or (B, ndim) valid extents. None means full.
            return_indices: Also return winner positions, (B, C_out, ndim),
                (B, C_out, k, ndim) for top-k, or (B, C_out, *output_size, ndim)
                for a grid, int64.

        Returns:
            (B, C_out) values, (B, C_out, k) for top-k, or
            (B, C_out, *output_size) for a grid, plus indices if `return_indices`.
        """
        return functional.max_pool(
            self.body,
            x,
            geometry=self.geometry,
            strict=self.strict,
            traced=self.traced,
            k=self.k,
            output_size=self.output_size,
            lengths=lengths,
            pad_value=self.pad_value,
            tile_size=self.tile_size,
            compile_options=self.compile_options,
            algorithm=self.algorithm,
            process_group=self.process_group,
            return_indices=return_indices,
        )

    def stream(self, *, lengths: Tensor | None = None) -> Stream:
        """
        Start streaming inference over an input that arrives in chunks along its
        first spatial dim: pieces of a sequence, rows of images or slices of volumes.

        Args:
            lengths: Full size of each sample, known before the input arrives:
                (B,) for 1D or (B, ndim), as in `forward`. None means that all
                samples are as large as the input that arrives. Required for
                batches of samples of different sizes and for `output_size`,
                whose bins depend on the size. With it, `result` raises until
                the longest sample has arrived in full.

        Returns:
            A `cmpool.Stream`: feed it with `stream.update(chunk)`,
            then `stream.result(return_indices=...)` gives what `forward`
            would on the concatenated chunks. Runs under no_grad. Its memory
            does not depend on the size along the first spatial dim, but grows
            with the others; fewer tile rows (`tile_size`) shrink it.

        Raises:
            ValueError: For `output_size` without `lengths`, malformed `lengths`,
                or a pool with a process_group.
        """
        _check_no_group(self.process_group)
        return Stream(
            self.body,
            geometry=self.geometry,
            op="max",
            k=self.k,
            output_size=self.output_size,
            lengths=lengths,
            strict=self.strict,
            traced=self.traced,
            pad_value=self.pad_value,
            tile_size=self.tile_size,
            compile_options=self.compile_options,
        )

    def check(self, x: Tensor) -> None:
        """
        Run the empirical probes on `x` now: output shape, receptive field,
        tiling equivalence, batch independence and determinism.

        Useful in tests, and the only check of `@cmpool.local` declarations
        and of random tensors made from constants.
        With `strict=False` or forward hooks the probes also run by themselves
        on the first forward. Probes are evidence, not proof: behavior that depends on the
        data can pass them; `cmpool.verify` compares against the reference.

        Args:
            x: (B, C_in, *N) real input, at least `geometry.min_size` in every
                spatial dim. With traced=True the probes run the traced graph.

        Raises:
            ValueError: If a probe fails, or if `x` is too small to probe.
        """
        _check(self.body, self.geometry, x, self.traced)

    def extra_repr(self) -> str:
        return (
            f"geometry={self.geometry}, k={self.k}, output_size={self.output_size}, "
            f"pad_value={self.pad_value}, tile_size={self.tile_size}"
            + (", traced=True" if self.traced else "")
            + (f", algorithm={self.algorithm!r}" if self.algorithm != "windows" else "")
        )


class Reduce(nn.Module):
    """
    Dense reduction (sum, mean, logsumexp or attention pooling) over `body` in
    near-constant memory. See `cmpool.functional.reduce`, including what it
    cannot detect.

    Args:
        body: Valid body (see `cmpool.functional.max_pool`); registered as a submodule.
        op: "sum", "mean", "logsumexp", or a `cmpool.AttentionPool(C_out)`,
            which is registered as a submodule.
        geometry, strict, traced, pad_value, tile_size, compile_options: As
            for `cmpool.MaxPool`.
        process_group: As for `cmpool.MaxPool`.
    """

    def __init__(
        self,
        body: nn.Module,
        *,
        op: ReduceOp = "mean",
        geometry: Geometry | None = None,
        strict: bool = True,
        traced: bool = False,
        pad_value: float | None = None,
        tile_size: int | Sequence[int] | None = None,
        compile_options: dict[str, Any] | bool | None = None,
        process_group: ProcessGroup | None = None,
    ) -> None:
        super().__init__()
        check_op(op)
        self.body = body
        self.op = op
        self.geometry = _analyze_again(body, geometry, strict, traced)
        self.strict = strict
        self.traced = traced
        self.pad_value = pad_value
        self.tile_size = tile_size
        self.compile_options = compile_options
        self.process_group = process_group

    def forward(self, x: Tensor, *, lengths: Tensor | None = None) -> Tensor:
        """
        Args:
            x: (B, C_in, *N) on any device.
            lengths: (B,) for 1D or (B, ndim) valid extents. None means full.

        Returns:
            (B, C_out), or (B, C_out, Q) for a `cmpool.AttentionPool` with
            `queries=Q`; float32 (float64 for a float64 body).
        """
        return functional.reduce(
            self.body,
            x,
            op=self.op,
            geometry=self.geometry,
            strict=self.strict,
            traced=self.traced,
            lengths=lengths,
            pad_value=self.pad_value,
            tile_size=self.tile_size,
            compile_options=self.compile_options,
            process_group=self.process_group,
        )

    def stream(self, *, lengths: Tensor | None = None) -> Stream:
        """
        Start streaming inference over an input that arrives in chunks. See `cmpool.MaxPool.stream`.
        """
        _check_no_group(self.process_group)
        return Stream(
            self.body,
            geometry=self.geometry,
            op=self.op,
            k=None,
            output_size=None,
            lengths=lengths,
            strict=self.strict,
            traced=self.traced,
            pad_value=self.pad_value,
            tile_size=self.tile_size,
            compile_options=self.compile_options,
        )

    def check(self, x: Tensor) -> None:
        """
        Run the empirical probes on `x` now. See `cmpool.MaxPool.check`.
        """
        op = self.op if isinstance(self.op, nn.Module) else None
        _check(self.body, self.geometry, x, self.traced, op)

    def extra_repr(self) -> str:
        op = f"op={self.op!r}, " if isinstance(self.op, str) else ""  # else a listed submodule
        return (
            f"{op}geometry={self.geometry}, pad_value={self.pad_value}, tile_size={self.tile_size}"
            + (", traced=True" if self.traced else "")
        )


def _analyze_again(
    body: nn.Module, geometry: Geometry | None, strict: bool, traced: bool
) -> Geometry:
    """
    The geometry of a new pool's body. The body may have changed since an earlier
    pool or call analyzed or probed it, so nothing cached is used.
    """
    if isinstance(body, nn.Module):  # else `analyze` raises
        forget(body)
        forget_probes(body)
    return analyze(body, geometry=geometry, strict=strict, traced=traced).geometry


def _check_no_group(process_group: ProcessGroup | None) -> None:
    if process_group is not None:
        raise ValueError(
            "Streaming does not support process_group: a stream runs on one device. Make a pool "
            "of the same body without process_group."
        )


def _check(
    body: nn.Module, geometry: Geometry, x: Tensor, traced: bool, op: nn.Module | None = None
) -> None:
    device = compute_device(body, x, op)
    graph = None
    if traced:  # probe what the pool runs: the traced graph, refreshed as in a forward
        graph = refresh(body, analyze(body, ndim=geometry.ndim, traced=True)).graph
    if not probe(body, geometry, x, device=device, graph=graph):
        raise ValueError(
            f"Input of shape {tuple(x.shape)} is too small to probe: it needs at least one "
            f"sample and {list(geometry.min_size)} positions per spatial dim."
        )
