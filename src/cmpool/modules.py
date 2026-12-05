"""
nn.Module wrappers around the functional core.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from torch import Tensor
from torch import nn

from cmpool import functional
from cmpool._geometry import Geometry

__all__ = [
    "MaxPool",
]


class MaxPool(nn.Module):
    """
    Constant-memory global max pooling over `body`. See `cmpool.functional.max_pool`.

    Args:
        body: Valid body (body-validation.md); registered as a submodule.
        geometry: Receptive field and stride of `body`. Required for now.
        pad_value: Pad samples shorter than the receptive field with this
            value. If None, such samples raise.
        tile_size: Tile size in input elements per spatial dim. None picks a
            default.
        compile_options: None (compile the body when the caller is
            compiled), a dict of `torch.compile` options (always compile), or
            False (never). See `cmpool.functional.max_pool`, including the
            note on batch sizes.
    """

    def __init__(
        self,
        body: nn.Module,
        *,
        geometry: Geometry | None = None,
        pad_value: float | None = None,
        tile_size: int | Sequence[int] | None = None,
        compile_options: dict[str, Any] | bool | None = None,
    ) -> None:
        super().__init__()
        if geometry is None:
            raise ValueError(
                "geometry is required for now: pass geometry=cmpool.Geometry(receptive_field, "
                "stride). Inference from the body arrives with static analysis."
            )
        self.body = body
        self.geometry = geometry
        self.pad_value = pad_value
        self.tile_size = tile_size
        self.compile_options = compile_options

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
            return_indices: Also return winner positions, (B, C_out, ndim) int64.

        Returns:
            (B, C_out) values, plus indices if `return_indices`.
        """
        return functional.max_pool(
            self.body,
            x,
            geometry=self.geometry,
            lengths=lengths,
            pad_value=self.pad_value,
            tile_size=self.tile_size,
            compile_options=self.compile_options,
            return_indices=return_indices,
        )

    def extra_repr(self) -> str:
        return f"geometry={self.geometry}, pad_value={self.pad_value}, tile_size={self.tile_size}"
