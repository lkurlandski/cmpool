"""Tests of the shared runtime that the pools' equivalence tests do not pin down."""

from __future__ import annotations

import torch
from torch import Tensor
from torch import nn

from cmpool import Geometry
from cmpool._tiling import compute_device
from cmpool._tiling import resolve_tile_size


def test_default_tile_size_grows_with_dims_and_halo() -> None:
    assert resolve_tile_size(Geometry(5, 2), None) == (2**20,)
    assert resolve_tile_size(Geometry((5, 5), (2, 2)), None) == (1536, 1536)
    assert resolve_tile_size(Geometry((5,) * 3, (2,) * 3), None) == (352,) * 3
    # A side is at least 4 halos (R - S) and at least R.
    assert resolve_tile_size(Geometry((1000, 5), (8, 2)), None) == (3968, 1536)
    assert resolve_tile_size(Geometry((400,) * 3, (400,) * 3), None) == (400,) * 3
    assert resolve_tile_size(Geometry(5, 2), 40) == 40


class _WithBuffer(nn.Module):
    def __init__(self, device: str) -> None:
        super().__init__()
        self.scale: Tensor
        self.register_buffer("scale", torch.ones(1, device=device))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.scale


def test_compute_device_is_the_body_tensors_else_the_input() -> None:
    x = torch.zeros(1, 1, 4, device="meta")
    assert compute_device(nn.Conv1d(1, 1, 1), x) == torch.device("cpu")  # a parameter
    assert compute_device(_WithBuffer("cpu"), x) == torch.device("cpu")  # a buffer
    assert compute_device(nn.ReLU(), x) == torch.device("meta")  # no tensors: the input's
