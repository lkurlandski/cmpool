"""Tests for the nn.Module wrappers."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from cmpool import Geometry
from cmpool import MaxPool
from cmpool.functional import max_pool


def _body() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv1d(2, 4, 5, stride=2), nn.Tanh(), nn.Conv1d(4, 3, 3)).double()


_GEOMETRY = Geometry(9, 2)


def test_max_pool_module_matches_functional() -> None:
    body = _body()
    pool = MaxPool(body, geometry=_GEOMETRY, tile_size=20)
    x = torch.randn(2, 2, 100, dtype=torch.float64)
    lengths = torch.tensor([100, 40])
    v, i = pool(x, lengths=lengths, return_indices=True)
    rv, ri = max_pool(body, x, geometry=_GEOMETRY, lengths=lengths, return_indices=True)
    assert torch.equal(i, ri)
    assert torch.equal(v, rv)


def test_max_pool_module_state_dict_holds_only_body() -> None:
    body = _body()
    pool = MaxPool(body, geometry=_GEOMETRY)
    assert set(pool.state_dict()) == {f"body.{k}" for k in body.state_dict()}


def test_max_pool_module_requires_geometry() -> None:
    with pytest.raises(ValueError, match="geometry is required"):
        MaxPool(_body())
