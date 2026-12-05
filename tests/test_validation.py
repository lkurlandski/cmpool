"""Tests for body validation (verify)."""

from __future__ import annotations

import torch
from torch import Tensor
from torch import nn

import cmpool
from cmpool import Geometry
from cmpool import MaxPool
from cmpool import verify

_GEOMETRY = Geometry(9, 2)


def _body() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv1d(2, 4, 5, stride=2), nn.Tanh(), nn.Conv1d(4, 3, 3)).double()


@cmpool.local(receptive_field=9, stride=2)
class _GlobalMean(nn.Module):
    """
    Invalid body, falsely declared local: adds the mean over all positions, so
    tiles see different values.
    """

    def __init__(self) -> None:
        super().__init__()
        self.body = _body()

    def forward(self, x: Tensor) -> Tensor:
        y = self.body(x)
        return y + y.mean(dim=2, keepdim=True)


def test_verify_accepts_valid_pool() -> None:
    pool = MaxPool(_body(), geometry=_GEOMETRY, tile_size=20, pad_value=0.0)
    x = torch.randn(3, 2, 120, dtype=torch.float64, requires_grad=True)
    report = verify(pool, x, lengths=torch.tensor([120, 50, 4]))
    assert report.ok
    assert report.index_mismatches == 0
    assert report.max_value_err < 1e-12 and report.max_grad_err < 1e-12


def test_verify_reports_non_local_body() -> None:
    pool = MaxPool(_GlobalMean(), geometry=_GEOMETRY, tile_size=20)
    report = verify(pool, torch.randn(2, 2, 120, dtype=torch.float64))
    assert not report.ok
    assert report.max_value_err > 1e-3


def test_verify_leaves_grads_untouched() -> None:
    body = _body()
    verify(MaxPool(body, geometry=_GEOMETRY), torch.randn(2, 2, 50, dtype=torch.float64))
    assert all(p.grad is None for p in body.parameters())
