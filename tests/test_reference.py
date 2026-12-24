"""Sanity tests for the naive reference implementation.

The reference is the oracle for everything else, so these tests check it
against plain PyTorch where possible.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn import functional as F

import cmpool
from cmpool import Geometry
from cmpool._reference import normalize_lengths
from cmpool._reference import reference_max_pool


def _conv1d() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv1d(3, 4, 5, stride=2), nn.ReLU(), nn.Conv1d(4, 6, 3)).double()


def test_matches_amax_full_length() -> None:
    body = _conv1d()
    x = torch.randn(2, 3, 50, dtype=torch.float64)
    v, i = reference_max_pool(body, x)
    out = body(x)  # (B, C_out, M)
    assert torch.equal(v, out.amax(dim=2))
    assert i.shape == (2, 6, 1) and i.dtype == torch.int64
    assert torch.equal(i[..., 0], out.argmax(dim=2))


def test_lengths_crop_each_sample() -> None:
    body = _conv1d()
    x = torch.randn(3, 3, 60, dtype=torch.float64)
    lengths = torch.tensor([60, 20, 9])
    v, i = reference_max_pool(body, x, lengths=lengths)
    for b, n in enumerate(lengths.tolist()):
        out = body(x[b : b + 1, :, :n])
        assert torch.equal(v[b], out[0].amax(dim=1))
        assert torch.equal(i[b, :, 0], out[0].argmax(dim=1))


@pytest.mark.parametrize(
    ("ndim", "output_size"), [(1, (1,)), (1, (7,)), (1, (40,)), (2, (3, 5)), (3, (2, 3, 4))]
)
def test_grid_matches_torch_adaptive_max_pool(ndim, output_size) -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 3, *[11, 9, 7][:ndim], dtype=torch.float64)
    pool = {1: F.adaptive_max_pool1d, 2: F.adaptive_max_pool2d, 3: F.adaptive_max_pool3d}[ndim]
    v, i = reference_max_pool(nn.Identity(), x, output_size=output_size)
    tv, ti = pool(x, output_size, return_indices=True)
    assert torch.equal(v, tv)
    flat = torch.zeros_like(ti)
    for d, n in enumerate(x.shape[2:]):
        flat = flat * n + i[..., d]
    assert torch.equal(flat, ti)


def test_short_sample_raises_unless_padded() -> None:
    body = _conv1d()  # R = 9
    g = Geometry.chain([Geometry.conv(5, 2), Geometry.conv(3)])
    assert g.receptive_field == (9,)
    x = torch.randn(2, 3, 20, dtype=torch.float64)
    lengths = torch.tensor([20, 4])
    with pytest.raises(ValueError, match="pad_value"):
        reference_max_pool(body, x, lengths=lengths, geometry=g)
    v, _ = reference_max_pool(body, x, lengths=lengths, pad_value=0.0, geometry=g)
    padded = torch.zeros(1, 3, 9, dtype=torch.float64)
    padded[..., :4] = x[1:2, :, :4]
    assert torch.equal(v[1], body(padded)[0, :, 0])


def test_ties_go_to_earliest_position() -> None:
    x = torch.tensor([[[1.0, 3.0, 3.0, 2.0, 3.0]]])  # (1, 1, 5)
    _, i = reference_max_pool(nn.Identity(), x)
    assert i.tolist() == [[[1]]]
    v, i = reference_max_pool(nn.Identity(), x, k=3)
    assert v.tolist() == [[[3.0, 3.0, 3.0]]]
    assert i[..., 0].tolist() == [[[1, 2, 4]]]


def test_topk_sorted_and_too_few_raises() -> None:
    body = _conv1d()
    x = torch.randn(2, 3, 40, dtype=torch.float64)
    v, i = reference_max_pool(body, x, k=4)
    assert v.shape == (2, 6, 4) and i.shape == (2, 6, 4, 1)
    assert bool((v[..., :-1] >= v[..., 1:]).all())
    out = body(x)
    assert torch.equal(v, out.topk(4, dim=2).values)
    with pytest.raises(ValueError, match="at least"):
        reference_max_pool(body, x[..., :12], k=4)  # 12 -> 2 outputs


def test_2d_indices_unravel_in_raster_order() -> None:
    torch.manual_seed(1)
    body = nn.Conv2d(2, 3, (3, 2), stride=(1, 2)).double()
    x = torch.randn(2, 2, 9, 11, dtype=torch.float64)
    v, i = reference_max_pool(body, x, lengths=torch.tensor([[9, 11], [6, 7]]))
    assert i.shape == (2, 3, 2)
    for b, (h, w) in enumerate([(9, 11), (6, 7)]):
        out = body(x[b : b + 1, :, :h, :w])[0]  # (C, h', w')
        for c in range(3):
            assert v[b, c] == out[c, i[b, c, 0], i[b, c, 1]]
            assert v[b, c] == out[c].max()


def test_gradients_flow() -> None:
    body = _conv1d()
    x = torch.randn(2, 3, 30, dtype=torch.float64, requires_grad=True)
    v, _ = reference_max_pool(body, x, k=2)
    v.sum().backward()
    assert x.grad is not None and bool((x.grad != 0).any())
    assert all(p.grad is not None for p in body.parameters())


def test_normalize_lengths() -> None:
    x = torch.zeros(2, 1, 5, 7)
    assert normalize_lengths(None, x).tolist() == [[5, 7], [5, 7]]
    assert normalize_lengths(torch.tensor([[1, 2], [5, 7]]), x).tolist() == [[1, 2], [5, 7]]
    with pytest.raises(ValueError):
        normalize_lengths(torch.tensor([3, 4]), x)  # 1-D lengths for 2-D input
    with pytest.raises(ValueError):
        normalize_lengths(torch.tensor([[6, 1], [1, 1]]), x)
    x1 = torch.zeros(2, 1, 5)
    assert normalize_lengths(torch.tensor([2, 5]), x1).tolist() == [[2], [5]]


@pytest.mark.parametrize("lengths", [[20.9, 30.2], [20.0, 30.0], [True, True]])
def test_lengths_must_be_integers(lengths: list) -> None:
    pool = cmpool.MaxPool(nn.Conv1d(2, 3, 3))
    given = torch.tensor(lengths)
    with pytest.raises(ValueError, match="lengths must be integers"):
        pool(torch.randn(2, 2, 40), lengths=given)
    with pytest.raises(ValueError, match="lengths must be integers"):
        pool.stream(lengths=given)
