"""Equivalence of the constant-memory max pool with the naive reference."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch import Tensor
from torch import nn

from cmpool import Geometry
from cmpool._reference import reference_max_pool
from cmpool.functional import max_pool

# Each layer: (kernel_size, stride, dilation).
_layer = st.tuples(st.integers(1, 5), st.integers(1, 3), st.integers(1, 2))


def _body(layers: list[tuple[int, int, int]], c_in: int, seed: int, ndim: int = 1) -> nn.Module:
    """
    Unpadded conv stack with Tanh in between (Tanh, not ReLU, so outputs have no ties).
    """
    conv = {1: nn.Conv1d, 2: nn.Conv2d}[ndim]
    torch.manual_seed(seed)
    modules: list[nn.Module] = []
    channels = c_in
    for i, (k, s, d) in enumerate(layers):
        out = 3 + i
        modules += [conv(channels, out, k, stride=s, dilation=d), nn.Tanh()]
        channels = out
    return nn.Sequential(*modules[:-1]).double()


def _geometry(layers: list[tuple[int, int, int]], ndim: int = 1) -> Geometry:
    return Geometry.chain([Geometry.conv(k, s, d, ndim=ndim) for k, s, d in layers])


def _grads(body: nn.Module, x: Tensor, values: Tensor) -> list[Tensor]:
    torch.manual_seed(123)
    weights = torch.randn_like(values)
    params = [x, *body.parameters()]
    return list(torch.autograd.grad((values * weights).sum(), params))


def _assert_matches_reference(body: nn.Module, x: Tensor, geometry: Geometry, **kwargs) -> None:
    tile_size = kwargs.pop("tile_size", None)
    x = x.detach().requires_grad_()
    v, i = max_pool(body, x, geometry=geometry, tile_size=tile_size, return_indices=True, **kwargs)
    rv, ri = reference_max_pool(body, x, geometry=geometry, **kwargs)
    assert torch.equal(i, ri)
    torch.testing.assert_close(v, rv, rtol=0, atol=1e-12)
    for g, rg in zip(_grads(body, x, v), _grads(body, x, rv), strict=True):
        torch.testing.assert_close(g, rg, rtol=0, atol=1e-12)


################################################################################
# Equivalence
################################################################################


@given(
    layers=st.lists(_layer, min_size=1, max_size=3),
    batch=st.integers(1, 3),
    extra=st.integers(0, 60),
    tile_size=st.integers(1, 80),
    seed=st.integers(0, 2**16),
    data=st.data(),
)
def test_matches_reference_1d(layers, batch, extra, tile_size, seed, data) -> None:
    geometry = _geometry(layers)
    r = geometry.receptive_field[0]
    n = r + extra
    lengths = data.draw(st.lists(st.integers(r, n), min_size=batch, max_size=batch))
    body = _body(layers, 2, seed)
    torch.manual_seed(seed)
    x = torch.randn(batch, 2, n, dtype=torch.float64)
    _assert_matches_reference(body, x, geometry, lengths=torch.tensor(lengths), tile_size=tile_size)


@given(
    layers=st.lists(_layer, min_size=1, max_size=2),
    extra=st.tuples(st.integers(0, 12), st.integers(0, 12)),
    tile_size=st.tuples(st.integers(1, 20), st.integers(1, 20)),
    seed=st.integers(0, 2**16),
    data=st.data(),
)
def test_matches_reference_2d(layers, extra, tile_size, seed, data) -> None:
    geometry = _geometry(layers, ndim=2)
    size = tuple(r + e for r, e in zip(geometry.receptive_field, extra, strict=True))
    lengths = [
        [data.draw(st.integers(r, s)) for r, s in zip(geometry.receptive_field, size, strict=True)]
        for _ in range(2)
    ]
    body = _body(layers, 2, seed, ndim=2)
    torch.manual_seed(seed)
    x = torch.randn(2, 2, *size, dtype=torch.float64)
    _assert_matches_reference(body, x, geometry, lengths=torch.tensor(lengths), tile_size=tile_size)


@pytest.mark.parametrize("tile_size", [1, 7, 9, 10, 23, 64, 1000, None])
def test_tile_size_does_not_change_results(tile_size) -> None:
    layers = [(5, 2, 1), (3, 1, 2)]
    body = _body(layers, 2, 0)
    x = torch.randn(2, 2, 101, dtype=torch.float64)
    v, i = max_pool(body, x, geometry=_geometry(layers), return_indices=True)
    tv, ti = max_pool(body, x, geometry=_geometry(layers), tile_size=tile_size, return_indices=True)
    assert torch.equal(ti, i)
    assert torch.equal(tv, v)


def test_returns_values_only_by_default() -> None:
    layers = [(3, 1, 1)]
    out = max_pool(_body(layers, 2, 0), torch.randn(2, 2, 20).double(), geometry=_geometry(layers))
    assert isinstance(out, Tensor)
    assert out.shape == (2, 3)


################################################################################
# Ties
################################################################################


def _identity_body(ndim: int) -> nn.Module:
    conv = {1: nn.Conv1d, 2: nn.Conv2d}[ndim](1, 1, 1, bias=False).double()
    nn.init.ones_(conv.weight)
    return conv


def test_ties_go_to_earliest_position_across_tiles() -> None:
    x = torch.zeros(1, 1, 30, dtype=torch.float64)
    x[..., [4, 12, 25]] = 1.0
    for tile_size in [1, 3, 5, 13, 30]:
        _, i = max_pool(
            _identity_body(1), x, geometry=Geometry(1), tile_size=tile_size, return_indices=True
        )
        assert i.tolist() == [[[4]]]


def test_ties_follow_raster_order_in_2d() -> None:
    # (0, 5) is earlier in raster order than (1, 0), but with 4x4 tiles it lies
    # in a later tile: tile (0, 1) comes after tile (0, 0).
    x = torch.zeros(1, 1, 8, 8, dtype=torch.float64)
    x[0, 0, 1, 0] = 1.0
    x[0, 0, 0, 5] = 1.0
    _, i = max_pool(
        _identity_body(2), x, geometry=Geometry((1, 1)), tile_size=4, return_indices=True
    )
    assert i.tolist() == [[[0, 5]]]


################################################################################
# Lengths and padding
################################################################################


def test_short_sample_raises_without_pad_value() -> None:
    layers = [(5, 2, 1), (3, 1, 1)]  # R = 9
    x = torch.randn(2, 2, 30, dtype=torch.float64)
    with pytest.raises(ValueError, match=r"Sample 1 .* pad_value"):
        max_pool(_body(layers, 2, 0), x, geometry=_geometry(layers), lengths=torch.tensor([30, 8]))


@pytest.mark.parametrize("n", [3, 30])
def test_pad_value_matches_reference(n) -> None:
    # n=3: the whole input is shorter than the receptive field.
    layers = [(5, 2, 1), (3, 1, 1)]  # R = 9
    torch.manual_seed(0)
    x = torch.randn(3, 2, n, dtype=torch.float64)
    lengths = torch.tensor([n, 2, min(n, 9)])
    _assert_matches_reference(
        _body(layers, 2, 0), x, _geometry(layers), lengths=lengths, pad_value=0.5, tile_size=4
    )


def test_pad_value_matches_reference_2d() -> None:
    layers = [(3, 1, 1), (2, 2, 1)]  # R = 4
    torch.manual_seed(0)
    x = torch.randn(3, 2, 10, 7, dtype=torch.float64)
    lengths = torch.tensor([[10, 7], [2, 7], [9, 1]])
    _assert_matches_reference(
        _body(layers, 2, 0, ndim=2),
        x,
        _geometry(layers, ndim=2),
        lengths=lengths,
        pad_value=-1.0,
        tile_size=3,
    )


################################################################################
# Inputs and devices
################################################################################


def test_memory_mapped_input(tmp_path) -> None:
    layers = [(5, 2, 1), (3, 1, 1)]
    body = _body(layers, 2, 0)
    data = np.random.default_rng(0).standard_normal((2, 2, 300))
    mm = np.memmap(tmp_path / "x.bin", dtype=np.float64, mode="w+", shape=data.shape)
    mm[:] = data
    mm.flush()
    x = torch.from_numpy(
        np.memmap(tmp_path / "x.bin", dtype=np.float64, mode="r+", shape=data.shape)
    )
    v, i = max_pool(body, x, geometry=_geometry(layers), tile_size=50, return_indices=True)
    rv, ri = reference_max_pool(body, torch.from_numpy(data))
    assert torch.equal(i, ri)
    torch.testing.assert_close(v, rv, rtol=0, atol=1e-12)


@pytest.mark.gpu
def test_host_input_with_gpu_body() -> None:
    layers = [(5, 2, 1), (3, 1, 1)]
    body = _body(layers, 2, 0).cuda()
    x = torch.randn(2, 2, 300, dtype=torch.float64).pin_memory().requires_grad_()
    v, i = max_pool(body, x, geometry=_geometry(layers), tile_size=50, return_indices=True)
    assert v.device.type == "cuda" and i.device.type == "cuda"
    rv, ri = reference_max_pool(body, x)
    assert torch.equal(i, ri)
    torch.testing.assert_close(v, rv)
    (gx,) = torch.autograd.grad(v.sum(), x)
    (rgx,) = torch.autograd.grad(rv.sum(), x)
    assert gx.device.type == "cpu"
    torch.testing.assert_close(gx, rgx)


################################################################################
# Errors
################################################################################


def test_geometry_is_required() -> None:
    with pytest.raises(ValueError, match="geometry is required"):
        max_pool(nn.Identity(), torch.randn(1, 1, 10))


def test_wrong_geometry_raises() -> None:
    layers = [(5, 2, 1)]
    with pytest.raises(ValueError, match="predicts"):
        max_pool(_body(layers, 2, 0), torch.randn(1, 2, 50).double(), geometry=Geometry(5, 1))


@pytest.mark.parametrize("module", [nn.BatchNorm1d(2), nn.Dropout(0.1)])
def test_train_mode_module_raises(module) -> None:
    body = nn.Sequential(nn.Conv1d(2, 2, 3), module)
    with pytest.raises(ValueError, match=r"body\.1 .* train mode"):
        max_pool(body, torch.randn(2, 2, 20), geometry=Geometry(3))
    body.eval()
    max_pool(body, torch.randn(2, 2, 20), geometry=Geometry(3))
