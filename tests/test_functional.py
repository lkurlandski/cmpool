"""Equivalence of the constant-memory max pool with the naive reference."""

from __future__ import annotations

import contextlib
import copy
import math
import subprocess
import sys
from collections.abc import Callable
from collections.abc import Generator
from contextlib import contextmanager
from functools import partial
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch import Tensor
from torch import nn
from torch._dynamo.testing import CompileCounter
from torch.utils.checkpoint import set_checkpoint_debug_enabled

import cmpool
from cmpool import AttentionPool
from cmpool import Geometry
from cmpool import MaxPool
from cmpool import Reduce
from cmpool._geometry import input_extent
from cmpool._geometry import outputs_per_tile
from cmpool._reference import reference_max_pool
from cmpool.functional import Algorithm
from cmpool.functional import max_pool
from cmpool.functional import reduce

# Each layer: (kernel_size, stride, dilation).
_layer = st.tuples(st.integers(1, 5), st.integers(1, 3), st.integers(1, 2))


def _body(layers: list[tuple[int, int, int]], c_in: int, seed: int, ndim: int = 1) -> nn.Module:
    """
    Unpadded conv stack with Tanh in between (Tanh, not ReLU, so outputs have no ties).
    """
    conv = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}[ndim]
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


def _draw_mode(data, geometry: Geometry, lengths: list) -> dict:
    """
    Keyword arguments for global max, top-k (a k that every sample has enough
    output positions for) or an adaptive grid (possibly finer than the outputs).
    """
    fewest = min(math.prod(geometry.num_outputs(n)) for n in lengths)
    k = st.none() | st.integers(1, min(fewest, 6))
    grid = st.tuples(*[st.integers(1, 6)] * geometry.ndim)
    return data.draw(st.builds(dict, k=k) | st.builds(dict, output_size=grid), label="mode")


_ALGORITHMS: list[Algorithm] = ["windows", "tiles"]


def _assert_matches_reference(body: nn.Module, x: Tensor, geometry: Geometry, **kwargs) -> None:
    """
    Values, winner indices and gradients of both algorithms against the reference.
    """
    tile_size = kwargs.pop("tile_size", None)
    x = x.detach().requires_grad_()
    rv, ri = reference_max_pool(body, x, geometry=geometry, **kwargs)
    rgrads = _grads(body, x, rv)
    for algorithm in _ALGORITHMS:
        v, i = max_pool(
            body, x, geometry=geometry, tile_size=tile_size, algorithm=algorithm,
            return_indices=True, **kwargs,
        )  # fmt: skip
        assert torch.equal(i, ri), algorithm
        torch.testing.assert_close(v, rv, rtol=0, atol=1e-12)
        for g, rg in zip(_grads(body, x, v), rgrads, strict=True):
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
    mode = _draw_mode(data, geometry, lengths)
    _assert_matches_reference(
        body, x, geometry, **mode, lengths=torch.tensor(lengths), tile_size=tile_size
    )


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
    mode = _draw_mode(data, geometry, lengths)
    _assert_matches_reference(
        body, x, geometry, **mode, lengths=torch.tensor(lengths), tile_size=tile_size
    )


@given(
    layers=st.lists(st.tuples(st.integers(1, 3), st.integers(1, 2), st.just(1)), max_size=2),
    extra=st.tuples(st.integers(0, 4), st.integers(0, 4), st.integers(0, 4)),
    tile_size=st.tuples(st.integers(1, 8), st.integers(1, 8), st.integers(1, 8)),
    seed=st.integers(0, 2**16),
    data=st.data(),
)
def test_matches_reference_3d(layers, extra, tile_size, seed, data) -> None:
    layers = [(1, 1, 1), *layers]
    geometry = _geometry(layers, ndim=3)
    size = tuple(r + e for r, e in zip(geometry.receptive_field, extra, strict=True))
    lengths = [
        [data.draw(st.integers(r, s)) for r, s in zip(geometry.receptive_field, size, strict=True)]
        for _ in range(2)
    ]
    body = _body(layers, 2, seed, ndim=3)
    torch.manual_seed(seed)
    x = torch.randn(2, 2, *size, dtype=torch.float64)
    mode = _draw_mode(data, geometry, lengths)
    _assert_matches_reference(
        body, x, geometry, **mode, lengths=torch.tensor(lengths), tile_size=tile_size
    )


def _assert_tile_size_does_not_change_results(
    algorithm: Algorithm,
    tile_size: int | tuple[int, ...] | None,
    body: nn.Module,
    x: Tensor,
    **mode,
) -> None:
    """
    Windows: the same values bit for bit (the windows do not depend on the
    tiles). Tiles: values from different tile kernels agree up to float noise.
    """
    v, i = max_pool(body, x, algorithm=algorithm, return_indices=True, **mode)
    tv, ti = max_pool(
        body, x, tile_size=tile_size, algorithm=algorithm, return_indices=True, **mode
    )
    assert torch.equal(ti, i)
    if algorithm == "windows":
        assert torch.equal(tv, v)
    else:
        torch.testing.assert_close(tv, v, rtol=0, atol=1e-12)


@pytest.mark.parametrize("algorithm", _ALGORITHMS)
@pytest.mark.parametrize("tile_size", [1, 7, 9, 10, 23, 64, 1000, None])
def test_tile_size_does_not_change_results(algorithm, tile_size) -> None:
    body = _body([(5, 2, 1), (3, 1, 2)], 2, 0)
    x = torch.randn(2, 2, 101, dtype=torch.float64)
    _assert_tile_size_does_not_change_results(algorithm, tile_size, body, x)


@pytest.mark.parametrize("algorithm", _ALGORITHMS)
@pytest.mark.parametrize("tile_size", [1, 7, 23, 1000])
def test_top_k_tile_size_does_not_change_results(algorithm, tile_size) -> None:
    body = _body([(5, 2, 1), (3, 1, 2)], 2, 0)
    x = torch.randn(2, 2, 101, dtype=torch.float64)
    _assert_tile_size_does_not_change_results(algorithm, tile_size, body, x, k=5)


def test_top_k_shapes() -> None:
    layers = [(3, 1, 1)]
    x = torch.randn(2, 2, 20).double()
    v, i = max_pool(_body(layers, 2, 0), x, k=4, return_indices=True)
    assert v.shape == (2, 3, 4)
    assert i.shape == (2, 3, 4, 1)
    v1, i1 = max_pool(_body(layers, 2, 0), x, k=1, return_indices=True)
    assert v1.shape == (2, 3, 1)
    assert i1.shape == (2, 3, 1, 1)


@pytest.mark.parametrize("k", [0, -1, 2.0, True])
def test_bad_k_raises(k) -> None:
    layers = [(3, 1, 1)]
    with pytest.raises(ValueError, match="k must be"):
        max_pool(_body(layers, 2, 0), torch.randn(1, 2, 20).double(), k=k)


def test_too_few_positions_for_k_raises() -> None:
    layers = [(5, 2, 1)]  # 30 -> 13 outputs, 10 -> 3 outputs
    x = torch.randn(2, 2, 30, dtype=torch.float64)
    with pytest.raises(ValueError, match=r"Sample 1 .* 3 output positions, but k=4"):
        max_pool(_body(layers, 2, 0), x, k=4, lengths=torch.tensor([30, 10]))


def test_returns_values_only_by_default() -> None:
    layers = [(3, 1, 1)]
    out = max_pool(_body(layers, 2, 0), torch.randn(2, 2, 20).double(), geometry=_geometry(layers))
    assert isinstance(out, Tensor)
    assert out.shape == (2, 3)


################################################################################
# Adaptive grid
################################################################################


def test_grid_of_ones_equals_global_max() -> None:
    layers = [(3, 2, 1)]
    body = _body(layers, 2, 0, ndim=2)
    x = torch.randn(2, 2, 17, 23, dtype=torch.float64)
    v, i = max_pool(body, x, tile_size=6, return_indices=True)
    gv, gi = max_pool(body, x, output_size=1, tile_size=6, return_indices=True)
    assert torch.equal(gv, v[..., None, None])
    assert torch.equal(gi, i[..., None, None, :])


@pytest.mark.parametrize("algorithm", _ALGORITHMS)
@pytest.mark.parametrize("tile_size", [1, 4, 7, 1000])
def test_grid_tile_size_does_not_change_results(algorithm, tile_size) -> None:
    body = _body([(3, 2, 1)], 2, 0, ndim=2)
    x = torch.randn(2, 2, 31, 19, dtype=torch.float64)
    _assert_tile_size_does_not_change_results(algorithm, tile_size, body, x, output_size=(4, 3))


def test_grid_shapes() -> None:
    x = torch.randn(2, 2, 20, 30).double()
    body = _body([(3, 1, 1)], 2, 0, ndim=2)
    v, i = max_pool(body, x, output_size=(2, 5), return_indices=True)
    assert v.shape == (2, 3, 2, 5)
    assert i.shape == (2, 3, 2, 5, 2)
    assert max_pool(body, x, output_size=4).shape == (2, 3, 4, 4)  # an int is broadcast


def test_grid_finer_than_the_outputs_repeats_positions() -> None:
    # 3 output positions into 6 bins: each position fills two bins, as in torch.
    x = torch.tensor([[[1.0, 3.0, 2.0]]], dtype=torch.float64)
    v, i = max_pool(_identity_body(1), x, output_size=6, return_indices=True)
    assert v.tolist() == [[[1.0, 1.0, 3.0, 3.0, 2.0, 2.0]]]
    assert i[..., 0].tolist() == [[[0, 0, 1, 1, 2, 2]]]


def test_grid_bins_follow_each_samples_length() -> None:
    x = torch.arange(12, dtype=torch.float64).view(1, 1, 12).repeat(2, 1, 1)
    _, i = max_pool(
        _identity_body(1), x, output_size=3, lengths=torch.tensor([12, 6]), return_indices=True
    )
    assert i[..., 0].tolist() == [[[3, 7, 11]], [[1, 3, 5]]]


@pytest.mark.parametrize("output_size", [0, -1, 2.0, True, (2,), (2, 2, 2), (2, None)])
def test_bad_output_size_raises(output_size) -> None:
    x = torch.randn(1, 2, 20, 20).double()
    with pytest.raises(ValueError, match="output_size must be"):
        max_pool(_body([(3, 1, 1)], 2, 0, ndim=2), x, output_size=output_size)


def test_k_with_output_size_raises() -> None:
    x = torch.randn(1, 2, 20).double()
    with pytest.raises(ValueError, match="k or output_size"):
        max_pool(_body([(3, 1, 1)], 2, 0), x, k=2, output_size=2)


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


def test_top_k_ties_keep_raster_order_across_tiles_in_2d() -> None:
    # Five equal maxima. With 4x4 tiles, (0, 5) and (0, 7) sit in tile (0, 1),
    # visited after (1, 0) and (3, 3) in tile (0, 0), yet come first in raster order.
    x = torch.zeros(1, 1, 8, 8, dtype=torch.float64)
    for p in [(1, 0), (3, 3), (0, 5), (0, 7), (6, 6)]:
        x[(0, 0, *p)] = 1.0
    x[0, 0, 7, 7] = 2.0
    for tile_size in [1, 3, 4, 8]:
        v, i = max_pool(
            _identity_body(2), x, geometry=Geometry((1, 1)), k=5, tile_size=tile_size,
            return_indices=True,
        )  # fmt: skip
        assert v.tolist() == [[[2.0, 1.0, 1.0, 1.0, 1.0]]]
        assert i.tolist() == [[[[7, 7], [0, 5], [0, 7], [1, 0], [3, 3]]]]


def test_grid_ties_keep_raster_order_within_bins_across_tiles_in_2d() -> None:
    # 2x2 grid over 8x8: bin (0, 0) holds (1, 0) and (0, 3); with 2x2 tiles,
    # (1, 0) is visited first but (0, 3) is earlier in raster order. Bin
    # (1, 1) has two tied maxima in one tile.
    x = torch.zeros(1, 1, 8, 8, dtype=torch.float64)
    for p in [(1, 0), (0, 3), (6, 7), (7, 6)]:
        x[(0, 0, *p)] = 1.0
    for tile_size in [1, 2, 3, 8]:
        _, i = max_pool(
            _identity_body(2), x, geometry=Geometry((1, 1)), output_size=2, tile_size=tile_size,
            return_indices=True,
        )  # fmt: skip
        assert i[0, 0, 0, 0].tolist() == [0, 3]
        assert i[0, 0, 1, 1].tolist() == [6, 7]


@pytest.mark.parametrize("algorithm", _ALGORITHMS)
@pytest.mark.parametrize("mode", [{}, {"k": 5}, {"output_size": (2, 2)}])
@pytest.mark.parametrize("tile_size", [1, 3, 4, 20])
def test_valid_neg_inf_beats_positions_past_the_end_in_2d(algorithm, mode, tile_size) -> None:
    # Every valid output is -inf. Sample 1 is 6x5 in a 12x20 batch: (0, 5) is
    # past its width but earlier in raster order than (1, 0), and its junk
    # (0.0) would give a finite value if it won.
    x = torch.full((2, 1, 12, 20), -math.inf, dtype=torch.float64)
    x[1, :, :, 5:] = 0.0
    x[1, :, 6:, :] = 0.0
    lengths = torch.tensor([[12, 20], [6, 5]])
    body, geometry = _identity_body(2), Geometry((1, 1))
    v, i = max_pool(
        body, x, geometry=geometry, lengths=lengths, tile_size=tile_size, algorithm=algorithm,
        return_indices=True, **mode,
    )  # fmt: skip
    rv, ri = reference_max_pool(body, x, geometry=geometry, lengths=lengths, **mode)
    assert torch.equal(i, ri)
    assert torch.equal(v, rv)


@pytest.mark.parametrize("tile_size", [1, 7, 30])
def test_grid_bins_of_neg_inf_keep_their_own_positions(tile_size) -> None:
    x = torch.full((1, 1, 30), -math.inf, dtype=torch.float64)
    _, i = max_pool(
        _identity_body(1), x, geometry=Geometry(1), output_size=3, tile_size=tile_size,
        return_indices=True,
    )  # fmt: skip
    assert i.flatten().tolist() == [0, 10, 20]


@pytest.mark.parametrize("algorithm", _ALGORITHMS)
@pytest.mark.parametrize("mode", [{}, {"k": 3}, {"output_size": (2,)}, {"output_size": (4,)}])
@pytest.mark.parametrize("tile_size", [1, 2, 3, 11])
def test_nan_wins_as_in_torch_max(algorithm, mode, tile_size) -> None:
    # Sample 0: NaN at its last position, after finite values in earlier
    # tiles. Sample 1: all NaN (ties between NaNs go to the earliest).
    # Sample 2: NaN only past its end, which must not win.
    x = torch.randn(3, 1, 11, dtype=torch.float64)
    x[0, :, -1] = math.nan
    x[1] = math.nan
    x[2, :, 6:] = math.nan
    lengths = torch.tensor([11, 11, 6])
    body, geometry = _identity_body(1), Geometry(1)
    v, i = max_pool(
        body, x, geometry=geometry, lengths=lengths, tile_size=tile_size, algorithm=algorithm,
        return_indices=True, **mode,
    )  # fmt: skip
    rv, ri = reference_max_pool(body, x, geometry=geometry, lengths=lengths, **mode)
    assert torch.equal(i, ri)
    torch.testing.assert_close(v, rv, rtol=0, atol=0, equal_nan=True)


################################################################################
# Lengths and padding
################################################################################


def test_short_sample_raises_without_pad_value() -> None:
    layers = [(5, 2, 1), (3, 1, 1)]  # R = 9
    x = torch.randn(2, 2, 30, dtype=torch.float64)
    with pytest.raises(ValueError, match=r"Sample 1 .* pad_value"):
        max_pool(_body(layers, 2, 0), x, geometry=_geometry(layers), lengths=torch.tensor([30, 8]))


@pytest.mark.parametrize("mode", [{}, {"output_size": (3,)}])
@pytest.mark.parametrize("n", [3, 30])
def test_pad_value_matches_reference(n, mode) -> None:
    # n=3: the whole input is shorter than the receptive field.
    layers = [(5, 2, 1), (3, 1, 1)]  # R = 9
    torch.manual_seed(0)
    x = torch.randn(3, 2, n, dtype=torch.float64)
    lengths = torch.tensor([n, 2, min(n, 9)])
    _assert_matches_reference(
        _body(layers, 2, 0), x, _geometry(layers), lengths=lengths, pad_value=0.5, tile_size=4,
        **mode,
    )  # fmt: skip


@pytest.mark.parametrize("mode", [{}, {"output_size": (2, 3)}])
@pytest.mark.parametrize("width", [7, 3])
def test_pad_value_matches_reference_2d(width, mode) -> None:
    # width=3: the whole input is narrower than the receptive field.
    layers = [(3, 1, 1), (2, 2, 1)]  # R = 4
    torch.manual_seed(0)
    x = torch.randn(3, 2, 10, width, dtype=torch.float64)
    lengths = torch.tensor([[10, width], [2, width], [9, 1]])
    _assert_matches_reference(
        _body(layers, 2, 0, ndim=2),
        x,
        _geometry(layers, ndim=2),
        lengths=lengths,
        pad_value=-1.0,
        tile_size=3,
        **mode,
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


@pytest.mark.gpu
@pytest.mark.parametrize("pinned", [True, False])
def test_host_input_2d_many_tiles_with_gpu_body(pinned: bool) -> None:
    # Strided 2D tile slices, staged in pinned memory and prefetched on a side stream.
    layers = [(3, 2, 1), (3, 1, 1)]
    body = _body(layers, 2, 0, ndim=2).cuda()
    x = torch.randn(3, 2, 61, 47, dtype=torch.float64)
    x = x.pin_memory() if pinned else x
    slow = contextlib.nullcontext() if pinned else pytest.warns(UserWarning, match="pinned")
    with slow:
        v, i = max_pool(
            body, x, geometry=_geometry(layers, 2), k=2, tile_size=13, return_indices=True
        )
    rv, ri = reference_max_pool(body, x, k=2)
    assert torch.equal(i, ri)
    torch.testing.assert_close(v, rv)


@pytest.mark.gpu
def test_prefetch_passes_cuda_sanitizer() -> None:
    # The sanitizer reports unsynchronized accesses across streams; it is
    # process-global, hence the subprocess.
    script = """
import torch
from torch import nn
from torch.cuda._sanitizer import enable_cuda_sanitizer
from cmpool.functional import max_pool
from cmpool.functional import reduce
enable_cuda_sanitizer()
body = nn.Sequential(nn.Conv2d(2, 4, 3, stride=2), nn.Tanh(), nn.Conv2d(4, 4, 3)).cuda()
x = torch.randn(2, 2, 200, 150).pin_memory()
for _ in range(2):
    max_pool(body, x, k=2, tile_size=31).sum().backward()
    reduce(body, x, tile_size=31).sum().backward()
    with torch.no_grad():
        reduce(body, x, tile_size=31)
torch.cuda.synchronize()
print("ok")
"""
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300
    )
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr[-3000:]


################################################################################
# Errors
################################################################################


def test_geometry_is_inferred_when_omitted() -> None:
    layers = [(5, 2, 1), (3, 1, 2)]
    body = _body(layers, 2, 0)
    x = torch.randn(2, 2, 60).double()
    values, indices = max_pool(body, x, return_indices=True)
    expected = max_pool(body, x, geometry=_geometry(layers), return_indices=True)
    assert torch.equal(values, expected[0]) and torch.equal(indices, expected[1])


@pytest.mark.parametrize(("shape", "geometry"), [((2, 50), None), ((1, 2, 5, 50), Geometry(5))])
def test_input_with_wrong_spatial_dims_raises(shape, geometry) -> None:
    body = nn.Conv1d(2, 2, 5).double()
    with pytest.raises(ValueError, match="Expected input of shape"):
        max_pool(body, torch.randn(*shape, dtype=torch.float64), geometry=geometry)


def test_geometry_contradicting_the_body_raises() -> None:
    layers = [(5, 2, 1)]
    with pytest.raises(ValueError, match="does not match"):
        max_pool(_body(layers, 2, 0), torch.randn(1, 2, 50).double(), geometry=Geometry(5, 1))


@cmpool.local(receptive_field=5, stride=1)
class _WronglyDeclared(nn.Module):
    """
    Declared with stride 1, but the conv has stride 2.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(2, 3, 5, stride=2)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


def test_body_output_contradicting_the_geometry_raises() -> None:
    with pytest.raises(ValueError, match="predicts"):
        max_pool(_WronglyDeclared(), torch.randn(1, 2, 50))


@pytest.mark.parametrize("module", [nn.BatchNorm1d(2), nn.Dropout(0.1)])
def test_train_mode_module_raises(module) -> None:
    body = nn.Sequential(nn.Conv1d(2, 2, 3), module)
    with pytest.raises(ValueError, match=r"body\.1 .* train mode"):
        max_pool(body, torch.randn(2, 2, 20), geometry=Geometry(3))
    body.eval()
    max_pool(body, torch.randn(2, 2, 20), geometry=Geometry(3))


################################################################################
# torch.compile
################################################################################


class _Recorder(nn.Module):
    """
    Conv body that records whether each call ran under dynamo tracing.
    """

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.conv = nn.Conv1d(2, 3, 5, stride=2)
        self.traced: list[bool] = []

    def forward(self, x: Tensor) -> Tensor:
        self.traced.append(torch.compiler.is_compiling())
        return self.conv(x)


class _Net(nn.Module):
    """
    Stem -> pool -> head, the way users embed the pool in a model.
    """

    def __init__(self, body: nn.Module, geometry: Geometry, c_out: int = 3, **pool_kwargs) -> None:
        super().__init__()
        torch.manual_seed(1)
        self.stem = nn.Conv1d(2, 2, 1)
        self.pool = MaxPool(body, geometry=geometry, **pool_kwargs)
        cells = pool_kwargs.get("output_size") or 1  # 1D: an int grid
        self.head = nn.Linear(c_out * cells, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.pool(self.stem(x)).flatten(1))


@pytest.mark.parametrize("algorithm", _ALGORITHMS)
@pytest.mark.parametrize("mode", [{}, {"output_size": 4}])
def test_compile_options_dict_matches_eager_with_bounded_recompiles(algorithm, mode) -> None:
    torch.compiler.reset()
    counter = CompileCounter()
    layers = [(5, 2, 1), (3, 1, 1)]
    body = _body(layers, 2, 0).float()
    net = _Net(
        body, _geometry(layers), 4, tile_size=40, compile_options={"backend": counter},
        algorithm=algorithm, **mode,
    )  # fmt: skip
    compiled = torch.compile(net, backend="eager")
    # The input size never changes a compiled shape. Windows: one (no-grad)
    # tile graph and one window graph. Tiles: one tile graph, run again by
    # the checkpoint's backward.
    for n in [20, 30, 50, 100, 200, 333, 1000]:
        x = torch.randn(2, 2, n)
        y = compiled(x)
        grads = torch.autograd.grad(y.sum(), list(net.parameters()))
        ry = net(x)
        rgrads = torch.autograd.grad(ry.sum(), list(net.parameters()))
        torch.testing.assert_close(y, ry)
        for g, rg in zip(grads, rgrads, strict=True):
            torch.testing.assert_close(g, rg)
    assert counter.frame_count == (2 if algorithm == "windows" else 1)


# Declared, so static analysis does not trace (and run) the recording forward.
@cmpool.local(receptive_field=5, stride=2)
class _ShapeRecorder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(2, 3, 5, stride=2)
        self.sizes: list[int] = []

    def forward(self, x: Tensor) -> Tensor:
        self.sizes.append(x.shape[-1])
        return self.conv(x)


def test_eager_body_gets_last_tile_cut_to_its_outputs() -> None:
    # Compiled bodies get full tiles instead (bounded-recompile tests above).
    body = _ShapeRecorder()
    geometry = Geometry(5, 2)
    max_pool(body, torch.randn(2, 2, 100), geometry=geometry, tile_size=40)
    full = input_extent(geometry, outputs_per_tile(geometry, 40))[0]  # 39: 18 outputs
    # 48 outputs: tiles of 18, 18 and 12 outputs, then the recompute windows.
    assert body.sizes == [full, full, input_extent(geometry, (12,))[0], 5]


def test_windows_is_the_default() -> None:
    body = _ShapeRecorder()
    max_pool(body, torch.randn(2, 2, 100), geometry=Geometry(5, 2), tile_size=40)
    assert body.sizes[-1] == 5  # the recompute ran on windows
    assert repr(MaxPool(body, geometry=Geometry(5, 2))).count("algorithm") == 0
    assert "algorithm='tiles'" in repr(MaxPool(body, geometry=Geometry(5, 2), algorithm="tiles"))


def test_bad_algorithm_raises() -> None:
    with pytest.raises(ValueError, match="algorithm must be one of"):
        max_pool(  # ty: ignore[no-matching-overload]
            _ShapeRecorder(), torch.randn(1, 2, 20), algorithm="window"
        )


@pytest.mark.parametrize("junk", [math.nan, math.inf])
@pytest.mark.parametrize("mode", [{}, {"k": 2}, {"output_size": (3,)}])
def test_non_finite_input_past_the_end_leaves_gradients_finite(junk, mode) -> None:
    # Tiles (and padded windows) run the body on the junk past sample 1's end
    # too; their outputs are masked, but 0 * inf in the backward of the layers
    # would still give NaN.
    layers = [(5, 2, 1), (3, 1, 1)]
    body = _body(layers, 2, 0)
    x = torch.randn(2, 2, 60, dtype=torch.float64)
    x[1, :, 17:] = junk
    _assert_matches_reference(
        body, x, _geometry(layers), lengths=torch.tensor([60, 17]), tile_size=8, **mode
    )


@torch._dynamo.config.patch(recompile_limit=3, fail_on_recompile_limit_hit=True)
def test_each_body_has_its_own_recompile_budget() -> None:
    # Each body compiles 2 graphs (tile, recompute). With a shared compiled
    # function, 4 bodies would need 8 versions of it and hit the limit of 3.
    torch.compiler.reset()
    counter = CompileCounter()
    bodies = [
        nn.Conv1d(2, 3, 5, stride=2),
        nn.Sequential(nn.Conv1d(2, 4, 3), nn.Tanh(), nn.Conv1d(4, 3, 3, stride=2)),
        nn.Sequential(nn.Conv1d(2, 4, 5, stride=2), nn.ReLU(), nn.Conv1d(4, 3, 1)),
        nn.Sequential(nn.Conv1d(2, 3, 5, stride=2), nn.GELU()),
    ]
    pools = [
        MaxPool(b, geometry=Geometry(5, 2), tile_size=40, compile_options={"backend": counter})
        for b in bodies
    ]
    for n in [30, 100, 300]:
        for pool in pools:
            pool(torch.randn(2, 2, n)).sum().backward()
    assert counter.frame_count == 8


def test_compile_options_false_never_compiles() -> None:
    torch.compiler.reset()
    body = _Recorder()
    net = torch.compile(_Net(body, Geometry(5, 2), compile_options=False), backend="eager")
    net(torch.randn(2, 2, 50))
    assert body.traced and not any(body.traced)


def test_default_compile_options_do_not_compile_in_eager() -> None:
    body = _Recorder()
    _Net(body, Geometry(5, 2))(torch.randn(2, 2, 50))
    assert body.traced and not any(body.traced)


@pytest.mark.slow
def test_default_compile_options_compile_when_caller_compiles() -> None:
    torch.compiler.reset()
    body = _Recorder()
    net = torch.compile(_Net(body, Geometry(5, 2)), backend="eager")
    net(torch.randn(2, 2, 50))
    assert any(body.traced)


def test_compiled_pool_keeps_state_dict_and_deepcopy_clean() -> None:
    torch.compiler.reset()
    layers = [(5, 2, 1)]
    body = _body(layers, 2, 0).float()
    pool = MaxPool(body, geometry=_geometry(layers), compile_options={"backend": "eager"})
    x = torch.randn(2, 2, 50)
    y = pool(x)
    assert set(pool.state_dict()) == {f"body.{k}" for k in body.state_dict()}
    clone = copy.deepcopy(pool)
    with torch.no_grad():
        for p in clone.parameters():
            p.add_(1.0)
    assert not torch.equal(clone(x), y)
    assert torch.equal(pool(x), y)


@pytest.mark.gpu
def test_compile_with_inductor_on_gpu_matches_eager(monkeypatch) -> None:
    torch.compiler.reset()
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    layers = [(5, 2, 1), (3, 1, 1)]
    net = _Net(_body(layers, 2, 0).float(), _geometry(layers), 4, tile_size=64).cuda()
    compiled = torch.compile(net)
    for n in [300, 1000, 5000]:
        x = torch.randn(2, 2, n, device="cuda")
        y = compiled(x)
        grads = torch.autograd.grad(y.sum(), list(net.parameters()))
        ry = net(x)
        rgrads = torch.autograd.grad(ry.sum(), list(net.parameters()))
        torch.testing.assert_close(y, ry)
        for g, rg in zip(grads, rgrads, strict=True):
            torch.testing.assert_close(g, rg)


@pytest.mark.gpu
def test_reduce_overhead_captures_cuda_graphs_around_the_pool() -> None:
    # The caller's graphs on either side of the pool still run as CUDA graphs.
    torch.compiler.reset()
    layers = [(5, 2, 1), (3, 1, 1)]
    net = _Net(_body(layers, 2, 0).float(), _geometry(layers), 4, tile_size=64).cuda()
    compiled = torch.compile(net, mode="reduce-overhead")

    def step() -> None:
        net.zero_grad(set_to_none=True)  # reduce-overhead forbids accumulating .grad
        compiled(torch.randn(2, 2, 500, device="cuda")).sum().backward()

    for _ in range(3):
        step()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        step()
    launches = [e for e in prof.events() if e.name == "cudaGraphLaunch"]
    assert len(launches) >= 2


################################################################################
# Autocast
################################################################################


@cmpool.local(receptive_field=5, stride=2)
class _DtypeRecorder(nn.Module):
    """
    Conv body that records the dtype of its output on every call.
    """

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.conv = nn.Conv1d(2, 3, 5, stride=2)
        self.dtypes: list[torch.dtype] = []

    def forward(self, x: Tensor) -> Tensor:
        y = self.conv(x)
        self.dtypes.append(y.dtype)
        return y


def _check_autocast(
    device: str, dtype: torch.dtype, compile: bool, algorithm: Algorithm = "windows", **mode
) -> None:
    torch.compiler.reset()
    body = _DtypeRecorder().to(device)
    net = _Net(body, Geometry(5, 2), tile_size=40, algorithm=algorithm, **mode).to(device)
    forward = torch.compile(net) if compile else net
    x = torch.randn(2, 2, 300, device=device)
    grid = mode.get("output_size")
    with torch.autocast(device, dtype):
        y = forward(x)
        values = net.pool(net.stem(x))
        reference, _ = reference_max_pool(
            body, net.stem(x), output_size=None if grid is None else (grid,)
        )
    y.sum().backward()
    # Both passes (several search tiles, one recompute) ran in low precision.
    assert len(body.dtypes) >= 3 and set(body.dtypes) == {dtype}
    assert values.dtype == dtype
    torch.testing.assert_close(values, reference)  # default tolerances follow the dtype
    for p in net.parameters():
        assert p.grad is not None and p.grad.dtype == torch.float32
        assert bool(p.grad.isfinite().all())


@pytest.mark.parametrize("algorithm", _ALGORITHMS)
@pytest.mark.parametrize("mode", [{}, {"output_size": 6}])
def test_autocast_bf16_on_cpu(algorithm, mode) -> None:
    _check_autocast("cpu", torch.bfloat16, compile=False, algorithm=algorithm, **mode)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("compile", [False, True])
@pytest.mark.parametrize("algorithm", _ALGORITHMS)
@pytest.mark.parametrize("mode", [{}, {"output_size": 6}])
def test_autocast_on_gpu(dtype, compile, algorithm, mode) -> None:
    _check_autocast("cuda", dtype, compile, algorithm=algorithm, **mode)


################################################################################
# Memory
################################################################################


@pytest.mark.gpu
@pytest.mark.parametrize("algorithm", _ALGORITHMS)
@pytest.mark.parametrize("mode", [{}, {"output_size": 8}])
def test_peak_device_memory_is_independent_of_input_size(algorithm, mode) -> None:
    torch.manual_seed(0)
    body = nn.Sequential(
        nn.Conv1d(4, 32, 8, stride=4), nn.ReLU(), nn.Conv1d(32, 64, 4, stride=2)
    ).cuda()
    geometry = Geometry.chain([Geometry.conv(8, 4), Geometry.conv(4, 2)])

    def peak(n: int) -> int:
        x = torch.randn(2, 4, n).pin_memory()  # stays on the host
        body.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        max_pool(
            body, x, geometry=geometry, tile_size=8192, algorithm=algorithm, **mode
        ).sum().backward()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    peak(100_000)  # warm up allocator and cuDNN
    small = peak(200_000)
    large = peak(1_600_000)
    assert large / small < 1.1, (small, large)


@pytest.mark.parametrize("junk", [float("nan"), 1e30])
@pytest.mark.parametrize("grad", [False, True])
def test_body_never_reads_past_the_end(junk, grad):
    """
    Fast convolution algorithms mix nearby positions, so junk past a sample's end can
    change valid outputs, although no window contains it.
    """
    seen = []
    body = nn.Conv1d(4, 4, 3, dtype=torch.float64)
    body.register_forward_pre_hook(lambda module, args: seen.append(args[0].abs().max().item()))
    x = torch.randn(2, 4, 50, dtype=torch.float64)
    lengths = torch.tensor([50, 23])
    x[1, :, 23:] = junk
    with torch.set_grad_enabled(grad):
        max_pool(body, x, lengths=lengths, tile_size=8)
        max_pool(body, x, lengths=lengths, tile_size=8, algorithm="tiles")
        reduce(body, x, lengths=lengths, tile_size=8)
        stream = MaxPool(body, tile_size=8).stream(lengths=lengths)
        stream.update(x)
        stream.result()
    assert max(seen) < 100


def _checkpointed(kind: str) -> tuple[nn.Module, Tensor]:
    torch.manual_seed(0)
    body = nn.Sequential(nn.Conv1d(4, 4, 3), nn.Tanh(), nn.BatchNorm1d(4)).double().eval()
    if kind == "tiles":
        pool: nn.Module = MaxPool(body, algorithm="tiles", tile_size=8)
    else:
        op = AttentionPool(4).double() if kind == "attention" else "sum"
        pool = Reduce(body, op=op, tile_size=8)
    return pool, torch.randn(2, 4, 40, dtype=torch.float64)


@pytest.mark.parametrize("kind", ["tiles", "sum", "attention"])
def test_parameters_changed_before_backward_raise(kind: str) -> None:
    pool, x = _checkpointed(kind)
    optimizer = torch.optim.SGD(pool.parameters(), 0.1)
    pool(x).sum().backward()
    loss = pool(x).sum()
    optimizer.step()
    with pytest.raises(RuntimeError, match="changed between the forward and backward"):
        loss.backward()

    new = {k: torch.randn_like(p).requires_grad_() for k, p in pool.named_parameters()}
    loss = torch.func.functional_call(pool, new, (x,)).sum()
    with pytest.raises(RuntimeError, match="functional_call"):
        loss.backward()

    # Two new parameters have the same version, so only their identity differs.
    conv = pool.get_submodule("body.0")
    conv.weight = nn.Parameter(torch.randn_like(new["body.0.weight"]))
    loss = pool(x).sum()
    conv.weight = nn.Parameter(torch.randn_like(new["body.0.weight"]))
    with pytest.raises(RuntimeError, match="changed between the forward and backward"):
        loss.backward()


@pytest.mark.parametrize("kind", ["tiles", "sum", "attention"])
def test_unchanged_parameters_do_not_raise(kind: str) -> None:
    """Two forwards before backward, retained graphs, and buffers written with the same values."""
    pool, x = _checkpointed(kind)
    first, second = pool(x).sum(), pool(2 * x).sum()
    with torch.no_grad():
        for buffer in pool.buffers():
            buffer.copy_(buffer.clone())
    first.backward(retain_graph=True)
    second.backward()
    first.backward()


def test_functional_call_works_with_windows() -> None:
    torch.manual_seed(0)
    body = nn.Sequential(nn.Conv1d(4, 4, 3), nn.Tanh()).double()
    x = torch.randn(2, 4, 40, dtype=torch.float64)
    new = {k: torch.randn_like(p).requires_grad_() for k, p in body.named_parameters()}
    want = torch.func.functional_call(body, new, (x,)).amax(2)
    got = torch.func.functional_call(MaxPool(body), {f"body.{k}": p for k, p in new.items()}, (x,))
    torch.testing.assert_close(got, want)
    for a, b in zip(*(torch.autograd.grad(y.sum(), [*new.values()]) for y in (got, want)),
                    strict=True):  # fmt: skip
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize(
    ("value", "dtype", "fits"),
    [
        (0.5, torch.int64, False),
        (-1.0, torch.uint8, False),
        (-1.5, torch.uint8, False),
        (math.nan, torch.int64, False),
        (0.5, torch.bool, False),
        (1e10, torch.float16, False),
        (7.0, torch.uint8, True),
        (0.1, torch.float16, True),
        (-math.inf, torch.float32, True),
    ],
)
def test_pad_value_must_fit_the_input(value: float, dtype: torch.dtype, fits: bool) -> None:
    class Convert(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return x.double()

    pool = MaxPool(Convert(), geometry=Geometry(1), pad_value=value)
    x = torch.ones(2, 3, 5, dtype=dtype)
    if fits:
        assert torch.equal(pool(x), torch.ones(2, 3, dtype=torch.float64))
        pool.stream().update(x)
        return
    with pytest.raises(ValueError, match="does not fit the input's dtype"):
        pool(x)
    with pytest.raises(ValueError, match="does not fit the input's dtype"):
        pool.stream().update(x)


_EMPTY_POOLS = {
    "max": (lambda b: MaxPool(b, tile_size=9), ()),
    "tiles": (lambda b: MaxPool(b, tile_size=9, algorithm="tiles"), ()),
    "topk": (lambda b: MaxPool(b, k=2), (2,)),
    "grid": (lambda b: MaxPool(b, output_size=4), (4,)),
    "traced": (lambda b: MaxPool(b, traced=True, pad_value=0.0), ()),
    "sum": (lambda b: Reduce(b, op="sum", tile_size=9), ()),
    "mean": (lambda b: Reduce(b), ()),
    "attention": (lambda b: Reduce(b, op=AttentionPool(4, queries=2).double()), (2,)),
}


@pytest.mark.parametrize("name", _EMPTY_POOLS)
def test_empty_batch(name: str) -> None:
    make, rest = _EMPTY_POOLS[name]
    body = _body([(3, 1, 1), (2, 2, 1)], 2, seed=0)
    pool = make(body)
    x = torch.randn(0, 2, 40, dtype=torch.float64)
    lengths = torch.zeros(0, dtype=torch.int64)
    y = pool(x)
    assert y.shape == pool(x, lengths=lengths).shape == (0, 4, *rest)
    y.sum().backward()  # zeros, not None, which DistributedDataParallel would wait for
    for p in body.parameters():
        assert p.grad is not None and not p.grad.any()
    if isinstance(pool, MaxPool):
        assert pool(x, return_indices=True)[1].shape == (0, 4, *rest, 1)
    stream = pool.stream(lengths=lengths)
    stream.update(x)
    assert stream.result().shape == y.shape
    with pytest.raises(ValueError, match="at least one sample"):
        cmpool.verify(pool, x)


def test_integer_body_output_raises_for_max_but_reduces() -> None:
    class Integers(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return (x * 9).long()

    x = torch.randn(2, 3, 20)
    modes: list[dict[str, Any]] = [{}, {"k": 2}, {"output_size": 2}, {"algorithm": "tiles"}]
    for options in modes:
        pool = MaxPool(Integers(), geometry=Geometry(1), **options)
        with pytest.raises(ValueError, match=r"outputs torch.int64\. .*h.float\(\)"):
            pool(x)
    total = Reduce(Integers(), op="sum", geometry=Geometry(1))(x)
    assert torch.equal(total, (x * 9).long().sum(2).float())


def test_sizes_accept_numpy_ints() -> None:
    body = _body([(3, 1, 1)], 2, seed=0)
    x = torch.randn(2, 2, 40, dtype=torch.float64)
    n: Any = np.int64(4)
    assert torch.equal(MaxPool(body, tile_size=n, k=n)(x), MaxPool(body, tile_size=4, k=4)(x))
    assert torch.equal(MaxPool(body, output_size=n)(x), MaxPool(body, output_size=4)(x))
    with pytest.raises(TypeError, match="tile_size must"):
        MaxPool(body, tile_size=True)(x)
    with pytest.raises(ValueError, match="output_size must"):
        MaxPool(body, output_size=True)(x)


def test_attention_weights_changed_before_backward_raise() -> None:
    """Backward scores the tiles again, so the op's own parameters count, too."""
    pool, x = _checkpointed("attention")
    loss = pool(x).sum()
    op = pool.op
    assert isinstance(op, AttentionPool)
    with torch.no_grad():
        op.query.add_(1.0)
    with pytest.raises(RuntimeError, match="changed between the forward and backward"):
        loss.backward()


def test_random_state_is_left_alone_without_dropout() -> None:
    pools = [_checkpointed(kind) for kind in ("tiles", "sum", "attention")]
    before = torch.get_rng_state()
    for pool, x in pools:
        pool(x).sum().backward()
        stream = pool.stream()  # ty: ignore[not-callable]
        stream.update(x)
        stream.result()
    assert torch.equal(torch.get_rng_state(), before)


################################################################################
# Around a call: input, transforms and process-wide settings
################################################################################


_POOLS: dict[str, Callable[..., Tensor]] = {
    "windows": max_pool,
    "tiles": partial(max_pool, algorithm="tiles"),
    "mean": reduce,
}


def _smooth_body() -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv1d(4, 6, 3), nn.Tanh(), nn.Conv1d(6, 5, 3)).double()


def _naive(kind: str, y: Tensor) -> Tensor:
    return y.mean(2) if kind == "mean" else y.amax(2)


@pytest.mark.parametrize("kind", _POOLS)
def test_second_order_gradients_match_plain_torch(kind: str) -> None:
    body = _smooth_body()
    x = torch.randn(2, 4, 40, dtype=torch.float64, requires_grad=True)
    results = []
    for out in (_POOLS[kind](body, x, tile_size=12), _naive(kind, body(x))):
        (first,) = torch.autograd.grad(out.square().sum(), x, create_graph=True)
        results.append(torch.autograd.grad(first.square().sum(), list(body.parameters())[:3]))
    for got, want in zip(*results, strict=True):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("kind", ["tiles", "mean"])
def test_function_transforms_and_checkpoint_debugging_raise(kind: str) -> None:
    body = _smooth_body()
    x = torch.randn(2, 4, 40, dtype=torch.float64)
    with pytest.raises(RuntimeError):
        torch.func.grad(lambda x: _POOLS[kind](body, x, tile_size=12).sum())(x)
    with set_checkpoint_debug_enabled(True), pytest.raises(ValueError, match="debug=True"):
        _POOLS[kind](body, x, tile_size=12).sum().backward()


@pytest.mark.parametrize("kind", _POOLS)
def test_input_and_lengths_overwritten_before_backward(kind: str) -> None:
    body = _smooth_body()
    x = torch.randn(2, 4, 40, dtype=torch.float64)
    lengths = torch.tensor([40, 23])
    want = torch.autograd.grad(
        _POOLS[kind](body, x, lengths=lengths, tile_size=12).sum(), list(body.parameters())
    )
    out = _POOLS[kind](body, x, lengths=lengths, tile_size=12).sum()
    lengths.fill_(9)
    for a, b in zip(
        torch.autograd.grad(out, list(body.parameters()), retain_graph=True), want, strict=True
    ):
        assert torch.equal(a, b)
    x.fill_(1)
    if kind == "windows":  # the windows are copies
        for a, b in zip(torch.autograd.grad(out, list(body.parameters())), want, strict=True):
            assert torch.equal(a, b)
    else:
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            out.backward()


@pytest.mark.parametrize("kind", _POOLS)
@pytest.mark.parametrize(
    "view",
    [
        lambda x: x.repeat_interleave(2, 2)[..., ::2],
        lambda x: x.mT.contiguous().mT,
        lambda x: x[:1].expand(3, -1, -1),
        torch._neg_view,
    ],
    ids=["strided", "transposed", "expanded", "negative"],
)
def test_input_of_any_memory_layout(kind: str, view: Callable[[Tensor], Tensor]) -> None:
    body = _smooth_body()
    x = view(torch.randn(2, 4, 40, dtype=torch.float64))
    got = _POOLS[kind](body, x, tile_size=12)
    torch.testing.assert_close(got, _naive(kind, body(x)))


@contextmanager
def _default_dtype(dtype: torch.dtype) -> Generator[None, None, None]:
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


@pytest.mark.parametrize("kind", _POOLS)
@pytest.mark.parametrize(
    "setting",
    [
        lambda: _default_dtype(torch.float16),
        torch.autograd.detect_anomaly,
        torch.autograd.graph.save_on_cpu,
        lambda: torch.autograd.graph.saved_tensors_hooks(torch.clone, lambda t: t),
    ],
    ids=["default dtype", "anomaly", "save_on_cpu", "saved_tensors_hooks"],
)
@pytest.mark.filterwarnings("ignore:Anomaly Detection")
def test_process_wide_settings_do_not_matter(kind: str, setting: Callable[[], Any]) -> None:
    body = _smooth_body()
    x = torch.randn(2, 4, 40, dtype=torch.float64)
    results = []
    with setting():
        for traced in (False, True):
            out = _POOLS[kind](body, x, tile_size=12, traced=traced)
            results.append((out, *torch.autograd.grad(out.sum(), list(body.parameters()))))
    out = _naive(kind, body(x))
    want = (out, *torch.autograd.grad(out.sum(), list(body.parameters())))
    for result in results:
        for got, expected in zip(result, want, strict=True):
            torch.testing.assert_close(got, expected)
