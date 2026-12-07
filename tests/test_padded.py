"""Pools over padded bodies (traced=True): equivalence with the naive reference."""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch import Tensor
from torch import nn
from torch._dynamo.testing import CompileCounter

import cmpool
from cmpool import Geometry
from cmpool._reference import reference_max_pool
from cmpool._reference import reference_reduce
from cmpool.analysis import analyze
from cmpool.functional import max_pool
from cmpool.functional import reduce
from cmpool.reductions import ReduceOp

_CONV = {1: nn.Conv1d, 2: nn.Conv2d}
_MAX = {1: nn.MaxPool1d, 2: nn.MaxPool2d}
_AVG = {1: nn.AvgPool1d, 2: nn.AvgPool2d}
_PAD = {1: nn.ConstantPad1d, 2: nn.ConstantPad2d}

pytestmark = pytest.mark.filterwarnings("ignore:Using padding='same' with even kernel")


class _Residual(nn.Module):
    """ResNet basic block (Tanh), plain or downsampling with a 1x1 strided skip."""

    def __init__(self, ndim: int, channels: int, stride: int) -> None:
        super().__init__()
        self.a = _CONV[ndim](channels, channels, 3, stride=stride, padding=1)
        self.b = _CONV[ndim](channels, channels, 3, padding=1)
        self.skip = _CONV[ndim](channels, channels, 1, stride=stride)

    def forward(self, x: Tensor) -> Tensor:
        return torch.tanh(self.b(torch.tanh(self.a(x))) + self.skip(x))


@st.composite
def _body(draw: st.DrawFn, ndim: int, ties: bool) -> nn.Module:
    """
    A padded body ending in a conv, in float64. Without `ties`, only layers that
    keep outputs distinct: pools and constant pads repeat values (two padded
    avg pool windows over the same real elements of a short input are equal).
    """
    kinds = ["conv", "same", "res"] + (["avg", "max", "pad"] if ties else [])
    layers: list[nn.Module] = [_CONV[ndim](2, 3, 1)]
    for _ in range(draw(st.integers(1, 3))):
        kind = draw(st.sampled_from(kinds))
        k, s = draw(st.integers(1, 4)), draw(st.integers(1, 2))
        p = draw(st.integers(0, k // 2))
        if kind == "conv":
            layers.append(_CONV[ndim](3, 3, k, stride=s, padding=draw(st.integers(0, 2))))
        elif kind == "same":
            layers.append(_CONV[ndim](3, 3, k, padding="same"))
        elif kind == "avg":
            ceil, include = draw(st.booleans()), draw(st.booleans())
            layers.append(_AVG[ndim](k, s, p, ceil_mode=ceil, count_include_pad=include))
        elif kind == "max":
            layers.append(_MAX[ndim](k, s, p, ceil_mode=draw(st.booleans())))
        elif kind == "pad":
            sides = tuple(draw(st.lists(st.integers(0, 2), min_size=2 * ndim, max_size=2 * ndim)))
            layers.append(_PAD[ndim](sides, 0.5))  # ty: ignore[invalid-argument-type]
        else:
            layers.append(_Residual(ndim, 3, s))
        layers.append(nn.Tanh())
    layers.append(_CONV[ndim](3, 4, draw(st.integers(1, 3)), padding=draw(st.integers(0, 1))))
    torch.manual_seed(draw(st.integers(0, 2**16)))
    for module in layers:
        if isinstance(module, (nn.Conv1d, nn.Conv2d)):
            module.reset_parameters()
    return nn.Sequential(*layers).double().eval()


def _inputs(data: st.DataObject, geometry: Geometry, batch: int) -> tuple[Tensor, Tensor]:
    span = 40 if geometry.ndim == 1 else 12
    size = tuple(data.draw(st.integers(m, m + span), label="size") for m in geometry.min_size)
    lengths = [
        [data.draw(st.integers(m, n)) for m, n in zip(geometry.min_size, size, strict=True)]
        for _ in range(batch)
    ]
    x = torch.randn(batch, 2, *size, dtype=torch.float64)
    return x, torch.tensor(lengths)


def _mode(data: st.DataObject, geometry: Geometry, lengths: Tensor) -> dict:
    fewest = min(math.prod(geometry.num_outputs(n)) for n in lengths.tolist())
    k = st.none() | st.integers(1, min(fewest, 4))
    grid = st.tuples(*[st.integers(1, 4)] * geometry.ndim)
    return data.draw(st.builds(dict, k=k) | st.builds(dict, output_size=grid), label="mode")


def _grads(body: nn.Module, x: Tensor, values: Tensor) -> list[Tensor]:
    torch.manual_seed(123)
    weights = torch.randn_like(values)
    return list(torch.autograd.grad((values * weights).sum(), [x, *body.parameters()]))


def _analyzed(body: nn.Module) -> Geometry | None:
    try:
        return analyze(body, traced=True).geometry
    except ValueError as error:  # e.g. a body whose intermediate size hits zero
        assert "invalid geometry" in str(error)
        return None


################################################################################
# Equivalence
################################################################################


@given(data=st.data(), ndim=st.sampled_from([1, 2]))
def test_max_pool_matches_reference(data: st.DataObject, ndim: int) -> None:
    """Values, winner indices and gradients, through tiles and recompute windows."""
    body = data.draw(_body(ndim, ties=False), label="body")
    geometry = _analyzed(body)
    if geometry is None:
        return
    x, lengths = _inputs(data, geometry, batch=data.draw(st.integers(1, 3)))
    mode = _mode(data, geometry, lengths)
    tile = tuple(data.draw(st.integers(1, 40 if ndim == 1 else 14)) for _ in range(ndim))
    x.requires_grad_()
    v, i = max_pool(
        body, x, traced=True, lengths=lengths, tile_size=tile, return_indices=True, **mode
    )
    rv, ri = reference_max_pool(body, x, lengths=lengths, geometry=geometry, **mode)
    assert torch.equal(i, ri)
    torch.testing.assert_close(v, rv, rtol=0, atol=1e-12)
    for g, rg in zip(_grads(body, x, v), _grads(body, x, rv), strict=True):
        torch.testing.assert_close(g, rg, rtol=0, atol=1e-12)


@given(data=st.data(), ndim=st.sampled_from([1, 2]))
def test_max_pool_with_tying_layers_matches_reference_values(
    data: st.DataObject, ndim: int
) -> None:
    """
    Pools and constant pads repeat values, so float noise between a tile and
    the whole input can break a tie the other way: compare values, and check
    that each winner holds its value.
    """
    body = data.draw(_body(ndim, ties=True), label="body")
    geometry = _analyzed(body)
    if geometry is None:
        return
    x, lengths = _inputs(data, geometry, batch=2)
    tile = tuple(data.draw(st.integers(1, 40 if ndim == 1 else 14)) for _ in range(ndim))
    k = min(2, *(math.prod(geometry.num_outputs(n)) for n in lengths.tolist()))
    with torch.no_grad():
        v, i = max_pool(
            body, x, traced=True, lengths=lengths, tile_size=tile, k=k, return_indices=True
        )
        rv, _ = reference_max_pool(body, x, lengths=lengths, geometry=geometry, k=k)
        torch.testing.assert_close(v, rv, rtol=0, atol=1e-12)
        for b, length in enumerate(lengths.tolist()):
            y = body(x[(b, slice(None), *map(slice, length))][None])[0]
            for c in range(y.shape[0]):
                for j in range(k):
                    at = y[(c, *i[b, c, j].tolist())]
                    torch.testing.assert_close(at, v[b, c, j], rtol=0, atol=1e-12)


@given(data=st.data(), ndim=st.sampled_from([1, 2]), name=st.sampled_from(["mean", "attention"]))
def test_reduce_matches_reference(data: st.DataObject, ndim: int, name: str) -> None:
    body = data.draw(_body(ndim, ties=True), label="body")
    geometry = _analyzed(body)
    if geometry is None:
        return
    x, lengths = _inputs(data, geometry, batch=2)
    tile = tuple(data.draw(st.integers(1, 40 if ndim == 1 else 14)) for _ in range(ndim))
    op: ReduceOp = "mean"
    if name == "attention":
        op = cmpool.AttentionPool(4).double()
        with torch.no_grad():
            op.query.normal_()
    x.requires_grad_()
    v = reduce(body, x, op=op, traced=True, lengths=lengths, tile_size=tile)
    rv = reference_reduce(body, x, op=op, lengths=lengths, geometry=geometry)
    torch.testing.assert_close(v, rv, rtol=0, atol=1e-12)
    for g, rg in zip(_grads(body, x, v), _grads(body, x, rv), strict=True):
        torch.testing.assert_close(g, rg, rtol=0, atol=1e-12)


def test_resnet_style_2d_body_matches_reference() -> None:
    """A stem (7x7 s2 p3, 3x3 s2 p1 max pool) and two blocks, ragged, many tiles."""
    torch.manual_seed(0)
    body = nn.Sequential(
        nn.Conv2d(2, 4, 7, 2, 3), nn.Tanh(), nn.MaxPool2d(3, 2, 1),
        _Residual(2, 4, 1), _Residual(2, 4, 2), nn.Conv2d(4, 4, 1),
    ).double().eval()  # fmt: skip
    pool = cmpool.MaxPool(body, traced=True, k=3, tile_size=48)
    x = torch.randn(3, 2, 97, 83, dtype=torch.float64, requires_grad=True)
    lengths = torch.tensor([[97, 83], [60, 81], [33, 50]])
    v, i = pool(x, lengths=lengths, return_indices=True)
    rv, ri = reference_max_pool(body, x, k=3, lengths=lengths, geometry=pool.geometry)
    assert torch.equal(i, ri)
    torch.testing.assert_close(v, rv, rtol=0, atol=1e-12)
    for g, rg in zip(_grads(body, x, v), _grads(body, x, rv), strict=True):
        torch.testing.assert_close(g, rg, rtol=0, atol=1e-12)


def test_outputs_that_read_only_padding() -> None:
    """A right pad wider than the receptive field: the last outputs see only padding."""
    body = nn.Sequential(nn.Conv1d(1, 2, 3), nn.ConstantPad1d((0, 4), 1.5), nn.Conv1d(2, 2, 1))
    body = body.double()
    x = torch.randn(2, 1, 9, dtype=torch.float64)
    lengths = torch.tensor([9, 5])
    for tile in (1, 4, 100):  # outputs reading only padding tie: compare values
        v = max_pool(body, x, traced=True, k=4, lengths=lengths, tile_size=tile)
        rv, _ = reference_max_pool(body, x, k=4, lengths=lengths)
        torch.testing.assert_close(v, rv, rtol=0, atol=1e-12)


def test_pad_value_pads_to_min_size() -> None:
    body = nn.Sequential(nn.Conv1d(1, 2, 5), nn.Conv1d(2, 2, 3, padding=4)).double()
    geometry = analyze(body, traced=True).geometry
    assert geometry.min_size == (5,)  # the unpadded conv needs 5, though R - PL - PR < 5
    x = torch.randn(2, 1, 12, dtype=torch.float64)
    lengths = torch.tensor([12, 3])
    with pytest.raises(ValueError, match="shortest input with an output"):
        max_pool(body, x, traced=True, lengths=lengths)
    v = max_pool(body, x, traced=True, lengths=lengths, pad_value=0.25)
    rv, _ = reference_max_pool(body, x, lengths=lengths, pad_value=0.25, geometry=geometry)
    torch.testing.assert_close(v, rv, rtol=0, atol=1e-12)


################################################################################
# The flag
################################################################################


def test_padded_body_needs_traced() -> None:
    body = nn.Conv1d(1, 2, 3, padding=1)
    with pytest.raises(ValueError, match="need traced=True"):
        cmpool.MaxPool(body)
    with pytest.raises(ValueError, match="need traced=True"):
        max_pool(body, torch.randn(1, 1, 8))
    assert "traced=True" in repr(cmpool.MaxPool(body, traced=True))


def test_unpadded_body_gives_the_same_result_traced() -> None:
    torch.manual_seed(0)
    body = nn.Sequential(nn.Conv1d(2, 3, 4, 2), nn.Tanh(), nn.Conv1d(3, 3, 3)).double()
    x = torch.randn(2, 2, 60, dtype=torch.float64)
    lengths = torch.tensor([60, 31])
    for k, grid in ((2, None), (None, 3)):
        a = max_pool(body, x, lengths=lengths, tile_size=9, k=k, output_size=grid)
        b = max_pool(body, x, traced=True, lengths=lengths, tile_size=9, k=k, output_size=grid)
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_pool_follows_a_replaced_submodule_and_rejects_body_hooks() -> None:
    body = nn.Sequential(nn.Conv1d(1, 2, 3, padding=1), nn.Tanh()).double()
    pool = cmpool.MaxPool(body, traced=True)
    x = torch.randn(2, 1, 20, dtype=torch.float64)
    pool(x)
    body[0] = nn.Conv1d(1, 2, 3, padding=1).double()  # same geometry, new weights
    torch.testing.assert_close(pool(x), body(x).amax(dim=2))
    body[0] = nn.Conv1d(1, 2, 5, padding=2).double()
    with pytest.raises(ValueError, match="body changed since its pool was made"):
        pool(x)
    body[0] = nn.Conv1d(1, 2, 3, padding=1).double()
    handle = body.register_forward_hook(lambda m, i, o: o)
    with pytest.raises(ValueError, match="hooks"):
        pool(x)
    handle.remove()


def test_streams_do_not_support_traced_yet() -> None:
    with pytest.raises(NotImplementedError):
        cmpool.MaxPool(nn.Conv1d(1, 2, 3, padding=1), traced=True).stream()


################################################################################
# Compile, autocast, memory
################################################################################


@pytest.mark.parametrize("mode", [{}, {"k": 2}])
def test_compiled_traced_body_has_bounded_graphs(mode) -> None:
    torch.compiler.reset()
    counter = CompileCounter()
    torch.manual_seed(0)
    body = nn.Sequential(
        nn.Conv1d(2, 4, 5, 2, 2), nn.Tanh(), _Residual(1, 4, 2), nn.AvgPool1d(2, ceil_mode=True)
    )
    pool = cmpool.MaxPool(body, traced=True, tile_size=40, compile_options={"backend": counter},
                          **mode)  # fmt: skip
    eager = cmpool.MaxPool(body, traced=True, tile_size=40, compile_options=False, **mode)
    # The input size never changes a compiled shape: one tile graph, one recompute graph.
    for n in [20, 33, 50, 100, 333, 1000]:
        x = torch.randn(2, 2, n)
        lengths = torch.tensor([n, n // 2 + 1])
        y = pool(x, lengths=lengths)
        grads = torch.autograd.grad(y.sum(), list(body.parameters()))
        ry = eager(x, lengths=lengths)
        rgrads = torch.autograd.grad(ry.sum(), list(body.parameters()))
        torch.testing.assert_close(y, ry)
        for g, rg in zip(grads, rgrads, strict=True):
            torch.testing.assert_close(g, rg)
    assert counter.frame_count == 2


def test_autocast_bf16_on_cpu() -> None:
    torch.manual_seed(0)
    body = nn.Sequential(nn.Conv1d(2, 4, 3, padding=1), nn.Tanh(), nn.MaxPool1d(3, 2, 1))
    x = torch.randn(2, 2, 50)
    lengths = torch.tensor([50, 21])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        v = max_pool(body, x, traced=True, lengths=lengths, tile_size=16)
        rv, _ = reference_max_pool(body, x, lengths=lengths)
    assert v.dtype == torch.bfloat16
    torch.testing.assert_close(v, rv)


@pytest.mark.gpu
def test_peak_device_memory_is_independent_of_input_size() -> None:
    torch.manual_seed(0)
    body = nn.Sequential(
        nn.Conv1d(4, 32, 8, stride=4, padding=2), nn.ReLU(), nn.Conv1d(32, 64, 3, padding="same")
    ).cuda()

    def peak(n: int) -> int:
        x = torch.randn(2, 4, n).pin_memory()  # stays on the host
        body.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        max_pool(body, x, traced=True, k=4, tile_size=8192).sum().backward()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    peak(100_000)  # warm up allocator and cuDNN
    small = peak(200_000)
    large = peak(1_600_000)
    assert large / small < 1.1, (small, large)
