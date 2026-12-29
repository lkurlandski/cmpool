"""Pools over padded bodies (traced=True): equivalence with the naive reference."""

from __future__ import annotations

import math
import traceback
import warnings
from typing import Any

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch import Tensor
from torch import nn
from torch._dynamo.testing import CompileCounter

import cmpool
from cmpool import Geometry
from cmpool._analysis import analyze
from cmpool._reductions import ReduceOp
from cmpool._reference import reference_max_pool
from cmpool._reference import reference_reduce
from cmpool.functional import Algorithm
from cmpool.functional import max_pool
from cmpool.functional import reduce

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


def _inputs(
    data: st.DataObject, geometry: Geometry, batch: int, junk: bool = True
) -> tuple[Tensor, Tensor]:
    """
    A ragged batch. With `junk`, input past each sample's end may be non-finite,
    which must change neither values nor gradients.
    """
    span = 40 if geometry.ndim == 1 else 12
    size = tuple(data.draw(st.integers(m, m + span), label="size") for m in geometry.min_size)
    lengths = [
        [data.draw(st.integers(m, n)) for m, n in zip(geometry.min_size, size, strict=True)]
        for _ in range(batch)
    ]
    x = torch.randn(batch, 2, *size, dtype=torch.float64)
    value = data.draw(st.sampled_from([None, math.nan, math.inf]), label="junk") if junk else None
    if value is not None:
        for b, length in enumerate(lengths):
            for d, n in enumerate(length):
                x[(b, slice(None), *[slice(None)] * d, slice(n, None))] = value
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
    algorithms: list[Algorithm] = ["windows", "tiles"]
    algorithm = data.draw(st.sampled_from(algorithms), label="algorithm")
    x.requires_grad_()
    v, i = max_pool(
        body, x, traced=True, lengths=lengths, tile_size=tile, algorithm=algorithm,
        return_indices=True, **mode,
    )  # fmt: skip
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


_names = st.sampled_from(["sum", "mean", "logsumexp", "attention", "gated"])


@given(data=st.data(), ndim=st.sampled_from([1, 2]), name=_names)
def test_reduce_matches_reference(data: st.DataObject, ndim: int, name: str) -> None:
    body = data.draw(_body(ndim, ties=True), label="body")
    geometry = _analyzed(body)
    if geometry is None:
        return
    x, lengths = _inputs(data, geometry, batch=2)
    tile = tuple(data.draw(st.integers(1, 40 if ndim == 1 else 14)) for _ in range(ndim))
    op: ReduceOp = name  # ty: ignore[invalid-assignment]
    if name in ("attention", "gated"):
        options: dict[str, Any] = (
            {"hidden": 5, "gated": True, "queries": 3} if name == "gated" else {}
        )
        op = cmpool.AttentionPool(4, **options).double()
        with torch.no_grad():
            op.query.normal_()
    x.requires_grad_()
    v = reduce(body, x, op=op, traced=True, lengths=lengths, tile_size=tile)
    rv = reference_reduce(body, x, op=op, lengths=lengths, geometry=geometry)
    torch.testing.assert_close(v, rv, rtol=1e-12, atol=1e-12)
    for g, rg in zip(_grads(body, x, v), _grads(body, x, rv), strict=True):
        torch.testing.assert_close(g, rg, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("tile_size", [1, 2, 5, 50])
def test_max_pool_before_a_padded_conv_has_finite_gradients(tile_size: int) -> None:
    """In tiles past a short sample's end, the pool sees only masked -inf."""
    torch.manual_seed(0)
    body = nn.Sequential(nn.MaxPool1d(3, 2, 1, ceil_mode=True), nn.Conv1d(2, 3, 3, padding=2))
    body = body.double().eval()
    x = torch.randn(3, 2, 22, dtype=torch.float64, requires_grad=True)
    lengths = torch.tensor([22, 3, 4])
    v = reduce(body, x, op="sum", traced=True, lengths=lengths, tile_size=tile_size)
    rv = reference_reduce(body, x, op="sum", lengths=lengths, geometry=_analyzed(body))
    torch.testing.assert_close(v, rv, rtol=1e-12, atol=1e-12)
    for g, rg in zip(_grads(body, x, v), _grads(body, x, rv), strict=True):
        assert g.isfinite().all()
        torch.testing.assert_close(g, rg, rtol=1e-12, atol=1e-12)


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


@pytest.mark.parametrize("mode", [{"k": 2}, {"output_size": (2, 1, 2)}, {"op": "logsumexp"}])
def test_3d_body_matches_reference(mode) -> None:
    """Padded conv, ceil_mode max pool and a "same" conv in 3D, ragged, many tiles."""
    torch.manual_seed(0)
    body = nn.Sequential(
        nn.Conv3d(2, 3, 3, padding=1), nn.Tanh(), nn.MaxPool3d(2, ceil_mode=True),
        nn.Conv3d(3, 3, 2, padding="same"),
    ).double().eval()  # fmt: skip
    x = torch.randn(2, 2, 11, 9, 10, dtype=torch.float64, requires_grad=True)
    lengths = torch.tensor([[11, 9, 10], [5, 9, 3]])
    if "op" in mode:
        v = reduce(body, x, traced=True, lengths=lengths, tile_size=2, **mode)
        rv = reference_reduce(body, x, lengths=lengths, **mode)
    else:
        v, i = max_pool(body, x, traced=True, lengths=lengths, tile_size=2, return_indices=True,
                        **mode)  # fmt: skip
        rv, ri = reference_max_pool(body, x, lengths=lengths, **mode)
        assert torch.equal(i, ri)
    torch.testing.assert_close(v, rv, rtol=1e-12, atol=1e-12)
    for g, rg in zip(_grads(body, x, v), _grads(body, x, rv), strict=True):
        torch.testing.assert_close(g, rg, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", [torch.uint16, torch.uint32, torch.uint64])
def test_ragged_unsigned_input_with_a_padded_body(dtype: torch.dtype) -> None:
    """Fill past each sample's end works for dtypes without masked_fill (16-bit images)."""
    torch.manual_seed(0)

    class Scale(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return x.double() / 1000

    body = nn.Sequential(Scale(), nn.Conv2d(1, 3, 3, padding=1), nn.Tanh()).double()
    x = torch.randint(0, 60_000, (2, 1, 20, 17), dtype=torch.int32)
    lengths = torch.tensor([[20, 17], [9, 12]])
    for pool in (cmpool.MaxPool(body, traced=True, tile_size=8), cmpool.Reduce(body, traced=True)):
        torch.testing.assert_close(pool(x.to(dtype), lengths=lengths), pool(x, lengths=lengths))


@pytest.mark.gpu
@pytest.mark.parametrize("padding", [0, 1])
@pytest.mark.parametrize("dtype", [torch.uint16, torch.uint32, torch.uint64])
def test_unsigned_input_on_the_gpu(dtype: torch.dtype, padding: int) -> None:
    class Scale(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return x.double() / 1000

    body = nn.Sequential(Scale(), nn.Conv2d(1, 3, 3, padding=padding)).double().cuda()
    x = torch.randint(0, 60_000, (2, 1, 20, 17), dtype=torch.int32, device="cuda")
    pool = cmpool.MaxPool(body, traced=True, tile_size=8)
    torch.testing.assert_close(pool(x.to(dtype)), pool(x))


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


################################################################################
# Probes
################################################################################


@given(data=st.data(), ndim=st.sampled_from([1, 2]))
def test_probes_pass_on_padded_bodies(data: st.DataObject, ndim: int) -> None:
    body = data.draw(_body(ndim, ties=True), label="body")
    geometry = _analyzed(body)
    if geometry is None:
        return
    x, _ = _inputs(data, geometry, batch=2, junk=False)
    cmpool.MaxPool(body, traced=True).check(x)


# Declared with the wrong receptive field (it reads 3 positions), so only probes can tell.
@cmpool.local(receptive_field=1)
class _Misdeclared(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(2, 2, 3)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(nn.functional.pad(x, (1, 1), mode="replicate"))


def test_probes_catch_a_misdeclared_module_in_a_padded_body() -> None:
    body = nn.Sequential(nn.Conv1d(1, 2, 3, padding=1), _Misdeclared()).double()
    pool = cmpool.MaxPool(body, traced=True)
    with pytest.raises(ValueError, match="Probe failed"):
        pool.check(torch.randn(2, 1, 30, dtype=torch.float64))


def test_verify_accepts_a_traced_pool() -> None:
    torch.manual_seed(0)
    body = nn.Sequential(nn.Conv1d(2, 4, 5, 2, 2), nn.Tanh(), _Residual(1, 4, 2)).double()
    x = torch.randn(3, 2, 70, dtype=torch.float64, requires_grad=True)
    lengths = torch.tensor([70, 41, 9])
    for pool in (cmpool.MaxPool(body, traced=True, k=2, tile_size=16),
                 cmpool.Reduce(body, traced=True, tile_size=16)):  # fmt: skip
        assert cmpool.verify(pool, x, lengths=lengths, atol=1e-12, rtol=0).ok


################################################################################
# Streams
################################################################################


def _feed(stream: cmpool.Stream, x: Tensor, sizes: list[int]) -> None:
    start = 0
    for t in sizes:
        stream.update(x[:, :, start : start + t])
        start += t
    stream.update(x[:, :, start:])


@given(data=st.data(), name=st.sampled_from(["max", "top3", "mean"]), ties=st.booleans())
def test_stream_matches_forward_for_any_chunking(
    data: st.DataObject, name: str, ties: bool
) -> None:
    body = data.draw(_body(1, ties=ties), label="body")
    geometry = _analyzed(body)
    if geometry is None:
        return
    tile = data.draw(st.integers(1, 40), label="tile")
    if name == "mean":
        pool: cmpool.MaxPool | cmpool.Reduce = cmpool.Reduce(body, traced=True, tile_size=tile)
    else:
        k = 3 if name == "top3" else None
        pool = cmpool.MaxPool(body, traced=True, k=k, tile_size=tile)
    n = data.draw(st.integers(geometry.min_size[0], geometry.min_size[0] + 60), label="n")
    if name == "top3" and geometry.num_outputs(n)[0] < 3:
        return
    x = torch.randn(2, 2, n, dtype=torch.float64)
    stream = pool.stream()
    _feed(stream, x, data.draw(st.lists(st.integers(0, n // 2 + 1), max_size=6), label="sizes"))
    with torch.no_grad():
        if isinstance(pool, cmpool.MaxPool):
            values, indices = pool(x, return_indices=True)
            stream_values, stream_indices = stream.result(return_indices=True)
            if not ties:
                assert torch.equal(stream_indices, indices)
        else:
            values, stream_values = pool(x), stream.result()
    torch.testing.assert_close(stream_values, values, rtol=0, atol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 5, 9, 30])
def test_stream_with_wide_end_padding_and_pad_value(n: int) -> None:
    """A right pad of 9 at stride 1: the last outputs need several trailing tiles."""
    torch.manual_seed(0)
    body = nn.Sequential(
        nn.Conv1d(1, 2, 3), nn.ConstantPad1d((0, 9), 0.5), nn.Conv1d(2, 2, 2, padding=1)
    ).double()
    pool = cmpool.MaxPool(body, traced=True, k=2, tile_size=4, pad_value=0.25)
    x = torch.randn(1, 1, n, dtype=torch.float64)
    stream = pool.stream()
    _feed(stream, x, [1, 3])
    torch.testing.assert_close(stream.result(), pool(x), rtol=0, atol=1e-12)


################################################################################
# Compile, autocast, memory
################################################################################


@pytest.mark.parametrize("algorithm", ["windows", "tiles"])
@pytest.mark.parametrize("mode", [{}, {"k": 2}])
def test_compiled_traced_body_has_bounded_graphs(algorithm, mode) -> None:
    torch.compiler.reset()
    counter = CompileCounter()
    torch.manual_seed(0)
    body = nn.Sequential(
        nn.Conv1d(2, 4, 5, 2, 2), nn.Tanh(), _Residual(1, 4, 2), nn.AvgPool1d(2, ceil_mode=True)
    )
    pool = cmpool.MaxPool(body, traced=True, tile_size=40, compile_options={"backend": counter},
                          algorithm=algorithm, **mode)  # fmt: skip
    eager = cmpool.MaxPool(
        body, traced=True, tile_size=40, compile_options=False, algorithm=algorithm, **mode
    )
    # The input size never changes a compiled shape: windows, one tile graph
    # and one window graph; tiles, one tile graph.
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
    assert counter.frame_count == (2 if algorithm == "windows" else 1)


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
@pytest.mark.parametrize("algorithm", ["windows", "tiles"])
def test_peak_device_memory_is_independent_of_input_size(algorithm) -> None:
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
        max_pool(body, x, traced=True, k=4, tile_size=8192, algorithm=algorithm).sum().backward()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    peak(100_000)  # warm up allocator and cuDNN
    small = peak(200_000)
    large = peak(1_600_000)
    assert large / small < 1.1, (small, large)


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["top2", "mean"])
def test_device_syncs_do_not_grow_with_the_number_of_tiles(name: str, monkeypatch) -> None:
    """The masks must not copy from host memory per call (each copy syncs the stream)."""
    torch.manual_seed(0)
    body = nn.Sequential(
        nn.Conv1d(4, 8, 4, 2, padding=1), nn.ReLU(), nn.Conv1d(8, 8, 3, padding=1),
        nn.AvgPool1d(2, ceil_mode=True),
    ).cuda()  # fmt: skip
    if name == "mean":
        pool: cmpool.MaxPool | cmpool.Reduce = cmpool.Reduce(body, traced=True, tile_size=64)
    else:
        pool = cmpool.MaxPool(body, traced=True, k=2, tile_size=64)

    def syncs(n: int) -> int:
        x = torch.randn(2, 4, n).pin_memory()
        lengths = torch.tensor([n, n // 2])
        pool(x, lengths=lengths).sum().backward()  # warm up
        torch.cuda.synchronize()
        count = 0

        def record(*args: Any, **kwargs: Any) -> None:  # only syncs from cmpool's own code
            nonlocal count
            count += any("src/cmpool" in f.filename for f in traceback.extract_stack())

        with warnings.catch_warnings():
            warnings.simplefilter("always")
            monkeypatch.setattr(warnings, "showwarning", record)
            torch.cuda.set_sync_debug_mode("warn")
            try:
                pool(x, lengths=lengths).sum().backward()
            finally:
                torch.cuda.set_sync_debug_mode(0)
        return count

    assert syncs(4000) == syncs(500)
