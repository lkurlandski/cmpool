"""Streaming inference: `pool.stream()` vs the pool's forward on the whole input."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import assume
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st
from torch import Tensor
from torch import nn
from torch._dynamo.testing import CompileCounter

import cmpool
from cmpool import AttentionPool
from cmpool._geometry import input_extent

# Each layer: (kernel_size, stride, dilation). kernel 1 with stride > 1 gives
# bodies whose stride exceeds their receptive field.
_layer = st.tuples(st.integers(1, 5), st.integers(1, 3), st.integers(1, 2))
_op_name = st.sampled_from(["max", "top3", "sum", "mean", "logsumexp", "attention", "gated"])


def _body(layers: list[tuple[int, int, int]], c_in: int, seed: int) -> nn.Module:
    """
    Unpadded 1D conv stack with Tanh in between; C_out = 2 + len(layers).
    """
    torch.manual_seed(seed)
    modules: list[nn.Module] = []
    channels = c_in
    for i, (k, s, d) in enumerate(layers):
        out = 3 + i
        modules += [nn.Conv1d(channels, out, k, stride=s, dilation=d), nn.Tanh()]
        channels = out
    return nn.Sequential(*modules[:-1]).double()


def _pool(name: str, body: nn.Module, channels: int, **kwargs) -> cmpool.MaxPool | cmpool.Reduce:
    if name == "max":
        return cmpool.MaxPool(body, **kwargs)
    if name == "top3":
        return cmpool.MaxPool(body, k=3, **kwargs)
    if name in ("attention", "gated"):
        options: dict[str, Any] = (
            {"hidden": 5, "gated": True, "queries": 3} if name == "gated" else {}
        )
        op = AttentionPool(channels, **options).double()
        with torch.no_grad():
            op.query.normal_()
        return cmpool.Reduce(body, op=op, **kwargs)
    return cmpool.Reduce(body, op=name, **kwargs)  # ty: ignore[invalid-argument-type]


def _feed(stream: cmpool.Stream, x: Tensor, sizes: list[int]) -> None:
    start = 0
    for t in sizes:
        stream.update(x[:, :, start : start + t])
        start += t
    stream.update(x[:, :, start:])


def _assert_stream_matches_forward(
    pool, stream, x: Tensor, *, lengths: Tensor | None = None, equal_nan: bool = False
) -> None:
    with torch.no_grad():
        if isinstance(pool, cmpool.MaxPool):
            values, indices = pool(x, lengths=lengths, return_indices=True)
            stream_values, stream_indices = stream.result(return_indices=True)
            assert torch.equal(stream_indices, indices)
        else:
            values = pool(x, lengths=lengths)
            stream_values = stream.result()
    assert stream_values.dtype == values.dtype
    torch.testing.assert_close(stream_values, values, rtol=1e-10, atol=1e-12, equal_nan=equal_nan)


################################################################################
# Equivalence
################################################################################


@given(
    layers=st.lists(_layer, min_size=1, max_size=3),
    name=_op_name,
    batch=st.integers(1, 3),
    extra=st.integers(0, 80),
    tile_size=st.integers(1, 80),
    seed=st.integers(0, 2**16),
    data=st.data(),
)
def test_matches_forward_for_any_chunking(
    layers, name, batch, extra, tile_size, seed, data
) -> None:
    body = _body(layers, 2, seed)
    pool = _pool(name, body, 2 + len(layers), tile_size=tile_size)
    receptive_field = pool.geometry.receptive_field[0]
    n = receptive_field + extra
    if name == "top3" and pool.geometry.num_outputs(n)[0] < 3:
        n = input_extent(pool.geometry, 3)[0]
    sizes = data.draw(st.lists(st.integers(0, n // 2 + 1), max_size=8))
    torch.manual_seed(seed)
    x = torch.randn(batch, 2, n, dtype=torch.float64)
    stream = pool.stream()
    _feed(stream, x, sizes)
    assert stream.length == n
    _assert_stream_matches_forward(pool, stream, x)


def test_body_that_writes_to_its_input_matches_forward() -> None:
    """The next tile reuses part of this tile's input, which must be unchanged."""

    class Body(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            x *= 2
            return x[..., 4:] - x[..., :-4]

    pool = _pool("sum", Body(), 2, tile_size=9, geometry=cmpool.Geometry(5))
    x = torch.randn(2, 2, 60, dtype=torch.float64)
    stream = pool.stream()
    _feed(stream, x.clone(), [7, 20])
    _assert_stream_matches_forward(pool, stream, x)


@pytest.mark.parametrize("name", ["max", "top3", "mean", "attention"])
def test_result_mid_stream_matches_forward_on_the_prefix(name) -> None:
    body = _body([(5, 2, 1), (3, 1, 1)], 2, 0)
    pool = _pool(name, body, 4, tile_size=30)
    torch.manual_seed(0)
    x = torch.randn(2, 2, 200, dtype=torch.float64)
    stream = pool.stream()
    for stop in [57, 58, 120, 200]:
        stream.update(x[:, :, stream.length : stop])
        _assert_stream_matches_forward(pool, stream, x[:, :, :stop])


@pytest.mark.parametrize("name", ["max", "sum", "attention"])
@pytest.mark.parametrize("n", [1, 4])
def test_short_input_with_pad_value_matches_forward(name, n) -> None:
    body = _body([(5, 2, 1), (3, 1, 1)], 2, 0)  # receptive field 9
    pool = _pool(name, body, 4, pad_value=-1.5)
    x = torch.randn(1, 2, n, dtype=torch.float64)
    stream = pool.stream()
    _feed(stream, x, [1])
    _assert_stream_matches_forward(pool, stream, x)


@pytest.mark.parametrize("pattern", ["all_neg_inf", "neg_inf_run", "pos_inf", "both_inf", "nan"])
@pytest.mark.parametrize("name", ["max", "top3", "sum", "mean", "logsumexp", "attention", "gated"])
def test_special_values_match_forward(pattern, name) -> None:
    body = nn.Conv1d(2, 2, 1, groups=2, bias=False).double()
    nn.init.ones_(body.weight)
    torch.manual_seed(0)
    x = torch.randn(2, 2, 40, dtype=torch.float64)
    if pattern == "all_neg_inf":
        x[:] = -math.inf
    elif pattern == "neg_inf_run":
        x[0, :, 5:30] = -math.inf
        x[1] = -math.inf
    elif pattern == "pos_inf":
        x[..., ::7] = math.inf
    elif pattern == "both_inf":
        x[..., ::5] = math.inf
        x[..., 2::5] = -math.inf
    else:
        x[..., 3::11] = math.nan
    pool = _pool(name, body, 2, tile_size=3)
    stream = pool.stream()
    _feed(stream, x, [4, 9, 1])
    with torch.no_grad():
        if isinstance(pool, cmpool.MaxPool):
            values, indices = pool(x, return_indices=True)
            stream_values, stream_indices = stream.result(return_indices=True)
            assert torch.equal(stream_indices, indices)
        else:
            values, stream_values = pool(x), stream.result()
    torch.testing.assert_close(stream_values, values, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_ties_go_to_the_earliest_position() -> None:
    pool = cmpool.MaxPool(nn.Conv1d(1, 1, 3, bias=False), k=2, tile_size=10)
    stream = pool.stream()
    _feed(stream, torch.ones(1, 1, 50), [7, 13, 4])
    _, indices = stream.result(return_indices=True)
    assert indices.flatten().tolist() == [0, 1]


def test_reused_chunk_buffer_is_safe() -> None:
    body = _body([(5, 2, 1)], 2, 0)
    pool = cmpool.MaxPool(body, tile_size=20)
    x = torch.randn(1, 2, 100, dtype=torch.float64)
    buffer = torch.empty(1, 2, 10, dtype=torch.float64)
    stream = pool.stream()
    for start in range(0, 100, 10):
        buffer.copy_(x[:, :, start : start + 10])
        stream.update(buffer)
    _assert_stream_matches_forward(pool, stream, x)


def test_result_carries_no_gradient() -> None:
    body = _body([(5, 2, 1)], 2, 0)
    stream = cmpool.Reduce(body, op=AttentionPool(3).double()).stream()
    stream.update(torch.randn(1, 2, 50, dtype=torch.float64))
    assert not stream.result().requires_grad


################################################################################
# Several spatial dims, grids and samples of different sizes
################################################################################


@st.composite
def _nd_case(draw) -> tuple[cmpool.MaxPool | cmpool.Reduce, Tensor, Tensor | None]:
    """
    A 1D-3D pool, an input and, for some, lengths: any op or grid, padded or
    not, with ties, short samples and strides above the receptive field.
    """
    ndim = draw(st.integers(1, 3))
    conv = (nn.Conv1d, nn.Conv2d, nn.Conv3d)[ndim - 1]

    def sizes(low: int, high: int) -> tuple[int, ...]:
        return tuple(draw(st.integers(low, high)) for _ in range(ndim))

    traced = draw(st.booleans())
    torch.manual_seed(draw(st.integers(0, 2**16)))
    modules: list[nn.Module] = []
    for i in range(draw(st.integers(1, 3))):
        kernel = sizes(1, 4)
        padding = tuple(draw(st.integers(0, k)) for k in kernel) if traced else 0
        modules += [conv(2 if i == 0 else 3, 3, kernel, sizes(1, 3), padding), nn.Tanh()]
    body = nn.Sequential(*modules[:-1]).double()
    options: dict = {"traced": traced, "tile_size": sizes(1, 14), "pad_value": 0.5}
    name = draw(st.sampled_from(["max", "top3", "grid", "sum", "mean", "logsumexp", "attention"]))
    if name == "grid":
        pool = cmpool.MaxPool(body, output_size=sizes(1, 3), **options)
    else:
        pool = _pool(name, body, 3, **options)
    geometry = pool.geometry
    high = {1: 60, 2: 24, 3: 12}[ndim]
    batch = draw(st.integers(1, 3))
    x = torch.randn(batch, 2, *sizes(1, high), dtype=torch.float64)
    if draw(st.booleans()):
        x = x.round()  # ties
    lengths = None
    if name == "grid" or draw(st.booleans()):
        lengths = torch.tensor(
            [[draw(st.integers(1, n)) for n in x.shape[2:]] for _ in range(batch)]
        )
    if name == "top3":
        extents = [tuple(x.shape[2:])] if lengths is None else lengths.tolist()
        for extent in extents:
            size = tuple(max(n, m) for n, m in zip(extent, geometry.min_size, strict=True))
            assume(math.prod(geometry.num_outputs(size)) >= 3)
    return pool, x, lengths


@settings(max_examples=3 * settings().max_examples)
@given(case=_nd_case(), data=st.data())
def test_matches_forward_in_nd_with_lengths_and_grids(case, data) -> None:
    pool, x, lengths = case
    chunks = data.draw(st.lists(st.integers(0, x.shape[2]), max_size=6))
    given_lengths = None if lengths is None else lengths.clone()
    stream = pool.stream(lengths=given_lengths)
    if given_lengths is not None:
        given_lengths.fill_(1)  # the stream keeps its own copy
        # Input past a sample's end is never read into a result.
        for b, extent in enumerate(lengths.tolist()):
            for d, n in enumerate(extent):
                x[b].narrow(1 + d, n, x.shape[2 + d] - n).fill_(1e6)
    _feed(stream, x, chunks)
    _assert_stream_matches_forward(pool, stream, x, lengths=lengths)


@pytest.mark.parametrize("name", ["max", "top3", "mean", "attention"])
def test_2d_result_mid_stream_matches_forward_on_the_prefix(name) -> None:
    torch.manual_seed(0)
    body = nn.Sequential(nn.Conv2d(2, 4, 5, stride=2), nn.Tanh(), nn.Conv2d(4, 4, 3)).double()
    pool = _pool(name, body, 4, tile_size=(20, 16))
    x = torch.randn(2, 2, 90, 37, dtype=torch.float64)
    stream = pool.stream()
    for stop in [11, 12, 40, 90]:
        stream.update(x[:, :, stream.length : stop])
        _assert_stream_matches_forward(pool, stream, x[:, :, :stop])


@pytest.mark.parametrize("pattern", ["all_neg_inf", "neg_inf_run", "nan"])
@pytest.mark.parametrize("name", ["max", "top3", "grid", "sum", "logsumexp"])
def test_2d_special_values_match_forward(pattern, name) -> None:
    body = nn.Conv2d(2, 2, 1, groups=2, bias=False).double()
    nn.init.ones_(body.weight)
    torch.manual_seed(0)
    x = torch.randn(2, 2, 12, 11, dtype=torch.float64)
    if pattern == "all_neg_inf":
        x[:] = -math.inf
    elif pattern == "neg_inf_run":
        x[0, :, 3:10] = -math.inf
        x[1] = -math.inf
    else:
        x[..., 3::5] = math.nan
    lengths = torch.tensor([[12, 7], [8, 11]])
    if name == "grid":
        pool = cmpool.MaxPool(body, output_size=2, tile_size=3)
    else:
        pool = _pool(name, body, 2, tile_size=3)
    stream = pool.stream(lengths=lengths)
    _feed(stream, x, [4, 1])
    _assert_stream_matches_forward(pool, stream, x, lengths=lengths, equal_nan=True)


def test_2d_ties_go_to_the_earliest_position_in_raster_order() -> None:
    """A band's later tiles hold positions that come before some of its first tile's."""
    body = nn.Conv2d(1, 1, 3, bias=False)
    nn.init.ones_(body.weight)  # exact sums, whatever the tile's shape
    pool = cmpool.MaxPool(body, k=12, tile_size=6)
    stream = pool.stream()
    _feed(stream, torch.ones(1, 1, 20, 12), [7, 5])
    _, indices = stream.result(return_indices=True)
    assert indices[0, 0].tolist() == [[0, i] for i in range(10)] + [[1, 0], [1, 1]]


def test_2d_body_that_writes_to_its_input_matches_forward() -> None:
    """Neighboring tiles, in the band and in the next one, read parts of the same rows."""

    class Body(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            x *= 2
            return x[..., 2:, 2:] - x[..., :-2, :-2]

    pool = _pool("sum", Body(), 2, tile_size=6, geometry=cmpool.Geometry((3, 3)))
    x = torch.randn(2, 2, 25, 21, dtype=torch.float64)
    stream = pool.stream()
    _feed(stream, x.clone(), [7, 8])
    _assert_stream_matches_forward(pool, stream, x)


def test_input_past_the_longest_sample_is_ignored() -> None:
    body = _body([(5, 2, 1)], 2, 0)
    pool = cmpool.Reduce(body, tile_size=12)
    x = torch.randn(2, 2, 60, dtype=torch.float64)
    x[:, :, 40:] = math.nan
    lengths = torch.tensor([40, 23])
    calls = []
    body.register_forward_pre_hook(lambda *_: calls.append(1))
    stream = pool.stream(lengths=lengths)
    stream.update(x)
    value, ran = stream.result(), len(calls)
    stream.update(torch.full((2, 2, 500), math.nan, dtype=torch.float64))
    assert torch.equal(stream.result(), value) and len(calls) - ran <= 1  # the last tile
    torch.testing.assert_close(value, pool(x, lengths=lengths).detach())


def test_band_buffer_keeps_its_size() -> None:
    stream = cmpool.MaxPool(nn.Conv2d(1, 1, 3), tile_size=(8, 16)).stream()
    for _ in range(50):
        stream.update(torch.randn(1, 1, 7, 100))
        assert stream._band is not None and stream._band.shape == (1, 1, 8, 100)


def test_unproven_body_is_probed_on_received_input_only() -> None:
    """The buffer's unfilled part must not reach a body that rejects such values."""

    class Body(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            y = x.unfold(2, 3, 1)[..., 0]
            return y.view(y.shape)  # not provable

    with pytest.warns(UserWarning, match="could not prove"):
        pool = cmpool.MaxPool(Body(), geometry=cmpool.Geometry((3, 1)), strict=False, tile_size=9)
        x = torch.randn(1, 2, 7, 6, dtype=torch.float64)
        stream = pool.stream()
        stream.update(x)
        _assert_stream_matches_forward(pool, stream, x)


################################################################################
# Errors
################################################################################


def test_result_before_any_input_raises() -> None:
    stream = cmpool.MaxPool(nn.Conv1d(1, 1, 3)).stream()
    with pytest.raises(ValueError, match="no input"):
        stream.result()


def test_short_input_without_pad_value_raises() -> None:
    stream = cmpool.MaxPool(nn.Conv1d(1, 1, 3)).stream()
    stream.update(torch.randn(1, 1, 2))
    with pytest.raises(ValueError, match="shortest input with an output"):
        stream.result()


def test_too_few_positions_for_k_raises() -> None:
    stream = cmpool.MaxPool(nn.Conv1d(1, 1, 3), k=5).stream()
    stream.update(torch.randn(1, 1, 6))
    with pytest.raises(ValueError, match="k=5"):
        stream.result()


def test_grid_pool_without_lengths_raises() -> None:
    with pytest.raises(ValueError, match="output_size needs lengths"):
        cmpool.MaxPool(nn.Conv1d(1, 1, 3), output_size=4).stream()


def test_return_indices_on_reduction_raises() -> None:
    stream = cmpool.Reduce(nn.Conv1d(1, 1, 3)).stream()
    stream.update(torch.randn(1, 1, 6))
    with pytest.raises(ValueError, match="return_indices"):
        stream.result(return_indices=True)


@pytest.mark.parametrize("shape", [(2, 1, 5), (1, 2, 5), (1, 5)])
def test_chunk_of_another_shape_raises(shape) -> None:
    stream = cmpool.MaxPool(nn.Conv1d(1, 1, 3)).stream()
    stream.update(torch.randn(1, 1, 5))
    with pytest.raises(ValueError, match=r"(?i)chunk of shape"):
        stream.update(torch.randn(*shape))


def test_changed_cross_section_raises() -> None:
    stream = cmpool.MaxPool(nn.Conv2d(1, 1, 3)).stream()
    stream.update(torch.randn(1, 1, 2, 8))
    with pytest.raises(ValueError, match=r"does not match the stream's \(1, 1, t, 8\)"):
        stream.update(torch.randn(1, 1, 2, 9))


def test_first_chunk_with_missing_dims_raises() -> None:
    with pytest.raises(ValueError, match=r"shape \(B, C_in, t, N1\)"):
        cmpool.MaxPool(nn.Conv2d(1, 1, 3)).stream().update(torch.randn(1, 1, 5))


def test_too_narrow_chunk_raises_at_once() -> None:
    stream = cmpool.MaxPool(nn.Conv2d(1, 1, 3)).stream()
    with pytest.raises(ValueError, match=r"at least \[3\] positions"):
        stream.update(torch.randn(1, 1, 1, 2))


def test_too_few_rows_raises() -> None:
    stream = cmpool.MaxPool(nn.Conv2d(1, 1, 3)).stream()
    stream.update(torch.randn(1, 1, 2, 8))
    with pytest.raises(ValueError, match="shortest input with an output"):
        stream.result()


def test_incomplete_input_for_lengths_raises_until_it_arrived() -> None:
    """Also for a grid pool, whose bins are not final before."""
    body = nn.Conv1d(1, 1, 3).double()
    for pool in (
        cmpool.MaxPool(body, tile_size=8, output_size=2),
        cmpool.MaxPool(body, tile_size=8, k=2),
        cmpool.Reduce(body, tile_size=8),
    ):
        x = torch.randn(2, 1, 40, dtype=torch.float64)
        lengths = torch.tensor([12, 40])
        stream = pool.stream(lengths=lengths)
        for stop in (20, 39):
            stream.update(x[:, :, stream.length : stop])
            with pytest.raises(ValueError, match=f"received {stop} of the 40"):
                stream.result()
        stream.update(x[:, :, 39:])
        _assert_stream_matches_forward(pool, stream, x, lengths=lengths)


@pytest.mark.parametrize("lengths", [[[5, 5]], [5, 5], [[[5]]], [0]])
def test_malformed_lengths_raise(lengths) -> None:
    body = nn.Conv1d(1, 1, 3) if lengths == [0] else nn.Conv3d(1, 1, 3)
    with pytest.raises(ValueError, match="lengths"):
        cmpool.Reduce(body).stream(lengths=torch.tensor(lengths))


def test_lengths_that_do_not_fit_the_chunks_raise() -> None:
    pool = cmpool.MaxPool(nn.Conv2d(1, 1, 3), k=2)
    with pytest.raises(ValueError, match="2 samples"):
        pool.stream(lengths=torch.tensor([[9, 9]])).update(torch.randn(2, 1, 4, 9))
    with pytest.raises(ValueError, match="exceed"):
        pool.stream(lengths=torch.tensor([[9, 10]])).update(torch.randn(1, 1, 4, 9))


def test_samples_too_small_for_lengths_raise_at_the_first_chunk() -> None:
    pool = cmpool.MaxPool(nn.Conv2d(1, 1, 3), k=5)
    with pytest.raises(ValueError, match=r"Sample 1 .* shorter"):
        pool.stream(lengths=torch.tensor([[9, 9], [2, 9]])).update(torch.randn(2, 1, 1, 9))
    with pytest.raises(ValueError, match=r"Sample 0 .* k=5"):
        pool.stream(lengths=torch.tensor([[4, 4], [9, 9]])).update(torch.randn(2, 1, 1, 9))


def test_train_mode_batch_norm_raises() -> None:
    body = nn.Sequential(nn.Conv1d(1, 2, 3), nn.BatchNorm1d(2))
    stream = cmpool.MaxPool(body, tile_size=10).stream()
    with pytest.raises(ValueError, match="train mode"):
        stream.update(torch.randn(1, 1, 30))


################################################################################
# Grad modes
################################################################################


@pytest.mark.parametrize("where", ["all", "first_update", "later_updates", "result"])
def test_inference_mode_anywhere_matches_forward(where) -> None:
    body = _body([(5, 2, 1), (3, 1, 1)], 2, 0)
    pool = _pool("top3", body, 4, tile_size=30)
    x = torch.randn(2, 2, 200, dtype=torch.float64)

    def mode(step: str) -> torch.inference_mode:
        return torch.inference_mode(where in ("all", step))

    stream = pool.stream()
    with mode("first_update"):
        stream.update(x[:, :, :45])
    for start in range(45, 200, 31):
        with mode("later_updates"):
            stream.update(x[:, :, start : start + 31])
    with mode("result"):
        values, indices = stream.result(return_indices=True)
    expected, expected_indices = pool(x, return_indices=True)
    assert torch.equal(indices, expected_indices)
    torch.testing.assert_close(values, expected.detach(), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("where", ["all", "first_update", "later_updates", "result"])
def test_2d_inference_mode_with_lengths_matches_forward(where) -> None:
    pool = _pool("top3", _body_2d(), 4, tile_size=24)
    x = torch.randn(2, 2, 70, 40)
    lengths = torch.tensor([[70, 25], [31, 40]])
    stream = pool.stream(lengths=lengths)
    for i, rows in enumerate(x.split(30, dim=2)):
        with torch.inference_mode(where in ("all", "later_updates" if i else "first_update")):
            stream.update(rows)
    with torch.inference_mode(where in ("all", "result")):
        values, indices = stream.result(return_indices=True)
    expected, expected_indices = pool(x, lengths=lengths, return_indices=True)
    assert torch.equal(indices, expected_indices)
    torch.testing.assert_close(values, expected.detach())


################################################################################
# Compile
################################################################################


def test_compile_options_dict_compiles_one_tile_shape() -> None:
    torch.compiler.reset()
    counter = CompileCounter()
    body = _body([(5, 2, 1), (3, 1, 1)], 2, 0).float()
    pool = cmpool.MaxPool(body, k=2, tile_size=40, compile_options={"backend": counter})
    eager = cmpool.MaxPool(body, k=2, tile_size=40, compile_options=False)
    for n in [20, 50, 333, 1000]:
        x = torch.randn(2, 2, n)
        stream, eager_stream = pool.stream(), eager.stream()
        _feed(stream, x, [7, 100])
        _feed(eager_stream, x, [7, 100])
        torch.testing.assert_close(stream.result(), eager_stream.result())
    assert counter.frame_count == 1


def _body_2d() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(2, 4, 5, stride=2), nn.Tanh(), nn.Conv2d(4, 4, 3))


def test_2d_compiles_one_tile_shape_for_any_size() -> None:
    torch.compiler.reset()
    counter = CompileCounter()
    body = _body_2d()
    pool = cmpool.MaxPool(body, k=2, tile_size=24, compile_options={"backend": counter})
    eager = cmpool.MaxPool(body, k=2, tile_size=24, compile_options=False)
    for shape in [(15, 15), (60, 31), (47, 100)]:
        x = torch.randn(2, 2, *shape)
        stream = pool.stream()
        _feed(stream, x, [7, 30])
        torch.testing.assert_close(stream.result(), eager(x).detach())
    assert counter.frame_count == 1


@torch.compiler.disable
def _record(body: _Recorder, traced: bool, y: Tensor) -> None:
    # NOTE: eager, so the lists stay out of dynamo's guards (a guard on their
    # length would recompile the body on every call).
    body.traced.append(traced)
    body.dtypes.append(y.dtype)


@cmpool.local(receptive_field=5, stride=2)
class _Recorder(nn.Module):
    """
    Conv body that records, for every call, whether dynamo traced it and its output dtype.
    """

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.conv = nn.Conv1d(2, 3, 5, stride=2)
        self.traced: list[bool] = []
        self.dtypes: list[torch.dtype] = []

    def forward(self, x: Tensor) -> Tensor:
        y = self.conv(x)
        _record(self, torch.compiler.is_compiling(), y)
        return y


def _stream_in_compiled_caller(pool, x: Tensor, backend="eager") -> Tensor:
    stream = pool.stream()

    @torch.compile(backend=backend)
    def step(chunk: Tensor) -> None:
        stream.update(chunk * 1.0)  # some traced work around the stream

    for start in range(0, x.shape[2], 50):
        step(x[:, :, start : start + 50])
    return torch.compile(stream.result, backend=backend)()


def test_compiled_caller_matches_eager_and_never_traces_the_stream() -> None:
    torch.compiler.reset()
    counter = CompileCounter()
    body = _Recorder()
    pool = cmpool.MaxPool(body, k=2, tile_size=40, compile_options=False)
    x = torch.randn(2, 2, 500)
    values = _stream_in_compiled_caller(pool, x, counter)
    torch.testing.assert_close(values, pool(x).detach())
    assert not any(body.traced)
    assert counter.frame_count == 1  # the caller's multiply; dynamo skips the stream


def test_default_compile_options_do_not_compile_in_eager() -> None:
    body = _Recorder()
    stream = cmpool.MaxPool(body, tile_size=40).stream()
    _feed(stream, torch.randn(2, 2, 300), [50])
    stream.result()
    assert body.traced and not any(body.traced)


@pytest.mark.slow
def test_default_compile_options_compile_when_caller_compiles() -> None:
    torch.compiler.reset()
    body = _Recorder()
    _stream_in_compiled_caller(cmpool.MaxPool(body, tile_size=40), torch.randn(2, 2, 300))
    assert any(body.traced)


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["top3", "attention", "gated"])
def test_compile_with_inductor_on_gpu_matches_eager(monkeypatch, name) -> None:
    torch.compiler.reset()
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    body = _body([(5, 2, 1), (3, 1, 1)], 2, 0).float().cuda()
    torch.manual_seed(0)
    pool = _pool(name, body, 4, tile_size=64, compile_options={}).float().cuda()
    torch.manual_seed(0)  # the same attention query
    eager = _pool(name, body, 4, tile_size=64, compile_options=False).float().cuda()
    for n in [300, 1000, 5000]:
        x = torch.randn(2, 2, n, device="cuda")
        stream, eager_stream = pool.stream(), eager.stream()
        _feed(stream, x, [17, 200])
        _feed(eager_stream, x, [17, 200])
        torch.testing.assert_close(stream.result(), eager_stream.result())


################################################################################
# Autocast
################################################################################


def _check_autocast(device: str, dtype: torch.dtype, name: str, compile: bool) -> None:
    torch.compiler.reset()
    body = _Recorder().to(device)
    options = {"backend": "inductor" if device == "cuda" else "eager"} if compile else False
    pool = _pool(name, body, 3, tile_size=40, compile_options=options).float().to(device)
    x = torch.randn(2, 2, 300, device=device)
    with torch.autocast(device, dtype):
        stream = pool.stream()
        _feed(stream, x, [33, 50])
        values = stream.result()
        body.dtypes.clear()
        expected = pool(x).detach()
    assert len(body.dtypes) >= 3 and set(body.dtypes) == {dtype}  # all tiles in low precision
    assert values.dtype == expected.dtype
    assert values.dtype == (dtype if name == "top3" else torch.float32)
    # The body ran in `dtype`, so compare with its tolerances (a compiled body
    # may round differently in the stream and in the pool's forward). An average
    # of outputs near 1 can itself be near 0, so its error is absolute.
    rtol = {torch.float16: 1e-3, torch.bfloat16: 1.6e-2}[dtype]
    atol = 1e-5 if name == "top3" else rtol
    torch.testing.assert_close(values, expected, rtol=rtol, atol=atol, check_dtype=False)


@pytest.mark.parametrize("name", ["top3", "attention", "gated"])
def test_autocast_bf16_on_cpu(name) -> None:
    _check_autocast("cpu", torch.bfloat16, name, compile=False)


def _check_autocast_2d(device: str, dtype: torch.dtype, name: str) -> None:
    body = _body_2d().to(device)
    dtypes = set()
    pool = _pool(name, body, 4, tile_size=24).float().to(device)
    body.register_forward_hook(lambda _module, _args, y: dtypes.add(y.dtype))
    x = torch.randn(2, 2, 70, 40, device=device)
    pool(x)  # probes the body, because of the hook, without autocast
    dtypes.clear()
    with torch.autocast(device, dtype):
        stream = pool.stream()
        _feed(stream, x, [33, 20])
        values = stream.result()
        assert dtypes == {dtype}
        expected = pool(x).detach()
    assert values.dtype == expected.dtype == (dtype if name == "top3" else torch.float32)
    rtol = {torch.float16: 1e-2, torch.bfloat16: 5e-2}[dtype]
    torch.testing.assert_close(values, expected, rtol=rtol, atol=rtol / 10)


@pytest.mark.parametrize("name", ["top3", "attention"])
def test_2d_autocast_bf16_on_cpu(name) -> None:
    _check_autocast_2d("cpu", torch.bfloat16, name)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("name", ["top3", "attention"])
def test_2d_autocast_on_gpu(dtype, name) -> None:
    _check_autocast_2d("cuda", dtype, name)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("name", ["top3", "attention", "gated"])
@pytest.mark.parametrize("compile", [False, True])
def test_autocast_on_gpu(dtype, name, compile) -> None:
    _check_autocast("cuda", dtype, name, compile)


################################################################################
# Devices and memory
################################################################################


def test_memory_mapped_chunks(tmp_path) -> None:
    body = _body([(5, 2, 1), (3, 1, 1)], 2, 0)
    pool = cmpool.MaxPool(body, k=2, tile_size=50)
    data = np.random.default_rng(0).standard_normal((2, 2, 300))
    mm = np.memmap(tmp_path / "x.bin", dtype=np.float64, mode="w+", shape=data.shape)
    mm[:] = data
    mm.flush()
    x = torch.from_numpy(
        np.memmap(tmp_path / "x.bin", dtype=np.float64, mode="r+", shape=data.shape)
    )
    stream = pool.stream()
    _feed(stream, x, [64, 64])
    _assert_stream_matches_forward(pool, stream, torch.from_numpy(data))


@pytest.mark.gpu
def test_pinned_host_chunks_with_gpu_body() -> None:
    body = _body([(5, 2, 1), (3, 1, 1)], 2, 0).cuda()
    pool = cmpool.MaxPool(body, k=2, tile_size=64)
    x = torch.randn(2, 2, 1000, dtype=torch.float64)
    buffer = torch.empty(2, 2, 100, dtype=torch.float64).pin_memory()
    stream = pool.stream()
    for start in range(0, 1000, 100):
        buffer.copy_(x[:, :, start : start + 100])
        stream.update(buffer)
    _assert_stream_matches_forward(pool, stream, x)


@pytest.mark.gpu
def test_peak_device_memory_is_independent_of_stream_length() -> None:
    torch.manual_seed(0)
    body = nn.Sequential(
        nn.Conv1d(4, 32, 8, stride=4), nn.ReLU(), nn.Conv1d(32, 64, 4, stride=2)
    ).cuda()
    chunk = torch.randn(2, 4, 10_000).pin_memory()

    def peak(n: int) -> int:
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        stream = cmpool.Reduce(body, op="logsumexp", tile_size=8192).stream()
        for _ in range(n // chunk.shape[2]):
            stream.update(chunk)
        stream.result()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    peak(100_000)  # warm up allocator and cuDNN
    small = peak(200_000)
    large = peak(1_600_000)
    assert large / small < 1.1, (small, large)


@pytest.mark.gpu
@pytest.mark.parametrize("pin", [False, True])
@pytest.mark.parametrize("ndim", [2, 3])
def test_nd_host_chunks_with_gpu_body(ndim, pin) -> None:
    """Samples of different sizes, a grid and a padded body, with a reused chunk buffer."""
    torch.manual_seed(0)
    conv = (nn.Conv2d, nn.Conv3d)[ndim - 2]
    body = nn.Sequential(conv(2, 4, 5, 2, 2), nn.Tanh(), conv(4, 3, 3, padding=1)).double().cuda()
    shape = (90, 50) if ndim == 2 else (40, 30, 20)
    x = torch.randn(2, 2, *shape, dtype=torch.float64)
    lengths = torch.tensor([shape, [n - 9 for n in shape]])
    pools = [cmpool.MaxPool(body, traced=True, output_size=2, tile_size=16),
             cmpool.Reduce(body, traced=True, tile_size=16)]  # fmt: skip
    for pool in pools:
        buffer = torch.empty(2, 2, 10, *shape[1:], dtype=torch.float64)
        if pin:
            buffer = buffer.pin_memory()
        stream = pool.stream(lengths=lengths)
        for rows in x.split(10, dim=2):
            stream.update(buffer.copy_(rows))
        _assert_stream_matches_forward(pool, stream, x.cuda(), lengths=lengths)


@pytest.mark.gpu
def test_2d_peak_device_memory_follows_the_band_not_the_rows() -> None:
    torch.manual_seed(0)
    body = nn.Sequential(nn.Conv2d(3, 32, 5, stride=2), nn.ReLU(), nn.Conv2d(32, 64, 3)).cuda()

    def peak(rows: int, width: int, tile_rows: int = 256) -> int:
        chunk = torch.randn(1, 3, 100, width)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        stream = cmpool.Reduce(body, op="logsumexp", tile_size=(tile_rows, 256)).stream()
        for _ in range(rows // 100):
            stream.update(chunk)
        stream.result()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    peak(1000, 2000)  # warm up allocator and cuDNN
    assert peak(8000, 2000) / peak(1000, 2000) < 1.1
    # Wider input adds its rows to the buffer (and a copied chunk), not tile activations.
    wide, wider = peak(1000, 20_000), peak(1000, 40_000)
    row = 4 * 3 * 20_000  # bytes per row in the extra 20 000 columns
    assert 256 * row * 0.9 < wider - wide < (256 + 100) * row * 1.1, (wide, wider)
    assert peak(1000, 40_000, tile_rows=64) < 0.6 * wider


def test_top_1_keeps_its_dim() -> None:
    x = torch.randn(2, 3, 40, dtype=torch.float64)
    pool = cmpool.MaxPool(nn.Conv1d(3, 5, 3).double(), k=1)
    stream = pool.stream()
    stream.update(x)
    values, winners = stream.result(return_indices=True)
    expected, expected_winners = pool(x, return_indices=True)
    assert values.shape == (2, 5, 1) and torch.equal(winners, expected_winners)
    torch.testing.assert_close(values, expected)


@pytest.mark.parametrize(
    "other",
    [
        torch.zeros(2, 3, 8, 8), torch.zeros(1, 3, 8, 8, dtype=torch.float64),
        torch.zeros(2, 4, 8, 8, dtype=torch.float64), torch.zeros(2, 3, 8, 9, dtype=torch.float64),
        torch.zeros(2, 3, 8, dtype=torch.float64),
    ],
)  # fmt: skip
def test_chunks_must_match_the_first(other: Tensor) -> None:
    stream = cmpool.MaxPool(nn.Conv2d(3, 5, 3).double()).stream()
    stream.update(torch.zeros(2, 3, 8, 8, dtype=torch.float64))
    with pytest.raises(ValueError):
        stream.update(other)
