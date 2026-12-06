"""Streaming inference: `pool.stream()` vs the pool's forward on the whole input."""

from __future__ import annotations

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch import Tensor
from torch import nn
from torch._dynamo.testing import CompileCounter

import cmpool
from cmpool import AttentionPool

# Each layer: (kernel_size, stride, dilation). kernel 1 with stride > 1 gives
# bodies whose stride exceeds their receptive field.
_layer = st.tuples(st.integers(1, 5), st.integers(1, 3), st.integers(1, 2))
_op_name = st.sampled_from(["max", "top3", "sum", "mean", "logsumexp", "attention"])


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
    if name == "attention":
        op = AttentionPool(channels).double()
        with torch.no_grad():
            op.query.normal_()
        return cmpool.Reduce(body, op=op, **kwargs)
    return cmpool.Reduce(body, op=name, **kwargs)  # ty: ignore[invalid-argument-type]


def _feed(stream: cmpool.streaming.Stream, x: Tensor, sizes: list[int]) -> None:
    start = 0
    for t in sizes:
        stream.update(x[:, :, start : start + t])
        start += t
    stream.update(x[:, :, start:])


def _assert_stream_matches_forward(pool, stream, x: Tensor) -> None:
    with torch.no_grad():
        if isinstance(pool, cmpool.MaxPool):
            values, indices = pool(x, return_indices=True)
            stream_values, stream_indices = stream.result(return_indices=True)
            assert torch.equal(stream_indices, indices)
        else:
            values = pool(x)
            stream_values = stream.result()
    assert stream_values.dtype == values.dtype
    torch.testing.assert_close(stream_values, values, rtol=1e-10, atol=1e-12)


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
        n = pool.geometry.input_extent(3)[0]
    sizes = data.draw(st.lists(st.integers(0, n // 2 + 1), max_size=8))
    torch.manual_seed(seed)
    x = torch.randn(batch, 2, n, dtype=torch.float64)
    stream = pool.stream()
    _feed(stream, x, sizes)
    assert stream.length == n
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
# Errors
################################################################################


def test_result_before_any_input_raises() -> None:
    stream = cmpool.MaxPool(nn.Conv1d(1, 1, 3)).stream()
    with pytest.raises(ValueError, match="no input"):
        stream.result()


def test_short_input_without_pad_value_raises() -> None:
    stream = cmpool.MaxPool(nn.Conv1d(1, 1, 3)).stream()
    stream.update(torch.randn(1, 1, 2))
    with pytest.raises(ValueError, match="fewer than the receptive field"):
        stream.result()


def test_too_few_positions_for_k_raises() -> None:
    stream = cmpool.MaxPool(nn.Conv1d(1, 1, 3), k=5).stream()
    stream.update(torch.randn(1, 1, 6))
    with pytest.raises(ValueError, match="k=5"):
        stream.result()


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


def test_2d_body_raises() -> None:
    with pytest.raises(ValueError, match="1D"):
        cmpool.MaxPool(nn.Conv2d(1, 1, 3)).stream()


def test_train_mode_batch_norm_raises() -> None:
    body = nn.Sequential(nn.Conv1d(1, 2, 3), nn.BatchNorm1d(2))
    stream = cmpool.MaxPool(body, tile_size=10).stream()
    with pytest.raises(ValueError, match="train mode"):
        stream.update(torch.randn(1, 1, 30))


################################################################################
# Compile and devices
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
