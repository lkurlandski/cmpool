"""Dense reductions: `functional.reduce` and `AttentionPool` vs the naive reference."""

from __future__ import annotations

import math
from typing import Any
from typing import cast

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch import Tensor
from torch import nn
from torch._dynamo.testing import CompileCounter

import cmpool
from cmpool import AttentionPool
from cmpool import Geometry
from cmpool._reductions import ReduceOp
from cmpool._reference import reference_reduce
from cmpool.functional import reduce

# Each layer: (kernel_size, stride, dilation).
_layer = st.tuples(st.integers(1, 5), st.integers(1, 3), st.integers(1, 2))

_ATTENTION: dict[str, dict[str, Any]] = {
    "attention": {},
    "attention_1q": {"queries": 1},
    "attention_3q": {"queries": 3},
    "tanh": {"hidden": 5},
    "tanh_3q": {"hidden": 5, "queries": 3},
    "gated": {"hidden": 5, "gated": True},
    "gated_3q": {"hidden": 5, "gated": True, "queries": 3},
}
_op_name = st.sampled_from(["sum", "mean", "logsumexp", *_ATTENTION])


def _body(layers: list[tuple[int, int, int]], c_in: int, seed: int, ndim: int = 1) -> nn.Module:
    """
    Unpadded conv stack with Tanh in between; C_out = 2 + len(layers).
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


def _attention(channels: int, seed: int = 0, name: str = "attention") -> AttentionPool:
    """
    Double-precision AttentionPool with random (non-zero) queries.
    """
    torch.manual_seed(seed)
    op = AttentionPool(channels, **_ATTENTION[name]).double()
    with torch.no_grad():
        op.query.normal_()
    return op


def _op(name: str, channels: int, seed: int = 0) -> ReduceOp:
    return _attention(channels, seed, name) if name in _ATTENTION else cast(ReduceOp, name)


def _grads(body: nn.Module, op, x: Tensor, values: Tensor) -> list[Tensor]:
    torch.manual_seed(123)
    weights = torch.randn_like(values)
    params = [x, *body.parameters()]
    if isinstance(op, AttentionPool):
        params += op.parameters()
    return list(torch.autograd.grad((values * weights).sum(), params))


def _assert_matches_reference(body: nn.Module, x: Tensor, op, **kwargs) -> None:
    tile_size = kwargs.pop("tile_size", None)
    x = x.detach().requires_grad_()
    v = reduce(body, x, op=op, tile_size=tile_size, **kwargs)
    rv = reference_reduce(body, x, op=op, **kwargs)
    assert v.dtype == torch.float64
    torch.testing.assert_close(v, rv, rtol=1e-10, atol=1e-12)
    for g, rg in zip(_grads(body, op, x, v), _grads(body, op, x, rv), strict=True):
        torch.testing.assert_close(g, rg, rtol=1e-10, atol=1e-12)


################################################################################
# Equivalence
################################################################################


@given(
    layers=st.lists(_layer, min_size=1, max_size=3),
    name=_op_name,
    batch=st.integers(1, 3),
    extra=st.integers(0, 60),
    tile_size=st.integers(1, 80),
    seed=st.integers(0, 2**16),
    data=st.data(),
)
def test_matches_reference_1d(layers, name, batch, extra, tile_size, seed, data) -> None:
    geometry = _geometry(layers)
    r = geometry.receptive_field[0]
    n = r + extra
    lengths = data.draw(st.lists(st.integers(r, n), min_size=batch, max_size=batch))
    body = _body(layers, 2, seed)
    torch.manual_seed(seed)
    x = torch.randn(batch, 2, n, dtype=torch.float64)
    op = _op(name, 2 + len(layers), seed)
    _assert_matches_reference(
        body, x, op, geometry=geometry, lengths=torch.tensor(lengths), tile_size=tile_size
    )


@given(
    layers=st.lists(_layer, min_size=1, max_size=2),
    name=_op_name,
    extra=st.tuples(st.integers(0, 12), st.integers(0, 12)),
    tile_size=st.tuples(st.integers(1, 20), st.integers(1, 20)),
    seed=st.integers(0, 2**16),
    data=st.data(),
)
def test_matches_reference_2d(layers, name, extra, tile_size, seed, data) -> None:
    geometry = _geometry(layers, ndim=2)
    size = tuple(r + e for r, e in zip(geometry.receptive_field, extra, strict=True))
    lengths = [
        [data.draw(st.integers(r, s)) for r, s in zip(geometry.receptive_field, size, strict=True)]
        for _ in range(2)
    ]
    body = _body(layers, 2, seed, ndim=2)
    torch.manual_seed(seed)
    x = torch.randn(2, 2, *size, dtype=torch.float64)
    op = _op(name, 2 + len(layers), seed)
    _assert_matches_reference(
        body, x, op, geometry=geometry, lengths=torch.tensor(lengths), tile_size=tile_size
    )


@given(
    layers=st.lists(_layer, min_size=1, max_size=2),
    name=_op_name,
    extra=st.tuples(st.integers(0, 5), st.integers(0, 5), st.integers(0, 5)),
    tile_size=st.tuples(st.integers(1, 10), st.integers(1, 10), st.integers(1, 10)),
    seed=st.integers(0, 2**16),
    data=st.data(),
)
def test_matches_reference_3d(layers, name, extra, tile_size, seed, data) -> None:
    geometry = _geometry(layers, ndim=3)
    size = tuple(r + e for r, e in zip(geometry.receptive_field, extra, strict=True))
    lengths = [
        [data.draw(st.integers(r, s)) for r, s in zip(geometry.receptive_field, size, strict=True)]
        for _ in range(2)
    ]
    body = _body(layers, 1, seed, ndim=3)
    torch.manual_seed(seed)
    x = torch.randn(2, 1, *size, dtype=torch.float64)
    op = _op(name, 2 + len(layers), seed)
    _assert_matches_reference(
        body, x, op, geometry=geometry, lengths=torch.tensor(lengths), tile_size=tile_size
    )


@pytest.mark.parametrize("name", ["sum", "mean", "logsumexp", "attention", "gated_3q"])
@pytest.mark.parametrize("n", [3, 30])
def test_pad_value_matches_reference(name, n) -> None:
    layers = [(5, 2, 1), (3, 1, 1)]
    body = _body(layers, 2, 0)
    x = torch.randn(3, 2, n, dtype=torch.float64)
    _assert_matches_reference(
        body, x, _op(name, 4), geometry=_geometry(layers), lengths=torch.tensor([n, 2, 1]),
        pad_value=0.5, tile_size=20,
    )  # fmt: skip


@pytest.mark.parametrize("name", ["logsumexp", *_ATTENTION])
def test_tiles_without_valid_positions_give_finite_gradients(name) -> None:
    # Sample 1 is valid in the first tile only; all later tiles are masked for it.
    layers = [(5, 2, 1), (3, 1, 1)]
    body = _body(layers, 2, 0)
    x = torch.randn(2, 2, 400, dtype=torch.float64, requires_grad=True)
    op = _op(name, 4)
    values = reduce(body, x, op=op, lengths=torch.tensor([400, 12]), tile_size=20)
    values.sum().backward()
    assert torch.isfinite(values).all()
    params = [x, *body.parameters()]
    if isinstance(op, AttentionPool):
        params += op.parameters()
    grads = [p.grad for p in params]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("name", ["sum", "mean", "logsumexp", "attention"])
def test_pad_value_matches_reference_2d(name) -> None:
    # Sample 1 is short in dim 0 only, sample 2 in both; the input is narrower than R in dim 1.
    layers = [(3, 1, 1), (2, 2, 1)]  # R = 4
    body = _body(layers, 2, 0, ndim=2)
    x = torch.randn(3, 2, 10, 3, dtype=torch.float64)
    _assert_matches_reference(
        body, x, _op(name, 4), geometry=_geometry(layers, ndim=2),
        lengths=torch.tensor([[10, 3], [2, 3], [1, 1]]), pad_value=-1.0, tile_size=3,
    )  # fmt: skip


@pytest.mark.parametrize("junk", [math.nan, math.inf])
@pytest.mark.parametrize("name", ["sum", "logsumexp", "attention", "gated", "gated_3q"])
def test_non_finite_input_past_the_end_leaves_gradients_finite(junk, name) -> None:
    # Tiles run the body on the junk past sample 1's end too; their outputs are
    # masked, but 0 * inf in the backward of the layers would still give NaN.
    layers = [(5, 2, 1), (3, 1, 1)]
    body = _body(layers, 2, 0)
    x = torch.randn(2, 2, 60, dtype=torch.float64)
    x[1, :, 17:] = junk
    _assert_matches_reference(
        body, x, _op(name, 4), geometry=_geometry(layers), lengths=torch.tensor([60, 17]),
        tile_size=8,
    )  # fmt: skip


def _special(n: int, pattern: str) -> Tensor:
    """
    (2, 2, n) input holding special values; sample 1 is cut to n // 3 by lengths.
    """
    torch.manual_seed(0)
    x = torch.randn(2, 2, n, dtype=torch.float64)
    if pattern == "all_neg_inf":
        x[:] = -math.inf
    elif pattern == "neg_inf_run":  # whole tiles of -inf, and all of sample 1
        x[0, :, 5:30] = -math.inf
        x[1] = -math.inf
    elif pattern == "pos_inf":
        x[..., ::7] = math.inf
    elif pattern == "both_inf":
        x[..., ::5] = math.inf
        x[..., 2::5] = -math.inf
    else:
        x[..., 3::11] = math.nan
    return x


@pytest.mark.parametrize("pattern", ["all_neg_inf", "neg_inf_run", "pos_inf", "both_inf", "nan"])
@pytest.mark.parametrize("name", ["sum", "mean", "logsumexp", *_ATTENTION])
@pytest.mark.parametrize("tile_size", [1, 3, None])
def test_special_values_match_reference(pattern, name, tile_size) -> None:
    # Values only: with non-finite outputs torch's own gradients are NaN or
    # arbitrary, and a tiled combine need not reproduce them.
    body = nn.Conv1d(2, 2, 1, groups=2, bias=False).double()
    nn.init.ones_(body.weight)
    x = _special(40, pattern)
    lengths = torch.tensor([40, 13])
    op = _op(name, 2)
    v = reduce(body, x, op=op, lengths=lengths, tile_size=tile_size)
    rv = reference_reduce(body, x, op=op, lengths=lengths, geometry=Geometry(1))
    torch.testing.assert_close(v, rv, rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("name", ["attention", "gated_3q"])
@pytest.mark.parametrize("tile_size", [1, 7, 23, 1000, None])
def test_tile_size_does_not_change_results(tile_size, name) -> None:
    layers = [(5, 2, 1), (3, 1, 2)]
    body = _body(layers, 2, 0)
    x = torch.randn(2, 2, 300, dtype=torch.float64)
    op = _attention(4, name=name)
    full = reduce(body, x, op=op, tile_size=10_000)
    torch.testing.assert_close(reduce(body, x, op=op, tile_size=tile_size), full)


@pytest.mark.parametrize("name", list(_ATTENTION))
def test_very_large_scores_stay_finite(name) -> None:
    body = _body([(5, 2, 1)], 2, 0)
    op = _attention(3, name=name)
    with torch.no_grad():
        op.query.mul_(1e6)
    x = torch.randn(2, 2, 100, dtype=torch.float64)
    values = reduce(body, x, op=op, tile_size=20)
    assert values.isfinite().all()
    torch.testing.assert_close(values, reference_reduce(body, x, op=op))


def test_without_grad_matches_with_grad() -> None:
    body = _body([(5, 2, 1)], 2, 0)
    x = torch.randn(2, 2, 100, dtype=torch.float64)
    with torch.no_grad():
        values = reduce(body, x, op="logsumexp", tile_size=20)
    assert not values.requires_grad
    torch.testing.assert_close(values, reduce(body, x, op="logsumexp", tile_size=20))


def test_memory_mapped_input(tmp_path) -> None:
    body = _body([(5, 2, 1)], 2, 0)
    path = tmp_path / "x.npy"
    x = torch.randn(2, 2, 200, dtype=torch.float64)
    torch.save(x, path)
    mapped = torch.load(path, mmap=True)
    torch.testing.assert_close(
        reduce(body, mapped, tile_size=30), reference_reduce(body, x, op="mean")
    )


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["attention", "gated_3q"])
def test_host_input_with_gpu_body(name) -> None:
    body = _body([(5, 2, 1), (3, 1, 1)], 2, 0).cuda()
    op = _attention(4, name=name).cuda()
    x = torch.randn(2, 2, 300, dtype=torch.float64).pin_memory().requires_grad_()
    values = reduce(body, x, op=op, tile_size=40)
    assert values.device.type == "cuda"
    ref = reference_reduce(body, x, op=op)
    torch.testing.assert_close(values, ref)
    for g, rg in zip(_grads(body, op, x, values), _grads(body, op, x, ref), strict=True):
        torch.testing.assert_close(g, rg)
    assert x.grad is None  # _grads uses autograd.grad


@pytest.mark.gpu
@pytest.mark.parametrize("op", ["mean", "logsumexp"])
def test_host_input_without_grad_with_gpu_body(op: ReduceOp) -> None:
    # Without grad, tile inputs are prefetched on a side stream.
    body = _body([(3, 2, 1), (3, 1, 1)], 2, 0, ndim=2).cuda()
    x = torch.randn(3, 2, 61, 47, dtype=torch.float64).pin_memory()
    with torch.no_grad():
        values = reduce(body, x, op=op, tile_size=13)
    torch.testing.assert_close(values, reference_reduce(body, x, op=op))


################################################################################
# Backward recomputes tiles
################################################################################


@cmpool.local(receptive_field=5, stride=2)
class _Counter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(2, 3, 5, stride=2)
        self.calls = 0

    def forward(self, x: Tensor) -> Tensor:
        self.calls += 1
        return self.conv(x)


def test_backward_runs_each_tile_once_more() -> None:
    body = _Counter()
    x = torch.randn(2, 2, 200)
    values = reduce(body, x, tile_size=40)
    tiles = body.calls
    assert tiles > 1
    values.sum().backward()
    assert body.calls == 2 * tiles


################################################################################
# Arguments and errors
################################################################################


@pytest.mark.parametrize("op", ["max", None, 3, nn.Linear(2, 2)])
def test_bad_op_raises(op) -> None:
    with pytest.raises(ValueError, match="op must be one of"):
        reduce(_body([(5, 2, 1)], 2, 0), torch.randn(1, 2, 20, dtype=torch.float64), op=op)


def test_attention_pool_with_wrong_channels_raises() -> None:
    body = _body([(5, 2, 1)], 2, 0)  # C_out = 3
    with pytest.raises(ValueError, match=r"Use AttentionPool\(3\)"):
        reduce(body, torch.randn(1, 2, 20, dtype=torch.float64), op=AttentionPool(5).double())


@pytest.mark.parametrize("channels", [0, -1, 2.0, True])
def test_attention_pool_rejects_bad_channels(channels) -> None:
    with pytest.raises(ValueError, match="channels"):
        AttentionPool(channels)


@pytest.mark.parametrize("name", ["hidden", "queries"])
@pytest.mark.parametrize("value", [0, -1, 2.0, True])
def test_attention_pool_rejects_bad_sizes(name, value) -> None:
    with pytest.raises(ValueError, match=name):
        AttentionPool(4, **{name: value})


def test_attention_pool_rejects_a_gate_without_hidden() -> None:
    with pytest.raises(ValueError, match="Pass hidden"):
        AttentionPool(4, gated=True)


def test_attention_pool_over_one_channel_is_the_mean() -> None:
    body = nn.Conv1d(2, 1, 3).double()
    x = torch.randn(2, 2, 30, dtype=torch.float64)
    torch.testing.assert_close(
        reduce(body, x, op=AttentionPool(1).double()), reduce(body, x, op="mean")
    )


def test_geometry_contradicting_the_body_raises() -> None:
    with pytest.raises(ValueError, match="does not match"):
        reduce(_body([(5, 2, 1)], 2, 0), torch.randn(1, 2, 50).double(), geometry=Geometry(5, 1))


def test_short_sample_raises_without_pad_value() -> None:
    body = _body([(5, 2, 1)], 2, 0)
    x = torch.randn(2, 2, 20, dtype=torch.float64)
    with pytest.raises(ValueError, match=r"Sample 1 .* pad_value"):
        reduce(body, x, lengths=torch.tensor([20, 4]))


@pytest.mark.parametrize("module", [nn.BatchNorm1d(2), nn.Dropout(0.1)])
def test_train_mode_module_raises(module) -> None:
    body = nn.Sequential(module, nn.Conv1d(2, 3, 5))
    with pytest.raises(ValueError, match="train mode"):
        reduce(body, torch.randn(2, 2, 20))


################################################################################
# AttentionPool
################################################################################


@pytest.mark.parametrize("name", list(_ATTENTION))
def test_attention_pool_matches_its_formulas(name) -> None:
    # The reference pools with the op itself, so check the op against plain loops.
    options = _ATTENTION[name]
    op = _attention(4, name=name)
    y = torch.randn(2, 4, 3, 5, dtype=torch.float64)
    values = op(y)
    queries = op.query if "queries" in options else op.query[None]
    weights = {k: v for k, v in op.state_dict().items() if k != "query"}
    expected = torch.empty(2, 4, len(queries), dtype=torch.float64)
    for b in range(2):
        for q, query in enumerate(queries):
            total, average = 0.0, torch.zeros(4, dtype=torch.float64)
            for i in range(3):
                for j in range(5):
                    h = f = y[b, :, i, j]
                    if "hidden" in options:
                        f = torch.tanh(weights["tanh.weight"] @ h + weights["tanh.bias"])
                    if "gated" in options:
                        gate = weights["gate.weight"] @ h + weights["gate.bias"]
                        f = f / (1 + torch.exp(-gate))
                    weight = math.exp(float(query @ f))
                    total += weight
                    average += weight * h
            expected[b, :, q] = average / total
    if "queries" not in options:
        expected = expected[:, :, 0]
    assert values.shape == expected.shape
    torch.testing.assert_close(values, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", ["attention", "tanh", "gated"])
def test_attention_pool_starts_as_mean(name) -> None:
    y = torch.randn(2, 3, 4, 5)
    torch.testing.assert_close(AttentionPool(3, **_ATTENTION[name])(y), y.flatten(2).mean(dim=2))


def test_attention_pool_queries_start_different() -> None:
    query = AttentionPool(3, queries=4).query
    assert query.shape == (4, 3)
    assert len(query.unique(dim=0)) == 4


def test_attention_pool_hidden_layers_train_from_the_second_step() -> None:
    torch.manual_seed(0)
    op = AttentionPool(3, hidden=5, gated=True)
    optimizer = torch.optim.SGD(op.parameters(), lr=0.1)
    y = torch.randn(2, 3, 20)
    for _ in range(2):
        optimizer.zero_grad()
        op(y).square().sum().backward()
        optimizer.step()
    assert op.tanh is not None and op.gate is not None
    for layer in (op.tanh, op.gate):
        assert layer.weight.grad is not None and layer.weight.grad.abs().sum() > 0


def test_attention_pool_loads_a_state_dict_with_only_the_query() -> None:
    op = AttentionPool(3)
    op.load_state_dict({"query": torch.tensor([1.0, 2.0, 3.0])}, strict=True)
    assert op.query.tolist() == [1.0, 2.0, 3.0]


def test_attention_pool_repr_shows_its_options() -> None:
    assert repr(AttentionPool(3, queries=2)) == "AttentionPool(channels=3, queries=2)"
    assert "channels=3, hidden=5, gated=True" in repr(AttentionPool(3, hidden=5, gated=True))


def test_attention_pool_follows_the_highest_score() -> None:
    pool = AttentionPool(2)
    with torch.no_grad():
        pool.query.copy_(torch.tensor([100.0, 0.0]))
    y = torch.tensor([[[0.0, 1.0, 0.5], [7.0, 8.0, 9.0]]])
    torch.testing.assert_close(pool(y), torch.tensor([[1.0, 8.0]]))


################################################################################
# Compile and autocast
################################################################################


@pytest.mark.parametrize("name", ["attention", "gated_3q"])
def test_attention_pool_compiles_as_a_layer(name) -> None:
    torch.compiler.reset()
    op = _attention(4, name=name)
    compiled = torch.compile(op, backend="aot_eager", fullgraph=True)
    y = torch.randn(2, 4, 6, 5, dtype=torch.float64)
    torch.testing.assert_close(compiled(y), op(y))


@pytest.mark.parametrize("name", ["attention", "gated_3q"])
def test_compile_options_dict_matches_eager_with_bounded_recompiles(name) -> None:
    torch.compiler.reset()
    counter = CompileCounter()
    layers = [(5, 2, 1), (3, 1, 1)]
    body = _body(layers, 2, 0).float()
    op = _attention(4, name=name).float()
    for n in [20, 50, 100, 333, 1000]:
        x = torch.randn(2, 2, n)
        params = [*body.parameters(), *op.parameters()]
        y = reduce(body, x, op=op, tile_size=40, compile_options={"backend": counter})
        grads = torch.autograd.grad(y.sum(), params)
        ry = reduce(body, x, op=op, tile_size=40, compile_options=False)
        rgrads = torch.autograd.grad(ry.sum(), params)
        torch.testing.assert_close(y, ry)
        for g, rg in zip(grads, rgrads, strict=True):
            torch.testing.assert_close(g, rg)
    # One tile shape, whatever the input size.
    assert counter.frame_count == 1


_DTYPES: list[torch.dtype] = []


@torch.compiler.disable
def _record(y: Tensor) -> None:
    # NOTE: eager and global, so the list stays out of dynamo's guards. A guard
    # on its length would recompile the body for the backward recompute, and
    # the checkpoint rejects a recompute that saves different tensors.
    _DTYPES.append(y.dtype)


@cmpool.local(receptive_field=5, stride=2)
class _DtypeRecorder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(2, 4, 5, stride=2)

    def forward(self, x: Tensor) -> Tensor:
        y = self.conv(x)
        _record(y)
        return y


def _check_autocast(device: str, dtype: torch.dtype, compile: bool, name: str) -> None:
    torch.manual_seed(0)
    _DTYPES.clear()
    body = _DtypeRecorder().to(device)
    op = _attention(4, name=name).float().to(device)
    x = torch.randn(2, 2, 300, device=device)
    options = {"backend": "inductor" if device == "cuda" else "eager"} if compile else False
    with torch.autocast(device, dtype=dtype):
        values = reduce(body, x, op=op, tile_size=40, compile_options=options)
        values.sum().backward()
        ref = reference_reduce(body, x, op=op)
    assert set(_DTYPES) == {dtype}  # forward and backward recompute both under autocast
    assert values.dtype == torch.float32
    assert all(
        p.grad is not None and p.grad.dtype == torch.float32
        for m in (body, op)
        for p in m.parameters()
    )
    torch.testing.assert_close(values, ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("name", ["attention", "gated_3q"])
def test_autocast_bf16_on_cpu(name) -> None:
    _check_autocast("cpu", torch.bfloat16, compile=False, name=name)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("compile", [False, True])
@pytest.mark.parametrize("name", ["attention", "gated_3q"])
def test_autocast_on_gpu(dtype, compile, name) -> None:
    _check_autocast("cuda", dtype, compile, name)


################################################################################
# Memory
################################################################################


@pytest.mark.gpu
@pytest.mark.parametrize("options", [{}, {"hidden": 32, "gated": True, "queries": 4}])
def test_peak_device_memory_is_independent_of_input_size(options) -> None:
    torch.manual_seed(0)
    body = nn.Sequential(
        nn.Conv1d(4, 32, 8, stride=4), nn.ReLU(), nn.Conv1d(32, 64, 4, stride=2)
    ).cuda()
    op = AttentionPool(64, **options).cuda()

    def peak(n: int) -> int:
        x = torch.randn(2, 4, n).pin_memory()  # stays on the host
        body.zero_grad(set_to_none=True)
        op.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        reduce(body, x, op=op, tile_size=8192).sum().backward()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    peak(100_000)  # warm up allocator and cuDNN
    small = peak(200_000)
    large = peak(1_600_000)
    assert large / small < 1.1, (small, large)
