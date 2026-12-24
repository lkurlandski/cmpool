"""Tests for the nn.Module wrappers."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from cmpool import AttentionPool
from cmpool import Geometry
from cmpool import MaxPool
from cmpool import Reduce
from cmpool import verify
from cmpool.functional import max_pool
from cmpool.functional import reduce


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
    rv, ri = max_pool(
        body, x, geometry=_GEOMETRY, lengths=lengths, tile_size=20, return_indices=True
    )
    assert torch.equal(i, ri)
    assert torch.equal(v, rv)


def test_max_pool_module_passes_k() -> None:
    body = _body()
    pool = MaxPool(body, k=3, tile_size=20)
    x = torch.randn(2, 2, 100, dtype=torch.float64)
    v, i = pool(x, return_indices=True)
    rv, ri = max_pool(body, x, k=3, tile_size=20, return_indices=True)
    assert torch.equal(i, ri)
    assert torch.equal(v, rv)
    assert "k=3" in repr(pool)


def test_max_pool_module_passes_output_size() -> None:
    body = _body()
    pool = MaxPool(body, output_size=5, tile_size=20)
    x = torch.randn(2, 2, 100, dtype=torch.float64)
    lengths = torch.tensor([100, 40])
    v, i = pool(x, lengths=lengths, return_indices=True)
    rv, ri = max_pool(body, x, output_size=5, lengths=lengths, return_indices=True)
    assert v.shape == (2, 3, 5)
    assert torch.equal(i, ri)
    assert torch.equal(v, rv)
    assert "output_size=5" in repr(pool)


def test_max_pool_module_state_dict_holds_only_body() -> None:
    body = _body()
    pool = MaxPool(body, geometry=_GEOMETRY)
    assert set(pool.state_dict()) == {f"body.{k}" for k in body.state_dict()}


def test_max_pool_module_infers_geometry() -> None:
    assert MaxPool(_body()).geometry == _GEOMETRY


def test_max_pool_module_rejects_invalid_body_at_construction() -> None:
    with pytest.raises(ValueError, match=r"body\.1 \(GroupNorm\)"):
        MaxPool(nn.Sequential(nn.Conv1d(2, 4, 3), nn.GroupNorm(2, 4)))


@pytest.mark.parametrize("op", ["sum", "mean", "logsumexp"])
def test_reduce_module_matches_functional(op) -> None:
    body = _body()
    pool = Reduce(body, op=op, tile_size=20)
    x = torch.randn(2, 2, 100, dtype=torch.float64)
    lengths = torch.tensor([100, 40])
    expected = reduce(body, x, op=op, lengths=lengths, tile_size=20)
    assert torch.equal(pool(x, lengths=lengths), expected)
    assert f"op='{op}'" in repr(pool)


def test_reduce_module_registers_attention_pool() -> None:
    pool = Reduce(_body(), op=AttentionPool(3))
    assert pool.geometry == _GEOMETRY
    assert set(pool.state_dict()) == {f"body.{k}" for k in _body().state_dict()} | {"op.query"}
    assert "AttentionPool(channels=3)" in repr(pool)


def test_reduce_module_with_several_queries() -> None:
    pool = Reduce(_body(), op=AttentionPool(3, hidden=5, gated=True, queries=4).double())
    op_keys = {k for k in pool.state_dict() if k.startswith("op.")}
    assert op_keys == {
        "op.query", "op.tanh.weight", "op.tanh.bias", "op.gate.weight", "op.gate.bias"
    }  # fmt: skip
    assert pool(torch.randn(2, 2, 50, dtype=torch.float64)).shape == (2, 3, 4)


def test_reduce_module_rejects_bad_op_at_construction() -> None:
    with pytest.raises(ValueError, match="op must be one of"):
        Reduce(_body(), op="max")  # ty: ignore[invalid-argument-type]


def test_reduce_module_check_runs_probes() -> None:
    Reduce(_body(), tile_size=20).check(torch.randn(2, 2, 50, dtype=torch.float64))
    with pytest.raises(ValueError, match="too small to probe"):
        Reduce(_body()).check(torch.randn(2, 2, 5, dtype=torch.float64))


################################################################################
# DDP
################################################################################


class _Net(nn.Module):
    def __init__(self, attention: bool) -> None:
        super().__init__()
        if attention:
            self.pool = Reduce(_body(), op=AttentionPool(3).double(), tile_size=20)
        else:
            self.pool = MaxPool(_body(), geometry=_GEOMETRY, tile_size=20)
        torch.manual_seed(1)
        self.head = nn.Linear(3, 1).double()

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(x, lengths=lengths)).mean()


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(2)
    return torch.randn(4, 2, 100, dtype=torch.float64), torch.tensor([100, 37, 80, 12])


def _ddp_worker(rank: int, world_size: int, init_file: str, out_file: str, attention: bool) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
    )
    try:
        model = DistributedDataParallel(_Net(attention))
        x, lengths = _batch()
        shard = slice(2 * rank, 2 * rank + 2)
        model(x[shard], lengths[shard]).backward()
        if rank == 0:
            torch.save([p.grad for p in model.parameters()], out_file)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("attention", [False, True], ids=["max_pool", "attention_reduce"])
def test_ddp_gradients_match_single_process(tmp_path, attention) -> None:
    out_file = str(tmp_path / "grads.pt")
    mp.spawn(_ddp_worker, args=(2, str(tmp_path / "init"), out_file, attention), nprocs=2)
    model = _Net(attention)
    model(*_batch()).backward()
    for g, rg in zip(torch.load(out_file), [p.grad for p in model.parameters()], strict=True):
        torch.testing.assert_close(g, rg)


def test_default_device_does_not_matter():
    """`torch.set_default_device("cuda")` is common; "meta" fails wherever a device is missing."""
    body = nn.Sequential(nn.Conv1d(4, 4, 3, padding=1), nn.Dropout(0.3)).double()
    x = torch.randn(2, 4, 40, dtype=torch.float64)
    lengths = torch.tensor([20, 40])
    pool = MaxPool(body, traced=True, tile_size=8, pad_value=0.0)

    def calls():
        yield pool(x, lengths=lengths)
        yield MaxPool(body, traced=True, tile_size=8, algorithm="tiles", k=2)(x)
        yield MaxPool(body, traced=True, tile_size=8, output_size=3)(x, lengths=lengths)
        yield Reduce(body, traced=True, tile_size=8)(x, lengths=lengths)
        for sizes in (None, lengths):
            stream = pool.stream(lengths=sizes)
            stream.update(x)
            yield stream.result()
        pool.check(x)
        assert verify(pool, x, lengths=lengths).ok

    torch.manual_seed(0)
    want = list(calls())
    torch.manual_seed(0)
    torch.set_default_device("meta")
    try:
        got = list(calls())
    finally:
        torch.set_default_device(None)
    for a, b in zip(got, want, strict=True):
        assert torch.equal(a, b)
