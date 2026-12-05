"""Tests for the nn.Module wrappers."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from cmpool import Geometry
from cmpool import MaxPool
from cmpool.functional import max_pool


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
    rv, ri = max_pool(body, x, geometry=_GEOMETRY, lengths=lengths, return_indices=True)
    assert torch.equal(i, ri)
    assert torch.equal(v, rv)


def test_max_pool_module_passes_k() -> None:
    body = _body()
    pool = MaxPool(body, k=3, tile_size=20)
    x = torch.randn(2, 2, 100, dtype=torch.float64)
    v, i = pool(x, return_indices=True)
    rv, ri = max_pool(body, x, k=3, return_indices=True)
    assert torch.equal(i, ri)
    assert torch.equal(v, rv)
    assert "k=3" in repr(pool)


def test_max_pool_module_state_dict_holds_only_body() -> None:
    body = _body()
    pool = MaxPool(body, geometry=_GEOMETRY)
    assert set(pool.state_dict()) == {f"body.{k}" for k in body.state_dict()}


def test_max_pool_module_infers_geometry() -> None:
    assert MaxPool(_body()).geometry == _GEOMETRY


def test_max_pool_module_rejects_invalid_body_at_construction() -> None:
    with pytest.raises(ValueError, match=r"body\.1 \(GroupNorm\)"):
        MaxPool(nn.Sequential(nn.Conv1d(2, 4, 3), nn.GroupNorm(2, 4)))


################################################################################
# DDP
################################################################################


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pool = MaxPool(_body(), geometry=_GEOMETRY, tile_size=20)
        torch.manual_seed(1)
        self.head = nn.Linear(3, 1).double()

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(x, lengths=lengths)).mean()


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(2)
    return torch.randn(4, 2, 100, dtype=torch.float64), torch.tensor([100, 37, 80, 12])


def _ddp_worker(rank: int, world_size: int, init_file: str, out_file: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
    )
    try:
        model = DistributedDataParallel(_Net())
        x, lengths = _batch()
        shard = slice(2 * rank, 2 * rank + 2)
        model(x[shard], lengths[shard]).backward()
        if rank == 0:
            torch.save([p.grad for p in model.parameters()], out_file)
    finally:
        dist.destroy_process_group()


def test_ddp_gradients_match_single_process(tmp_path) -> None:
    out_file = str(tmp_path / "grads.pt")
    mp.spawn(_ddp_worker, args=(2, str(tmp_path / "init"), out_file), nprocs=2)
    model = _Net()
    model(*_batch()).backward()
    for g, rg in zip(torch.load(out_file), [p.grad for p in model.parameters()], strict=True):
        torch.testing.assert_close(g, rg)
