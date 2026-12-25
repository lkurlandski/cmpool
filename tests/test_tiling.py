"""Tests of the shared runtime that the pools' equivalence tests do not pin down."""

from __future__ import annotations

import warnings

import pytest
import torch
from torch import Tensor
from torch import nn

import cmpool
from cmpool import Geometry
from cmpool._tiling import Staging
from cmpool._tiling import _copy_box
from cmpool._tiling import _cudart
from cmpool._tiling import compute_device
from cmpool._tiling import resolve_tile_size


def test_default_tile_size_grows_with_dims_and_halo() -> None:
    assert resolve_tile_size(Geometry(5, 2), None) == (2**20,)
    assert resolve_tile_size(Geometry((5, 5), (2, 2)), None) == (2048, 2048)
    assert resolve_tile_size(Geometry((5,) * 3, (2,) * 3), None) == (384,) * 3
    # A side is at least 4 halos (R - S) and at least R.
    assert resolve_tile_size(Geometry((1000, 5), (8, 2)), None) == (3968, 2048)
    assert resolve_tile_size(Geometry((400,) * 3, (400,) * 3), None) == (400,) * 3
    assert resolve_tile_size(Geometry(5, 2), 40) == 40


class _WithBuffer(nn.Module):
    def __init__(self, device: str) -> None:
        super().__init__()
        self.scale: Tensor
        self.register_buffer("scale", torch.ones(1, device=device))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.scale


def test_compute_device_is_the_body_tensors_else_the_input() -> None:
    x = torch.zeros(1, 1, 4, device="meta")
    assert compute_device(nn.Conv1d(1, 1, 1), x) == torch.device("cpu")  # a parameter
    assert compute_device(_WithBuffer("cpu"), x) == torch.device("cpu")  # a buffer
    assert compute_device(nn.ReLU(), x) == torch.device("meta")  # no tensors: the input's
    assert compute_device(nn.ReLU(), x, nn.Linear(1, 1)) == torch.device("cpu")  # the op's


@pytest.mark.gpu
@pytest.mark.parametrize("grad", [True, False])
@pytest.mark.parametrize("op", ["max", "mean"])
def test_pinned_host_memory_stays_flat_over_steps(op: str, grad: bool) -> None:
    # Strided 2D tile slices of host input are staged in pinned memory.
    body = nn.Sequential(nn.Conv2d(3, 8, 4, stride=4), nn.GELU(), nn.Conv2d(8, 8, 3)).cuda()
    if op == "max":
        pool = cmpool.MaxPool(body, tile_size=128)
    else:
        pool = cmpool.Reduce(body, op="mean", tile_size=128)
    x = torch.randn(2, 3, 1024, 1024).pin_memory()

    def step() -> None:
        with torch.set_grad_enabled(grad):
            y = pool(x).sum()
        if grad:
            y.backward()
        torch.cuda.synchronize()

    step()
    allocations = torch.cuda.host_memory_stats()["num_host_alloc"]
    for _ in range(10):
        step()
    assert torch.cuda.host_memory_stats()["num_host_alloc"] == allocations


@pytest.mark.gpu
def test_staging_uses_two_pinned_buffers_in_turn() -> None:
    # One buffer per copy from torch's caching host allocator grew its pool
    # without bound when the host ran ahead of the device (large inputs only).
    x = torch.randn(4, 3, 300, 300)  # pageable: gathered in the pinned buffers
    staging = Staging(torch.device("cuda"))
    staging.move(x[..., :100, :100])  # the largest: later copies fit in the same buffers
    staging.move(x[..., :100, :100])
    allocations = torch.cuda.host_memory_stats()["num_host_alloc"]
    for i in range(20):
        part = x[..., i : i + 50 + i, 7:90]
        assert torch.equal(staging.move(part).cpu(), part)
    assert torch.cuda.host_memory_stats()["num_host_alloc"] == allocations


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float64])
def test_staging_copies_boxes_of_pinned_input_directly(dtype: torch.dtype) -> None:
    # 1D (one 2D copy), 2D (one 3D copy), 3D (a 3D copy per sample and channel),
    # odd offsets and sizes, a single row, and a box cut to one sample.
    assert _cudart() is not None
    x1 = (torch.randn(3, 2, 1001) * 50).to(dtype).pin_memory()
    x2 = (torch.randn(3, 2, 61, 47) * 50).to(dtype).pin_memory()
    x3 = (torch.randn(2, 3, 19, 23, 17) * 50).to(dtype).pin_memory()
    boxes = [
        x1[..., 5:700],
        x2[..., 3:40, 7:46],
        x2[..., 9:10, :],
        x3[..., 1:18, 2:21, 3:16],
        x3[1:2, :, 4:9, :, 5:6],
    ]
    staging = Staging(torch.device("cuda"))
    allocations = torch.cuda.host_memory_stats()["num_host_alloc"]
    for box in boxes:
        moved = staging.move(box)
        assert moved.is_cuda and moved.is_contiguous()
        assert torch.equal(moved.cpu(), box)
    # No pinned staging buffer: the copies read the input itself.
    assert torch.cuda.host_memory_stats()["num_host_alloc"] == allocations


@pytest.mark.gpu
def test_host_input_off_the_fast_path_warns_unless_silenced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = cmpool.MaxPool(nn.Conv1d(2, 4, 4, stride=4)).cuda()
    x = torch.randn(2, 2, 400)
    with pytest.warns(UserWarning, match="not in pinned memory") as caught:
        pool(x)
    assert [w.filename for w in caught] == [__file__]  # it points at the call above
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pool(x)  # only once per body
        pool(x.pin_memory())
        monkeypatch.setenv("CMPOOL_NO_SLOW_COPY_WARNING", "1")
        cmpool.MaxPool(nn.Conv1d(2, 4, 4, stride=4)).cuda()(x)


@pytest.mark.gpu
def test_staging_copies_any_layout() -> None:
    """Boxes, permuted, stepped and expanded views of pinned tensors."""
    staging = Staging(torch.device("cuda"))
    generator = torch.Generator().manual_seed(0)

    def pick(low: int, high: int) -> int:
        return int(torch.randint(low, high, (), generator=generator))

    for i in range(600):
        shape = [pick(1, 12) for _ in range(pick(3, 6))]
        view = (torch.randn(shape, generator=generator) * 50).pin_memory()
        if i % 3 == 0:
            view = view.permute(torch.randperm(len(shape), generator=generator).tolist())
        starts = [pick(0, n) for n in view.shape]
        view = view[
            tuple(slice(a, pick(a + 1, n + 1)) for a, n in zip(starts, view.shape, strict=True))
        ]
        if i % 7 == 0:
            view = view[..., ::2]
        if i % 5 == 0:
            view = view[:1].expand(3, *view.shape[1:])
        if i % 11 == 0:
            view = view[:, :1].expand(-1, 4, *view.shape[2:])
        assert torch.equal(staging.move(view).cpu(), view), (view.shape, view.stride())


@pytest.mark.gpu
def test_a_body_without_tensors_runs_on_the_device_of_the_attention() -> None:
    op = cmpool.AttentionPool(2, queries=2)
    x = torch.randn(3, 2, 50)
    want = cmpool.Reduce(nn.MaxPool1d(3, 1), op=op, tile_size=9)(x)
    pool = cmpool.Reduce(nn.MaxPool1d(3, 1), op=op, tile_size=9).cuda()
    x = x.pin_memory()
    pool.check(x)
    stream = pool.stream()
    stream.update(x)
    for got in (pool(x), stream.result()):
        assert got.is_cuda
        torch.testing.assert_close(got.cpu(), want)
    assert cmpool.verify(pool, x).ok


@pytest.mark.gpu
def test_staging_with_several_dtypes() -> None:
    staging = Staging(torch.device("cuda"))
    for dtype in (torch.float64, torch.float32, torch.int64, torch.float16):
        x = (torch.randn(2, 3, 40) * 50).to(dtype)[..., 3:30]  # pageable: uses the buffers
        for _ in range(2):
            moved = staging.move(x)
            assert moved.dtype == dtype and torch.equal(moved.cpu(), x)


@pytest.mark.gpu
def test_input_freed_right_after_a_copy_is_not_overwritten() -> None:
    """The copy is asynchronous, so the memory must not be reused before it is done."""
    staging = Staging(torch.device("cuda"))
    staging.move(torch.zeros(2, 2, 64).pin_memory()[..., 1:9])  # makes the side stream
    assert staging._side is not None
    busy = torch.randn(4096, 4096, device="cuda")
    for _ in range(3):
        x = torch.randn(4, 4, 100_003).pin_memory()
        want = x[..., 5:90_000].clone()
        with torch.cuda.stream(staging._side):
            for _ in range(40):  # so that the copy below waits
                busy = (busy @ busy).clamp(-1, 1)
        moved = staging.move(x[..., 5:90_000])
        shape = x.shape
        del x
        others = [torch.empty(shape, pin_memory=True).fill_(-7.0) for _ in range(3)]
        assert torch.equal(moved.cpu(), want)
        del others


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(2, 2, 40), (2, 2, 30, 40)])
def test_a_failed_copy_raises(shape: tuple[int, ...]) -> None:
    class Failing:
        cudaMemcpy2DAsync = cudaMemcpy3DAsync = staticmethod(lambda *_: 1)
        cudaGetErrorString = staticmethod(lambda _: b"no such thing")

    src = torch.zeros(shape).pin_memory()[..., 1:9]
    dst = torch.empty(src.shape, device="cuda")
    with pytest.raises(RuntimeError, match="copying a tile to the device failed: no such thing"):
        _copy_box(Failing(), dst, src, 0)  # ty: ignore[invalid-argument-type]
