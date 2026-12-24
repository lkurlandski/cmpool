"""
Tiles split over a process group (gloo on the CPU) against one process.

Processes are slow to start, so each group size starts once and runs every case.
"""

import copy
import time
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from cmpool import AttentionPool
from cmpool import MaxPool
from cmpool import Reduce
from cmpool import verify
from cmpool._distributed import gather
from cmpool._distributed import tile_share
from cmpool._geometry import Geometry
from cmpool._geometry import TilePlan
from cmpool.functional import max_pool
from cmpool.functional import reduce

# Longest wait for a collective and for a whole group of processes, in seconds.
_COLLECTIVE_TIMEOUT = 60
_TIMEOUT = 400

_KINDS = [
    "windows", "tiles", "grid", "grid-tiles", "sum", "mean", "logsumexp", "attention", "gated"
]  # fmt: skip


def _body() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv1d(2, 4, 5, stride=2), nn.Tanh(), nn.Conv1d(4, 3, 3)).double()


def _pool(kind: str, tile_size: int, group: dist.ProcessGroup | None = None) -> MaxPool | Reduce:
    body = _body()
    if kind in ("windows", "tiles"):
        return MaxPool(body, k=2, tile_size=tile_size, algorithm=kind, process_group=group)
    if kind.startswith("grid"):
        algorithm = "tiles" if kind.endswith("tiles") else "windows"
        return MaxPool(
            body, output_size=3, tile_size=tile_size, algorithm=algorithm, process_group=group
        )
    op: Any = kind
    if kind == "attention":
        op = AttentionPool(3).double()
        op.query.data = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
    if kind == "gated":
        op = AttentionPool(3, hidden=5, gated=True, queries=2).double()
    return Reduce(body, op=op, tile_size=tile_size, process_group=group)


class _Net(nn.Module):
    """
    A layer before the pool (reached through x's gradient), the pool and a head.
    """

    def __init__(self, kind: str, tile_size: int, group: dist.ProcessGroup | None = None) -> None:
        super().__init__()
        self.pool = _pool(kind, tile_size, group)
        torch.manual_seed(5)
        self.before: nn.Module = nn.Conv1d(2, 2, 1).double()
        features = {"windows": 6, "tiles": 6, "grid": 9, "grid-tiles": 9, "gated": 6}.get(kind, 3)
        self.head = nn.Linear(features, 1).double()

    def forward(self, x: Tensor, lengths: Tensor, scale: float = 1.0) -> Tensor:
        y = self.pool(self.before(x), lengths=lengths).flatten(1)
        return (self.head(y) ** 2).mean() * scale


def _batch(B: int = 2) -> tuple[Tensor, Tensor]:
    torch.manual_seed(2)
    return torch.randn(B, 2, 100, dtype=torch.float64), torch.tensor([100, 37, 80, 40])[:B]


def _assert_grads_equal(model: nn.Module, expected: nn.Module) -> None:
    for p, q in zip(model.parameters(), expected.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-10, atol=1e-10)


################################################################################
# Cases, run by every rank
################################################################################


def _case_gradients(group: dist.ProcessGroup) -> None:
    # 400: one tile, so that only the last rank has one of its own.
    for kind in _KINDS:
        for tile_size in (20, 400):
            x, lengths = _batch()
            expected = _Net(kind, tile_size)
            rx = x.clone().requires_grad_()
            loss = expected(rx, lengths)
            loss.backward()
            model = DistributedDataParallel(_Net(kind, tile_size, group))
            x.requires_grad_()
            split = model(x, lengths)
            split.backward()
            torch.testing.assert_close(split, loss)
            _assert_grads_equal(model, expected)
            # DDP does not average the gradient of an input.
            assert x.grad is not None
            dist.all_reduce(x.grad, group=group)
            torch.testing.assert_close(x.grad / dist.get_world_size(group), rx.grad)


def _case_losses_that_differ(group: dist.ProcessGroup) -> None:
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    for kind in _KINDS:
        expected = _Net(kind, 20)
        expected(*_batch(), scale=(1 + size) / 2).backward()
        model = DistributedDataParallel(_Net(kind, 20, group))
        model(*_batch(), scale=1.0 + rank).backward()
        _assert_grads_equal(model, expected)


def _case_no_grad(group: dist.ProcessGroup) -> None:
    x, lengths = _batch()
    with torch.no_grad():
        for kind in _KINDS:
            torch.testing.assert_close(
                _pool(kind, 20, group)(x, lengths=lengths), _pool(kind, 20)(x, lengths=lengths)
            )
    with torch.inference_mode():
        _pool("windows", 20, group)(x, lengths=lengths)


def _case_ties(group: dist.ProcessGroup) -> None:
    torch.manual_seed(3)
    body = nn.Conv2d(1, 2, 2, bias=False).double()
    pools: list[dict[str, Any]] = [{"k": 5}, {"k": 30}, {"output_size": (3, 2)}, {}]
    for _ in range(60):
        body.weight.data = torch.randint(-1, 2, body.weight.shape).double()
        x = torch.randint(0, 2, (2, 1, 9, 11)).double()
        for options in pools:
            for algorithm in ("windows", "tiles"):
                (v, i), (rv, ri) = (
                    max_pool(
                        body, x, tile_size=4, algorithm=algorithm, return_indices=True,
                        process_group=g, **options,
                    )
                    for g in (group, None)
                )  # fmt: skip
                assert torch.equal(i, ri)
                assert torch.equal(v, rv)


def _case_k_larger_than_a_tile(group: dist.ProcessGroup) -> None:
    # The ranks' shares hold different numbers of positions, some fewer than k,
    # and valid -inf outputs must still beat the padding.
    body = nn.Conv1d(1, 1, 1, bias=False).double()
    body.weight.data.fill_(1.0)
    x = torch.randn(2, 1, 7, dtype=torch.float64)
    x[0, 0, :5] = -torch.inf
    for algorithm in ("windows", "tiles"):
        for tile_size in (1, 3, 100):
            (v, i), (rv, ri) = (
                max_pool(
                    body, x, k=7, tile_size=tile_size, algorithm=algorithm, return_indices=True,
                    process_group=g,
                )
                for g in (group, None)
            )  # fmt: skip
            assert torch.equal(i, ri)
            assert torch.equal(v, rv)


def _case_padded_3d(group: dist.ProcessGroup) -> None:
    torch.manual_seed(0)
    body = nn.Sequential(nn.Conv3d(1, 3, 3, padding=1), nn.Tanh(), nn.MaxPool3d(2)).double()
    x = torch.randn(2, 1, 10, 9, 8, dtype=torch.float64)
    lengths = torch.tensor([[10, 9, 8], [5, 9, 3]])
    options: dict[str, Any] = {"traced": True, "lengths": lengths, "tile_size": 5}
    for pool in (max_pool, reduce):
        torch.testing.assert_close(
            pool(body, x, process_group=group, **options), pool(body, x, **options)
        )


def _case_float16_candidates(group: dist.ProcessGroup) -> None:
    for dtype in (torch.float16, torch.bfloat16):
        t = torch.randn(3, dtype=dtype, requires_grad=True)
        stacked = gather(t, group)
        assert stacked.dtype == dtype
        assert torch.equal(stacked[dist.get_rank(group)], t)
        stacked.sum().backward()
        assert t.grad is not None
        assert torch.equal(t.grad, torch.full((3,), dist.get_world_size(group), dtype=dtype))
    body, x = _body().float(), _batch()[0].float()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for algorithm in ("windows", "tiles"):
            v = max_pool(body, x, tile_size=20, algorithm=algorithm, process_group=group)
            assert v.dtype == torch.bfloat16
            torch.testing.assert_close(v, max_pool(body, x, tile_size=20, algorithm=algorithm))


def _case_compiled(group: dist.ProcessGroup) -> None:
    for kind in ("windows", "tiles", "attention", "gated"):
        expected = _Net(kind, 20)
        expected(*_batch()).backward()
        model = _Net(kind, 20, group)
        compiled = torch.compile(DistributedDataParallel(model), backend="aot_eager")
        compiled(*_batch()).backward()
        _assert_grads_equal(model, expected)


def _case_verify(group: dist.ProcessGroup) -> None:
    x, lengths = _batch()
    x.requires_grad_()
    for kind in _KINDS:
        report = verify(_pool(kind, 20, group), x, lengths=lengths, atol=1e-9, rtol=1e-9)
        assert report.ok, (kind, report)


def _case_mismatches_raise_everywhere(group: dist.ProcessGroup) -> None:
    first = dist.get_rank(group) == 0
    body, (x, _) = _body(), _batch()
    frozen = _body().requires_grad_(False)

    def call(body: nn.Module = body, x: Tensor = x, **options: Any) -> Tensor:
        return max_pool(body, x, process_group=group, **options)

    def attend(op: AttentionPool) -> Tensor:
        return reduce(body, x, op=op.double(), process_group=group)

    def cast(enabled: bool, dtype: torch.dtype) -> Tensor:
        with torch.autocast("cpu", dtype, enabled=enabled):
            return call()

    calls: dict[str, Callable[[], Tensor]] = {
        "input shape": lambda: call(x=x[..., :90] if first else x),
        "input dtype": lambda: call(x=x.float() if first else x),
        "lengths": lambda: call(lengths=torch.tensor([100, 50 if first else 60])),
        "kind of pool": lambda: call(k=2 if first else 3),
        "tile size": lambda: call(tile_size=20 if first else 40),
        "pad_value": lambda: call(pad_value=1.0 if first else 2.0),
        "parameters": lambda: call(body=frozen if first else body),
        "grad mode": lambda: call(x=x.clone().requires_grad_(first)),
        "kind of pool ": lambda: (
            reduce(body, x, process_group=group) if first else call(algorithm="tiles")
        ),
        "kind of pool  ": lambda: attend(AttentionPool(3, queries=2 if first else 3)),
        "kind of pool   ": lambda: attend(AttentionPool(3).requires_grad_(first)),
        "autocast": lambda: cast(first, torch.bfloat16),
        "autocast ": lambda: cast(True, torch.bfloat16 if first else torch.float16),
    }
    for name, mismatched in calls.items():
        with pytest.raises(ValueError, match=f"disagree on: .*{name.strip()}"):
            mismatched()
    call()  # the group still works


def _case_error_on_one_rank_raises_everywhere(group: dist.ProcessGroup) -> None:
    first = dist.get_rank(group) == 0
    body, (x, _) = _body(), _batch()
    bad: list[Callable[[], Tensor]] = [
        lambda: max_pool(body, x, k=0 if first else 1, process_group=group),
        lambda: max_pool(body, x[..., :5] if first else x, process_group=group),
        lambda: reduce(body, x, op="median" if first else "mean", process_group=group),  # type: ignore
    ]
    for call in bad:
        with pytest.raises(
            ValueError if first else RuntimeError, match=None if first else r"rank\(s\) \[0\]"
        ):
            call()
    max_pool(body, x, process_group=group)


def _case_dropout(group: dist.ProcessGroup) -> None:
    """The ranks' RNGs differ (as with per-rank seeds); rank 0's gives the masks."""

    def body() -> nn.Module:
        torch.manual_seed(0)
        return nn.Sequential(
            nn.Conv1d(2, 4, 5, stride=2, padding=1), nn.Tanh(), nn.Dropout(0.5), nn.Conv1d(4, 3, 3)
        ).double()

    x, lengths = _batch()
    for op in ("windows", "tiles", "mean"):
        for tile_size in (20, 400):
            options: dict[str, Any] = {"traced": True, "tile_size": tile_size}
            expected: MaxPool | Reduce
            split: MaxPool | Reduce
            if op == "mean":
                expected = Reduce(body(), **options)
                split = Reduce(body(), process_group=group, **options)
            else:
                expected = MaxPool(body(), algorithm=op, **options)
                split = MaxPool(body(), algorithm=op, process_group=group, **options)
            torch.manual_seed(100)
            y = expected(x, lengths=lengths)
            y.square().sum().backward()
            torch.manual_seed(100 + dist.get_rank(group))
            model = DistributedDataParallel(split)  # a name keeps its hooks alive
            z = model(x, lengths=lengths)
            z.square().sum().backward()
            torch.testing.assert_close(z, y)
            _assert_grads_equal(split, expected)
    torch.manual_seed(100 + dist.get_rank(group))
    x.requires_grad_()
    pool = MaxPool(body(), traced=True, tile_size=20, process_group=group)
    assert verify(pool, x, lengths=lengths, atol=1e-9, rtol=1e-9).ok


def _case_dropout_mismatches_raise_everywhere(group: dist.ProcessGroup) -> None:
    first = dist.get_rank(group) == 0
    x = _batch()[0]
    torch.manual_seed(0)
    drop = nn.Dropout(0.5)
    body = nn.Sequential(nn.Conv1d(2, 4, 5), drop).double()
    drop.train(first)
    with pytest.raises(ValueError, match=r"disagree on: .*dropout"):
        max_pool(body, x, traced=True, process_group=group)
    drop.train()
    drop.p = 0.5 if first else 0.25
    with pytest.raises(ValueError, match=r"disagree on: .*dropout"):
        max_pool(body, x, traced=True, process_group=group)
    drop.p = 0.5
    max_pool(body, x, traced=True, process_group=group)


def _case_second_order_gradients_raise(group: dist.ProcessGroup) -> None:
    model, (x, lengths) = _Net("mean", 20, group), _batch()
    with pytest.raises(RuntimeError, match="Second-order"):
        torch.autograd.grad(model(x, lengths), list(model.parameters()), create_graph=True)


def _case_module_limits(group: dist.ProcessGroup) -> None:
    for kind in ("windows", "mean"):
        pool = _pool(kind, 20, group)
        with pytest.raises(ValueError, match="process_group"):
            pool.stream()
        with pytest.raises(TypeError):
            copy.deepcopy(pool)
        _pool(kind, 20).load_state_dict(pool.state_dict())


def _case_not_a_member(group: dist.ProcessGroup) -> None:
    other: Any = dist.new_group([0])
    x = _batch()[0]
    if dist.get_rank() == 0:  # a group of one rank runs everything here
        assert torch.equal(max_pool(_body(), x, process_group=other), max_pool(_body(), x))
    else:
        with pytest.raises(ValueError, match="belongs to"):
            max_pool(_body(), x, process_group=other)


def _case_data_parallel(group: dist.ProcessGroup) -> None:
    # 4 ranks: 2 tile groups of 2, each with its own half of the batch.
    half = dist.get_rank() // 2
    shard = slice(2 * half, 2 * half + 2)
    for kind in _KINDS:
        x, lengths = _batch(4)
        expected = _Net(kind, 20)
        expected(x, lengths).backward()
        model = DistributedDataParallel(_Net(kind, 20, group))
        model(x[shard], lengths[shard]).backward()
        _assert_grads_equal(model, expected)


_CASES = {
    name.removeprefix("_case_"): case for name, case in globals().items() if name[:6] == "_case_"
}
_DATA_PARALLEL = _CASES.pop("data_parallel")


################################################################################
# Running the cases
################################################################################


def _worker(rank: int, world_size: int, out_dir: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{out_dir}/init", rank=rank, world_size=world_size,
        timeout=timedelta(seconds=_COLLECTIVE_TIMEOUT),
    )  # fmt: skip
    try:
        if world_size == 4:
            groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
            cases, group = {"data_parallel": _DATA_PARALLEL}, groups[rank // 2]
        else:
            cases, group = _CASES, dist.group.WORLD
        assert isinstance(group, dist.ProcessGroup)
        for name, case in cases.items():
            case(group)
            Path(out_dir, f"{name}.{rank}").touch()
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module", params=[2, 3], ids=["2 ranks", "3 ranks"])
def finished(request, tmp_path_factory) -> tuple[Path, int, str]:
    return _run(request.param, tmp_path_factory.mktemp("ranks"))


def _run(
    world_size: int, out_dir: Path, worker: Callable[..., None] = _worker
) -> tuple[Path, int, str]:
    """
    Run a group to its end or first error: (where finished cases leave files, size, error).
    """
    context = mp.spawn(worker, args=(world_size, str(out_dir)), nprocs=world_size, join=False)
    deadline = time.monotonic() + _TIMEOUT
    error = "timed out"
    try:
        while time.monotonic() < deadline:
            if context.join(timeout=1):
                error = ""
                break
    except (mp.ProcessRaisedException, mp.ProcessExitedException) as e:
        error = str(e)
    finally:
        for process in context.processes:
            if process.is_alive():
                process.kill()
    return out_dir, world_size, error


@pytest.mark.parametrize("case", _CASES)
def test_split_tiles(finished, case) -> None:
    out_dir, world_size, error = finished
    done = [Path(out_dir, f"{case}.{rank}").exists() for rank in range(world_size)]
    assert all(done), f"finished on ranks {done}: {error}"


def test_split_tiles_with_data_parallel(tmp_path) -> None:
    _, _, error = _run(4, tmp_path)
    assert not error, error


################################################################################
# Two GPUs (NCCL)
################################################################################


def _gpu_gradients(device: torch.device, group: dist.ProcessGroup) -> None:
    for kind in _KINDS:
        for tile_size in (20, 400):
            x, lengths = _batch()
            for data in (x.pin_memory(), x.to(device)):
                expected = _Net(kind, tile_size).to(device)
                net = _Net(kind, tile_size, group).to(device)
                expected.before = net.before = nn.Identity()  # so x reaches the pool on the host
                model = DistributedDataParallel(net)
                loss, split = expected(data, lengths), model(data, lengths)
                loss.backward()
                split.backward()
                torch.testing.assert_close(split, loss)
                _assert_grads_equal(model, expected)


def _gpu_autocast_and_compile(device: torch.device, group: dist.ProcessGroup) -> None:
    x, lengths = _batch()
    x = x.float().pin_memory()
    for kind in _KINDS:
        nets = [_Net(kind, 20, g).float().to(device) for g in (None, group)]
        for net in nets:
            net.before = nn.Identity()
        expected, model = nets
        compiled = torch.compile(DistributedDataParallel(model))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, split = expected(x, lengths), compiled(x, lengths)
        loss.backward()
        split.backward()
        # NOTE: loose, as compiled kernels round bf16 differently.
        torch.testing.assert_close(split, loss, rtol=5e-2, atol=5e-2)
        for p, q in zip(model.parameters(), expected.parameters(), strict=True):
            assert p.grad is not None
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-1, atol=1e-1)


def _gpu_dropout(device: torch.device, group: dist.ProcessGroup) -> None:
    x, lengths = _batch()
    x = x.pin_memory()
    for algorithm in ("windows", "tiles"):
        torch.manual_seed(0)
        body = nn.Sequential(nn.Conv1d(2, 4, 5), nn.Tanh(), nn.Dropout(0.5), nn.Conv1d(4, 3, 3))
        options: dict[str, Any] = {"traced": True, "tile_size": 20, "algorithm": algorithm}
        expected = MaxPool(body.double().to(device), **options)
        split = MaxPool(copy.deepcopy(expected.body), process_group=group, **options)
        model = DistributedDataParallel(split)
        torch.manual_seed(100)
        y = expected(x, lengths=lengths)
        torch.manual_seed(100 + dist.get_rank(group))  # rank 0's seed gives the masks
        z = model(x, lengths=lengths)
        y.square().sum().backward()
        z.square().sum().backward()
        torch.testing.assert_close(z, y)
        _assert_grads_equal(split, expected)


def _gpu_mismatch_raises(device: torch.device, group: dist.ProcessGroup) -> None:
    body, x = _body().to(device), _batch()[0].pin_memory()
    first = dist.get_rank(group) == 0
    with pytest.raises(ValueError, match="kind of pool"):
        max_pool(body, x, k=2 if first else 3, process_group=group)
    with pytest.raises(ValueError if first else RuntimeError):
        max_pool(body, x, k=0 if first else 1, process_group=group)
    max_pool(body, x, process_group=group)


def _gpu_memory_is_flat(device: torch.device, group: dist.ProcessGroup) -> None:
    body = nn.Sequential(nn.Conv1d(1, 32, 16, stride=4), nn.GELU(), nn.Conv1d(32, 32, 3))
    body = body.to(device)
    for algorithm in ("windows", "tiles", None):
        peaks = []
        for size in (2**20, 2**23, 2**25):
            x = torch.randn(1, 1, size).pin_memory()
            for _ in range(2):  # the first call also fills one-time buffers
                torch.cuda.reset_peak_memory_stats(device)
                before = torch.cuda.memory_allocated(device)
                if algorithm is None:
                    y = reduce(body, x, tile_size=2**18, process_group=group)
                else:
                    y = max_pool(body, x, tile_size=2**18, algorithm=algorithm, process_group=group)
                y.sum().backward()
                peak = torch.cuda.max_memory_allocated(device) - before
                body.zero_grad()
            peaks.append(peak)
        if dist.get_rank(group) == 0:
            print(algorithm, [round(p / 2**20, 2) for p in peaks])
        # Small partials are kept per tile: allow them, not the 32x of the input.
        assert max(peaks) < 1.1 * min(peaks), peaks


_GPU_CASES = [
    _gpu_gradients,
    _gpu_autocast_and_compile,
    _gpu_dropout,
    _gpu_mismatch_raises,
    _gpu_memory_is_flat,
]


def _gpu_worker(rank: int, world_size: int, out_dir: str) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl", init_method=f"file://{out_dir}/init", rank=rank, world_size=world_size,
        timeout=timedelta(seconds=_COLLECTIVE_TIMEOUT),
    )  # fmt: skip
    group = dist.group.WORLD
    assert isinstance(group, dist.ProcessGroup)
    for case in _GPU_CASES:
        case(device, group)
    dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_split_tiles_over_two_gpus(tmp_path) -> None:
    _, _, error = _run(2, tmp_path, _gpu_worker)
    assert not error, error


################################################################################
# Without processes
################################################################################


def test_no_group_runs_every_tile() -> None:
    plan = TilePlan(Geometry(3, 1), 50, 10)
    assert tile_share(plan, None) == (list(plan), False)


def test_group_without_initialization_raises() -> None:
    with pytest.raises(ValueError, match="init_process_group"):
        max_pool(_body(), _batch()[0], process_group="world")  # type: ignore
