"""
M0 follow-up: compare two compile integrations of the constant-memory max pool against other
PyTorch features.

  B: pool behind torch.compiler.disable (graph break). Search and recompute run in our region; the
     body is compiled internally (default options) when the caller is being compiled.
  E: search pass is an opaque torch.library.custom_op (no graph break); recompute is ordinary
     code traced by the user's compile. Body inside the op compiled internally when compiling.

For each scenario: correctness of outputs and all parameter gradients against full
materialization, dynamo graphs, cudagraph skips, search passes per training step, and whether
autocast was active inside the search pass.

Run: uv run python demos/experiments/compile_b_vs_e.py        (single GPU scenarios)
     uv run python demos/experiments/compile_b_vs_e.py --dist (DDP / FSDP2 on 2 GPUs)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch import Tensor
from torch import nn
from torch._dynamo.utils import counters
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).parent))
import compile_patterns as cp

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

STATS: dict = {"search_calls": 0, "autocast": set()}
LENGTHS = [5_000, 30_000, 100_000]


def search(body, x: Tensor, device: torch.device) -> Tensor:
    STATS["search_calls"] += 1
    STATS["autocast"].add(torch.is_autocast_enabled("cuda"))
    with torch.no_grad():
        return cp.search_loop(body, x, device)


class _Lazy(nn.Module):
    def __init__(self, body: nn.Module):
        super().__init__()
        self.body = body
        object.__setattr__(self, "_compiled", None)

    def compiled(self):
        if self._compiled is None:
            object.__setattr__(self, "_compiled", torch.compile(self.body))
        return self._compiled

    def device(self) -> torch.device:
        return next(self.body.parameters()).device


class PoolB(_Lazy):
    def forward(self, x: Tensor) -> Tensor:
        return self._run(x, torch.compiler.is_compiling())

    @torch.compiler.disable
    def _run(self, x: Tensor, compiling: bool) -> Tensor:
        f = self.compiled() if compiling else self.body
        idx = search(f, x, self.device())
        return cp.recompute(f, x, idx, self.device())


_POOLS: dict[int, PoolE] = {}


@torch.library.custom_op("cmpool_exp::search", mutates_args=(), tags=(torch.Tag.cudagraph_unsafe,))
def search_op(x: Tensor, key: int, compiling: bool, c_out: int, device: torch.device) -> Tensor:
    pool = _POOLS[key]
    return search(pool.compiled() if compiling else pool.body, x, device)


@search_op.register_fake
def _(x, key, compiling, c_out, device):
    return torch.empty((x.shape[0], c_out), dtype=torch.int64, device=device)


class PoolE(_Lazy):
    def __init__(self, body: nn.Module):
        super().__init__(body)
        self.key = len(_POOLS)
        _POOLS[self.key] = self

    def forward(self, x: Tensor) -> Tensor:
        idx = search_op(x, self.key, torch.compiler.is_compiling(), 32, self.device())
        return cp.recompute(self.body, x, idx, self.device())


class Net(nn.Module):
    def __init__(self, pool_cls, ckpt: bool = False):
        super().__init__()
        self.pool = pool_cls(cp.make_body())
        self.head = nn.Linear(32, 1)
        self.ckpt = ckpt

    def forward(self, x: Tensor) -> Tensor:
        h = checkpoint(self.pool, x, use_reentrant=False) if self.ckpt else self.pool(x)
        return self.head(h).squeeze(-1)


def reference(net: Net, x: Tensor) -> Tensor:
    return net.head(net.pool.body(x.cuda()).amax(-1)).squeeze(-1)


def grads(net: nn.Module) -> list[Tensor]:
    out = []
    for p in net.parameters():
        g = p.grad
        out.append((g.full_tensor() if hasattr(g, "full_tensor") else g).detach().clone())
    return out


# ---------------------------------------------------------------------------------------------
# Single GPU
# ---------------------------------------------------------------------------------------------


def trial(pool_cls, name, compile_kw=None, host=False, amp=False, ckpt=False, ca=False):
    torch.manual_seed(0)
    torch.compiler.reset()
    counters.clear()
    STATS.update(search_calls=0, autocast=set())
    net = Net(pool_cls, ckpt).cuda()
    fwd = net if compile_kw is None else torch.compile(net, **compile_kw)
    amp_ctx = torch.autocast("cuda", torch.bfloat16, enabled=amp)
    ca_ctx = torch._dynamo.config.patch(compiled_autograd=ca)
    tag = f"{pool_cls.__name__[-1]} {name:24s}"
    diffs, steps = [], 0
    try:
        for n in LENGTHS:
            x = torch.randn(4, 4, n, device="cpu" if host else "cuda")
            for _ in range(3):
                net.zero_grad()
                with amp_ctx, ca_ctx:
                    out = fwd(x)
                    out.float().sum().backward()
                steps += 1
            g = grads(net)
            net.zero_grad()
            with amp_ctx:
                ref = reference(net, x)
            ref.float().sum().backward()
            d = [(out - ref).abs().max()] + [
                (a - b).abs().max() for a, b in zip(g, grads(net), strict=True)
            ]
            diffs.append(f"{max(v.item() for v in d):.0e}")
    except Exception as e:
        print(f"{tag} FAIL {type(e).__name__}: {str(e).splitlines()[0][:160]}")
        return
    print(
        f"{tag} graphs={counters['stats']['unique_graphs']} "
        f"cg_skips={counters['inductor']['cudagraph_skips']} "
        f"search/step={STATS['search_calls'] / steps:.1f} "
        f"amp_in_search={sorted(STATS['autocast'])} "
        f"maxdiff={diffs}"
    )


def single() -> None:
    for pool_cls in (PoolB, PoolE):
        trial(pool_cls, "eager")
        trial(pool_cls, "compile", {})
        trial(pool_cls, "fullgraph", {"fullgraph": True})
        trial(pool_cls, "reduce-overhead", {"mode": "reduce-overhead"})
        trial(pool_cls, "reduce-overhead host", {"mode": "reduce-overhead"}, host=True)
        trial(pool_cls, "compile autocast bf16", {}, amp=True)
        trial(pool_cls, "compile checkpoint", {}, ckpt=True)
        trial(pool_cls, "compile compiled-autograd", {}, ca=True)
        trial(pool_cls, "backend=aot_eager", {"backend": "aot_eager"})


# ---------------------------------------------------------------------------------------------
# Distributed (2 GPUs)
# ---------------------------------------------------------------------------------------------


def dist_worker(rank: int, world: int) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29531")
    dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.cuda.set_device(rank)
    from torch.distributed.fsdp import fully_shard
    from torch.nn.parallel import DistributedDataParallel as DDP

    def run(pool_cls, name, wrap, compile_kw):
        torch.manual_seed(0)
        torch.compiler.reset()
        counters.clear()
        STATS.update(search_calls=0)
        net = Net(pool_cls).cuda()
        ref_net = Net(pool_cls).cuda()
        ref_net.load_state_dict(net.state_dict())
        model = wrap(net)
        fwd = model if compile_kw is None else torch.compile(model, **compile_kw)
        tag = f"{pool_cls.__name__[-1]} {name:24s}"
        diffs = []
        try:
            for n in LENGTHS:
                xs = [torch.randn(4, 4, n, device="cuda", generator=_gen(r)) for r in range(world)]
                model.zero_grad()
                fwd(xs[rank]).sum().backward()
                g = grads(model)
                ref_net.zero_grad()
                for x in xs:
                    reference(ref_net, x).sum().backward()
                ref = [p.grad / world for p in ref_net.parameters()]
                diffs.append(
                    f"{max((a - b).abs().max().item() for a, b in zip(g, ref, strict=True)):.0e}"
                )
        except Exception as e:
            if rank == 0:
                print(f"{tag} FAIL {type(e).__name__}: {str(e).splitlines()[0][:160]}")
            return
        if rank == 0:
            print(
                f"{tag} graphs={counters['stats']['unique_graphs']} "
                f"search/step={STATS['search_calls'] / len(LENGTHS):.1f} maxdiff={diffs}"
            )

    def fsdp_root(net):
        fully_shard(net)
        return net

    def fsdp_body(net):
        fully_shard(net.pool.body)
        fully_shard(net)
        return net

    for pool_cls in (PoolB, PoolE):
        run(pool_cls, "ddp eager", DDP, None)
        run(pool_cls, "ddp compile", DDP, {})
        run(pool_cls, "fsdp2(root) eager", fsdp_root, None)
        run(pool_cls, "fsdp2(root) compile", fsdp_root, {})
        run(pool_cls, "fsdp2(body+root) eager", fsdp_body, None)
        run(pool_cls, "fsdp2(body+root) compile", fsdp_body, {})
    dist.destroy_process_group()


def _gen(seed: int) -> torch.Generator:
    return torch.Generator("cuda").manual_seed(seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist", action="store_true")
    args = parser.parse_args()
    print(f"torch {torch.__version__}")
    if args.dist:
        torch.multiprocessing.spawn(dist_worker, args=(2,), nprocs=2)
    else:
        single()


if __name__ == "__main__":
    main()
