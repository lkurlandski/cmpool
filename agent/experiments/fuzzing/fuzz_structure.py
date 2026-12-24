"""
Bodies built from nested, shared, declared and hooked modules, and changed between calls:

    CUDA_VISIBLE_DEVICES= PYTHONPATH=tests uv run pytest -q -p no:cacheprovider \
        agent/experiments/fuzzing/fuzz_structure.py --hypothesis-seed=N

After every random change (training step, replaced layer, mode, dtype, copy, frozen or swapped
parameters, ...), pools made before must agree with plain torch, or raise.
"""

from __future__ import annotations

import copy
import io
import os
import warnings
from typing import Any

import torch
from hypothesis import HealthCheck
from hypothesis import Phase
from hypothesis import event
from hypothesis import given
from hypothesis import note
from hypothesis import settings
from hypothesis import strategies as st
from torch import Tensor
from torch import nn
from torch.nn.utils import parametrize
from torch.nn.utils import prune

import cmpool
from cmpool import AttentionPool
from cmpool import MaxPool
from cmpool import Reduce

D = torch.float64
CONV = {1: nn.Conv1d, 2: nn.Conv2d}
NORM = {1: nn.BatchNorm1d, 2: nn.BatchNorm2d}
C = 4


class Block(nn.Module):
    """Two paths with a parameter, a buffer, a constant and a switch of its own."""

    def __init__(self, ndim: int, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.scale = nn.Parameter(torch.randn(C, *[1] * ndim, dtype=D))
        self.register_buffer("shift", torch.randn(C, *[1] * ndim, dtype=D))
        self.register_buffer("order", torch.randperm(C))

    def forward(self, x: Tensor) -> Tensor:
        y = self.inner(x) * self.scale + self.shift
        return y[:, self.order] - y * torch.tensor(0.5, dtype=y.dtype, device=y.device)


class ChannelsLast(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x: Tensor) -> Tensor:
        return self.inner(x.movedim(1, -1)).movedim(-1, 1)


@cmpool.local(receptive_field=3)
class Local1(nn.Module):
    """Declared, as fx cannot trace its control flow."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(C, C, 3, dtype=D)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x) if x.shape[-1] > 0 else x


@cmpool.local(receptive_field=(2, 3), stride=(1, 2))
class Local2(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(C, C, (2, 3), (1, 2), dtype=D)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x) if x.shape[-1] > 0 else x


class Lookup(nn.Module):
    """Tokens (here: signs of the input), embedded."""

    def __init__(self) -> None:
        super().__init__()
        self.table = nn.Embedding(2, C, dtype=D)

    def forward(self, x: Tensor) -> Tensor:
        return self.table((x[:, 0] > 0).long()).movedim(-1, 1) + x


class Double(nn.Module):
    """The same module twice."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x: Tensor) -> Tensor:
        return self.inner(self.inner(x))


def make(draw: Any, ndim: int, padded: bool, depth: int) -> nn.Module:
    kinds = ["conv", "conv", "act", "norm", "local", "lookup", "parametrized", "pruned"]
    if depth:
        kinds += ["sequence", "block", "last", "double", "sequence", "block"]
    kind = draw(st.sampled_from(kinds))
    pad = draw(st.sampled_from([0, 1])) if padded else 0

    def conv() -> nn.Module:
        stride = draw(st.sampled_from([1, 1, 2]))
        return CONV[ndim](C, C, draw(st.integers(1, 3)), stride, pad, dtype=D)

    if kind == "conv":
        return conv()
    if kind == "parametrized":
        return nn.utils.parametrizations.weight_norm(conv())
    if kind == "pruned":
        return prune.random_unstructured(conv(), "weight", 0.3)
    if kind == "act":
        return draw(st.sampled_from([nn.Tanh(), nn.GELU(), nn.LeakyReLU(0.1), nn.Softplus()]))
    if kind == "norm":
        return NORM[ndim](C, dtype=D)
    if kind == "local":
        return Local1() if ndim == 1 else Local2()
    if kind == "lookup":
        return Lookup()
    if kind == "sequence":
        parts = [make(draw, ndim, padded, depth - 1) for _ in range(draw(st.integers(1, 3)))]
        if draw(st.integers(0, 3)) == 0:
            parts.append(parts[0])  # shared
        return nn.Sequential(*parts)
    if kind == "block":
        return Block(ndim, make(draw, ndim, padded, depth - 1))
    if kind == "double":
        return Double(make(draw, ndim, padded, depth - 1))
    return ChannelsLast(nn.Sequential(nn.Linear(C, C, dtype=D), nn.LayerNorm(C, dtype=D)))


def naive(body: nn.Module, x: Tensor, op: Any) -> Tensor:
    y = body(x * 1).flatten(2)
    if op == "max":
        return y.amax(2)
    if op == "top":
        return y.topk(2, 2).values
    return y.mean(2) if op == "mean" else op(y)


def _halve(module: nn.Module, args: tuple, out: torch.Tensor) -> torch.Tensor:
    return out * 0.5


def change(draw: Any, body: nn.Module, pools: dict, ndim: int) -> str:
    """Change the body or the pools in some way that users do."""
    params = list(body.parameters())
    kind = draw(st.sampled_from(["step", "step", "copy", "save", "freeze", "load", "assign",
                                 "replace", "tensor", "hook", "mode", "buffer", "double",
                                 "requires", "inference"]))  # fmt: skip
    # torch cannot copy pruned modules, nor pickle parametrized ones.
    pruned = any(prune.is_pruned(m) for m in body.modules())
    blocks = [m for m in body.modules() if isinstance(m, Block)]
    if kind == "step" and params:
        for p in params:
            p.grad = torch.randn_like(p)
        torch.optim.SGD(params, 0.1).step()
        for p in params:
            p.grad = None
    elif kind == "copy" and not pruned:
        for name in pools:
            pools[name] = copy.deepcopy(pools[name])
    elif (
        kind == "save"
        and not pruned
        and not any(parametrize.is_parametrized(m) for m in body.modules())
    ):
        for name in pools:
            file = io.BytesIO()
            torch.save(pools[name], file)
            file.seek(0)
            pools[name] = torch.load(file, weights_only=False)
    elif kind == "freeze":
        for p in params:
            p.requires_grad_(draw(st.booleans()))
    elif kind in ("load", "assign"):
        state = {k: v * 1.5 if v.is_floating_point() else v.flip(0) if v.dim() else v
                 for k, v in body.state_dict().items()}  # fmt: skip
        body.load_state_dict(state, assign=kind == "assign")
    elif kind == "replace":  # documented as noticed only with traced=True
        for m in body.modules():
            if isinstance(m, nn.Sequential) and all(q.traced for q in pools.values()):
                m[0] = nn.Softsign() if isinstance(m[0], nn.Tanh) else m[0]
    elif kind == "tensor" and blocks:
        blocks[0].scale = nn.Parameter(torch.randn_like(blocks[0].scale))
    elif kind == "buffer" and blocks:
        blocks[-1].shift = blocks[-1].shift * 2
        blocks[-1].order.copy_(blocks[-1].order.flip(0))
    elif kind == "hook" and blocks:  # on a submodule: a graph calls only leaves
        leaf = [m for m in body.modules() if isinstance(m, CONV[ndim])]
        if leaf:
            leaf[0].register_forward_hook(_halve)
    elif kind == "mode":
        body.train()
        for m in body.modules():
            if isinstance(m, NORM[ndim]):
                m.eval()
    elif kind == "double":
        body.to(torch.float32).to(D)
    elif kind == "requires":
        body.requires_grad_(True)
    elif kind == "inference":
        with torch.inference_mode():
            for pool in pools.values():
                pool(torch.randn(1, C, *[{1: 50, 2: 24}[ndim]] * ndim, dtype=D))
    return kind


@settings(
    max_examples=int(os.environ.get("FUZZ_EXAMPLES", "300")),
    deadline=None,
    suppress_health_check=list(HealthCheck),
    phases=[Phase.generate, *([Phase.shrink] if os.environ.get("FUZZ_SHRINK") else [])],
)
@given(data=st.data(), ndim=st.sampled_from([1, 1, 2]), traced=st.booleans())
def test_structure(data: st.DataObject, ndim: int, traced: bool) -> None:
    warnings.simplefilter("ignore")
    draw = data.draw
    torch.manual_seed(draw(st.integers(0, 999)))
    # Wrapped, as hooks on the body module itself (pruning adds one) are rejected.
    body = nn.Sequential(make(draw, ndim, traced, 3)).eval()
    note(f"traced {traced} {body}")
    x = torch.randn(2, C, *[{1: 50, 2: 24}[ndim]] * ndim, dtype=D)
    try:
        y = body(x * 1)
    except RuntimeError:  # too small for this body
        return
    if y.flatten(2).shape[2] < 2:
        return
    tile = draw(st.integers(4, 40))
    common: dict[str, Any] = {"traced": traced, "tile_size": tile}
    try:
        common["geometry"] = cmpool._analysis.analyze(body, ndim=ndim, traced=traced).geometry
    except ValueError as error:
        event("rejected: " + str(error).split(". ")[0][-60:])
        assert "pads" in str(error) or "output" in str(error) or "stride" in str(error), error
        return
    pools = {
        "max": MaxPool(body, **common),
        "top": MaxPool(body, k=2, algorithm="tiles", **common),
        "mean": Reduce(body, **common),
        "attention": Reduce(body, op=AttentionPool(C, hidden=2).to(D), **common),
    }
    attention = pools["attention"].op
    nn.init.normal_(attention.query)

    def check(step: str) -> None:
        for name, pool in pools.items():
            current = pool.body
            op = pool.op if name == "attention" else name
            inputs = [p for p in pool.parameters() if p.requires_grad] + [x.requires_grad_()]
            want = naive(current, x, op)
            got = pool(x)
            torch.testing.assert_close(
                got, want, rtol=1e-7, atol=1e-7, msg=lambda m, n=name: f"{step}: {n}: {m}"
            )
            weights = torch.randn_like(want)
            a = torch.autograd.grad((got * weights).sum(), inputs, allow_unused=True)
            b = torch.autograd.grad((want * weights).sum(), inputs, allow_unused=True)
            for g, h in zip(a, b, strict=True):
                g = torch.zeros(()) if g is None else g
                h = torch.zeros_like(g) if h is None else h
                g = g.expand_as(h)
                assert torch.allclose(g.to(D), h.to(D), rtol=1e-6, atol=1e-6), (
                    f"{step}: {name} grads"
                )
        event("checked")

    check("new")
    for i in range(draw(st.integers(1, 4))):
        # Copies have a body of their own: change that of the first pool only if shared.
        shared = {id(p.body) for p in pools.values()}
        for target in {id(p.body): p.body for p in pools.values()}.values():
            kind = change(draw, target, pools if len(shared) == 1 else {}, ndim)
            note(f"change {i}: {kind}")
        check(f"after {i} {kind}")
    # functional_call with other parameters, then without.
    pool = pools["max"]
    new = {k: torch.randn_like(v) for k, v in pool.named_parameters()}
    new_body = {k.removeprefix("body."): v for k, v in new.items()}
    got = torch.func.functional_call(pool, new, (x,))
    want = torch.func.functional_call(pool.body, new_body, (x,)).flatten(2).amax(2)
    torch.testing.assert_close(
        got, want, rtol=1e-7, atol=1e-7, msg=lambda m: f"functional_call: {m}"
    )
    check("after functional_call")
