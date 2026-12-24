"""
Prints what happens now for the findings that were open at first (findings.md):

    CUDA_VISIBLE_DEVICES= uv run python agent/experiments/fuzzing/open_findings.py
"""

from __future__ import annotations

import copy
import gc
import warnings
import weakref
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch import nn

import cmpool
from cmpool import Geometry
from cmpool import MaxPool
from cmpool import Reduce
from cmpool import verify

warnings.simplefilter("ignore")
D = torch.float64
X = torch.randn(2, 4, 60, dtype=D, generator=torch.manual_seed(0))


def conv() -> nn.Module:
    return nn.Conv1d(4, 4, 3, dtype=D)


def stack() -> nn.Sequential:
    torch.manual_seed(1)
    return nn.Sequential(conv(), nn.Tanh())


def minus_mean(y: Tensor) -> Tensor:
    return y - y.mean(2, keepdim=True)


def off(got: Tensor, want: Tensor) -> str:
    return f"relative error {float((got - want).norm() / want.norm()):.2g}"


def attempt(f: Callable[[], Any]) -> str:
    try:
        return str(f())
    except Exception as error:
        return f"{type(error).__name__}: {str(error)[:140]}"


def pooled(change: Callable[[nn.Sequential], Any]) -> str:
    body = stack()
    change(body)
    pool, plain = MaxPool(body, tile_size=8), copy.deepcopy(body)
    result = off(pool(X), plain(X).amax(2))
    return f"{result}; check: {attempt(lambda: pool.check(X) or 'passes')[:60]}"


def spectral(old: bool, kind: str) -> str:
    torch.manual_seed(0)
    layer = conv()
    make = nn.utils.spectral_norm if old else nn.utils.parametrizations.spectral_norm
    body = nn.Sequential(make(layer))
    pool = Reduce(body, op="sum", tile_size=8) if kind == "sum" else MaxPool(body, tile_size=8)
    weight = layer.weight_orig if old else layer.parametrizations.weight.original
    with torch.no_grad():  # as after a large optimizer step
        weight.copy_(torch.randn_like(weight))
    y = copy.deepcopy(body)(X)
    return off(pool(X), y.sum(2) if kind == "sum" else y.amax(2))


def swapped(kind: str) -> str:
    body = stack()
    pool = MaxPool(body, tile_size=8, algorithm=kind) if kind != "sum" else Reduce(body, op="sum")
    new = {k: torch.randn_like(v).requires_grad_() for k, v in pool.named_parameters()}
    y = torch.func.functional_call(body, {k[5:]: v for k, v in new.items()}, (X,))
    want = torch.autograd.grad((y.sum(2) if kind == "sum" else y.amax(2)).sum(), [*new.values()])
    z = torch.func.functional_call(pool, new, (X,))
    got = torch.autograd.grad(z.sum(), [*new.values()], allow_unused=True)
    if any(g is None for g in got):
        return "no gradient for the new parameters"
    return off(got[0], want[0])


@cmpool.local(receptive_field=3)
class Local(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.c = conv()

    def forward(self, x: Tensor) -> Tensor:
        return self.c(x)


def kept(make: Callable[[], nn.Module]) -> str:
    body = make()
    pool = MaxPool(body)
    pool(X)
    ref = weakref.ref(body)
    del body, pool
    for _ in range(3):
        gc.collect()
    return "never freed" if ref() is not None else "freed"


class Integers(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return (x * 9).long()


INTS = torch.randint(0, 9, (2, 4, 60))
TO_FLOAT = Geometry(3)


class Embed(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.c = conv()

    def forward(self, x: Tensor) -> Tensor:
        return self.c(x.double())


def padded_short(x: Tensor, value: float) -> str:
    body = Embed()
    pool = MaxPool(body, geometry=TO_FLOAT, pad_value=value)
    full = torch.full((1, 4, 3), value, dtype=D)
    full[..., :2] = x[:1, :, :2]
    got = pool(x[:1, :, :2])
    return off(got, body(full).amax(2))


def infinite() -> str:
    x = X.clone()
    x[0, 0, 5] = float("inf")
    pool = MaxPool(nn.Sequential(nn.MaxPool1d(3, 1)), tile_size=8, geometry=Geometry(3))
    return f"ok={verify(pool, x).ok}, equal={torch.equal(pool(x), pool.body(x).amax(2))}"


FINDINGS: list[tuple[str, Callable[[], Any]]] = [
    ("hook mixing positions on a layer", lambda: pooled(
        lambda b: b[0].register_forward_hook(lambda m, a, y: minus_mean(y)))),
    ("forward replaced on a layer", lambda: pooled(
        lambda b: setattr(b[1], "forward", minus_mean))),
    ("spectral_norm in train mode, max", lambda: spectral(False, "max")),
    ("spectral_norm in train mode, sum", lambda: spectral(False, "sum")),
    ("old spectral_norm in train mode, sum", lambda: spectral(True, "sum")),
    ("functional_call gradient, windows", lambda: swapped("windows")),
    ("functional_call gradient, tiles", lambda: swapped("tiles")),
    ("functional_call gradient, sum", lambda: swapped("sum")),
    ("single conv as body", lambda: kept(conv)),
    ("@local module as body", lambda: kept(Local)),
    ("Sequential as body", lambda: kept(stack)),
    ("pad_value=0.5, integer input", lambda: padded_short(INTS, 0.5)),
    ("pad_value=-1.5, uint8 input", lambda: padded_short(INTS.to(torch.uint8), -1.5)),
    ("float lengths", lambda: torch.equal(
        (p := MaxPool(stack()))(X, lengths=torch.tensor([20.9, 30.2])),
        p(X, lengths=torch.tensor([20, 30])))),
    ("bool lengths", lambda: MaxPool(nn.Tanh(), geometry=Geometry(1))(
        X, lengths=torch.tensor([True, True])).shape),
    ("tile_size=True", lambda: MaxPool(stack(), tile_size=True)(X).shape),
    ("tile_size=np.int64(8)", lambda: MaxPool(stack(), tile_size=np.int64(8))(X).shape),
    ("empty batch, max", lambda: MaxPool(stack())(X[:0]).shape),
    ("empty batch, sum", lambda: Reduce(stack(), op="sum")(X[:0]).shape),
    ("integer body output", lambda: MaxPool(Integers(), geometry=Geometry(1))(X).shape),
    ("verify with inf in the result", infinite),
    ("torch.func.grad, windows", lambda: torch.func.grad(
        lambda x: MaxPool(stack())(x).sum())(X).shape),
    ("torch.func.grad, sum", lambda: torch.func.grad(
        lambda x: Reduce(stack(), op="sum")(x).sum())(X).shape),
]  # fmt: skip

if __name__ == "__main__":
    for name, f in FINDINGS:
        print(f"{name:40}{attempt(f)}")
