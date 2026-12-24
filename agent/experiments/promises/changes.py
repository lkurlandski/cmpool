"""
What happens when something changes after a pool was made, or between forward and backward:

    CUDA_VISIBLE_DEVICES= uv run python agent/experiments/promises/changes.py

Each change is tried with every algorithm, traced or not, and compared with plain torch, which gets
the same change at the same time. "SILENT" means a different result without an error. "random": a
dropout layer is in train mode with traced=True, which is allowed and can't be compared.
"""

from __future__ import annotations

import os
import sys
import warnings
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor
from torch import nn
from torch.nn.utils import parametrizations
from torch.nn.utils import prune

import cmpool

warnings.simplefilter("ignore")
D = torch.float64


class Body(nn.Module):
    """Unpadded; `flag`, `scale` and `items` are settings that forward reads."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(4, 6, 3, dtype=D)
        self.act = nn.LeakyReLU(0.1)
        self.norm = nn.BatchNorm1d(6, dtype=D).eval()
        self.drop = nn.Dropout(0.5).eval()
        self.pool = nn.MaxPool1d(2, 1)
        self.last = nn.Conv1d(6, 5, 3, dtype=D)
        self.register_buffer("shift", torch.ones(1, 5, 1, dtype=D))
        self.flag = False
        self.scale = 1.0
        self.items = [1.0]

    def forward(self, x: Tensor) -> Tensor:
        h = self.pool(self.drop(self.norm(self.act(self.conv(x)))))
        h = self.last(h) * self.scale * self.items[0] + self.shift
        return h.tanh() if self.flag else h


def center(m: nn.Module, args: Any, y: Tensor) -> Tensor:
    return minus_mean(y)


def minus_mean(y: Tensor) -> Tensor:
    return y - y.mean(2, keepdim=True)


def fresh(*shape: int) -> nn.Parameter:
    return nn.Parameter(torch.randn(*shape, dtype=D, generator=torch.manual_seed(5)))


def conv(*args: Any, **kwargs: Any) -> nn.Module:
    torch.manual_seed(6)
    return nn.Conv1d(*args, dtype=D, **kwargs)


def new_state(b: Body, assign: bool) -> None:
    state = {k: v * 1.5 if v.is_floating_point() else v for k, v in b.state_dict().items()}
    b.load_state_dict(state, assign=assign)


def put(module: Any, **values: Any) -> None:
    for name, value in values.items():
        setattr(module, name, value)


@torch.no_grad()
def scale_(t: Tensor) -> None:
    t.mul_(1.5)


# fmt: off
CHANGES: dict[str, Callable[[Body], Any]] = {
    "nothing": lambda b: None,
    # Values
    "parameter in place": lambda b: scale_(b.conv.weight),
    "parameter through .data": lambda b: b.conv.weight.data.mul_(1.5),
    "parameter's .data assigned": lambda b: put(b.conv.weight, data=b.conv.weight * 1.5),
    "buffer in place": lambda b: scale_(b.shift),
    "load_state_dict": lambda b: new_state(b, False),
    "load_state_dict(assign=True)": lambda b: new_state(b, True),
    "parameter object replaced": lambda b: put(b.conv, weight=fresh(6, 4, 3)),
    "buffer object replaced": lambda b: put(b, shift=b.shift * 1.5),
    "requires_grad off": lambda b: b.conv.requires_grad_(False),
    # Structure
    "layer replaced, same geometry": lambda b: put(b, last=conv(6, 5, 3)),
    "layer replaced, other geometry": lambda b: put(b, last=conv(6, 5, 5)),
    "layer replaced, other dilation+kernel": lambda b: put(b, last=conv(6, 5, 2, dilation=2)),
    "layer replaced by GroupNorm": lambda b: put(b, act=nn.GroupNorm(1, 6, dtype=D)),
    "layer replaced by active Dropout": lambda b: put(b, act=nn.Dropout(0.5)),
    "layer replaced by train-mode BatchNorm": lambda b: put(b, act=nn.BatchNorm1d(6, dtype=D)),
    "forward replaced, own module": lambda b: put(b, forward=lambda x: 2 * Body.forward(b, x)),
    "forward replaced, torch layer, local": lambda b: put(b.act, forward=lambda x: 2 * x),
    "forward replaced, torch layer, not local": lambda b: put(b.act, forward=minus_mean),
    # Settings
    "flag that forward branches on": lambda b: put(b, flag=True),
    "number that forward uses": lambda b: put(b, scale=2.0),
    "item of a list that forward uses": lambda b: b.items.__setitem__(0, 2.0),
    "layer setting, pointwise (slope)": lambda b: put(b.act, negative_slope=0.7),
    "layer setting, conv padding": lambda b: put(b.last, padding=(1,)),
    "layer setting, conv dilation": lambda b: put(b.last, dilation=(2,)),
    "layer setting, conv stride": lambda b: put(b.last, stride=(2,)),
    "layer setting, pool kernel": lambda b: put(b.pool, kernel_size=3),
    "layer setting, pool kernel and padding": lambda b: put(b.pool, kernel_size=4, padding=1),
    "layer setting, conv dilation and padding": lambda b: put(b.last, dilation=(2,), padding=(1,)),
    # Modes
    "BatchNorm to train mode": lambda b: b.norm.train(),
    "Dropout to train mode": lambda b: b.drop.train(),
    # Hooks and wrappers
    "hook on a layer, local": lambda b: b.act.register_forward_hook(lambda m, a, y: 2 * y),
    "hook on a layer, not local": lambda b: b.act.register_forward_hook(center),
    "hook on the body, local": lambda b: b.register_forward_hook(lambda m, a, y: 2 * y),
    "hook on the body, not local": lambda b: b.register_forward_hook(center),
    "backward hook on a layer": lambda b: b.act.register_full_backward_hook(lambda m, i, o: i),
    "weight_norm (parametrization)": lambda b: parametrizations.weight_norm(b.conv),
    "spectral_norm (parametrization)": lambda b: parametrizations.spectral_norm(b.conv),
    "pruning": lambda b: prune.l1_unstructured(b.conv, "weight", amount=0.5),
}
# fmt: on

KINDS: dict[str, dict[str, Any]] = {
    "windows": {},
    "windows traced": {"traced": True},
    "tiles": {"algorithm": "tiles"},
    "tiles traced": {"algorithm": "tiles", "traced": True},
    "mean": {"op": "mean"},
    "mean traced": {"op": "mean", "traced": True},
}


def make() -> Body:
    torch.manual_seed(1)
    return Body()


def make_pool(body: nn.Module, options: dict[str, Any]) -> nn.Module:
    cls = cmpool.Reduce if "op" in options else cmpool.MaxPool
    return cls(body, tile_size=12, **options)


def naive(y: Tensor, options: dict[str, Any]) -> Tensor:
    return y.mean(2) if "op" in options else y.amax(2)


def gradients(out: Tensor, body: nn.Module, x: Tensor) -> list[Tensor | None]:
    weights = torch.arange(1.0, out.numel() + 1, dtype=D).view_as(out)
    tensors = [x, *(p for p in body.parameters() if p.requires_grad)]
    return list(torch.autograd.grad((out * weights).sum(), tensors, allow_unused=True))


def same(a: list[Tensor | None], b: list[Tensor | None]) -> bool:
    if len(a) != len(b):
        return False
    pairs = [(u if u is not None else torch.zeros(()), v if v is not None else torch.zeros(()))
             for u, v in zip(a, b, strict=True)]  # fmt: skip
    return all(bool(((u - v).abs() <= 1e-9 * (1 + v.abs())).all()) for u, v in pairs)


def outcome(change: Callable[[Body], Any], options: dict[str, Any], when: str) -> str:
    x = torch.randn(2, 4, 60, dtype=D, generator=torch.manual_seed(0)).requires_grad_()
    body, plain = make(), make()
    pool = make_pool(body, options)
    want_error = None
    if when == "between calls":
        pool(x)
        change(plain)
        try:
            want = naive(plain(x), options)
            want_grads = gradients(want, plain, x)
        except Exception as error:
            want_error = error
        try:
            change(body)
            got = pool(x)
            grads = gradients(got, body, x)
        except Exception as error:
            return f"raises {type(error).__name__}" + (" (torch too)" if want_error else "")
    else:  # before backward
        params = list(plain.parameters())
        want = naive(plain(x), options)
        weights = torch.arange(1.0, want.numel() + 1, dtype=D).view_as(want)
        want_grads = list(
            torch.autograd.grad((want * weights).sum(), [x, *params], allow_unused=True)
        )
        params = list(body.parameters())
        got = pool(x)
        try:
            change(body)
            grads = list(
                torch.autograd.grad((got * weights).sum(), [x, *params], allow_unused=True)
            )
        except Exception as error:
            return f"raises {type(error).__name__}"
    if want_error is not None:
        return "SILENT (torch raises)"
    if options.get("traced") and any(type(m) is nn.Dropout and m.training for m in body.modules()):
        return "random"
    if not same([got], [want]):
        return "SILENT values"
    return "equal" if same(grads, want_grads) else "SILENT gradients"


def main() -> None:
    for when in ("between calls", "between forward and backward"):
        print(f"\n## Changed {when}\n")
        print("| Change | " + " | ".join(KINDS) + " |")
        print("|---" * (len(KINDS) + 1) + "|")
        for name, change in CHANGES.items():
            cells = [outcome(change, options, when) for options in KINDS.values()]
            print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # after errors in backward, torch can abort when Python exits (promises.md)
