"""
Bodies that modify in place a tensor that backward needs.

Plain torch raises for them in backward. `torch.utils.checkpoint` does not notice and
gives wrong gradients, so the pools that checkpoint tiles must check for it themselves.
"""

from __future__ import annotations

import itertools
from typing import Any

import pytest
import torch
from torch import Tensor
from torch import nn

import cmpool
from cmpool._analysis import analyze
from cmpool._geometry import TilePlan
from cmpool._tiling import call_body
from cmpool._tiling import ends_inside

_POOLS: dict[str, Any] = {
    "tiles": lambda body, **options: cmpool.MaxPool(body, algorithm="tiles", **options),
    "top2-tiles": lambda body, **options: cmpool.MaxPool(body, k=2, algorithm="tiles", **options),
    "mean": lambda body, **options: cmpool.Reduce(body, **options),
    "attention": lambda body, **options: cmpool.Reduce(
        body, op=cmpool.AttentionPool(3).double(), **options
    ),
}
_FIRST: list[Any] = [
    nn.Identity, nn.Sigmoid, nn.Tanh, nn.ReLU, nn.GELU, nn.SiLU, nn.ELU, lambda: nn.Conv1d(4, 4, 1),
    lambda: nn.BatchNorm1d(4).eval(), lambda: nn.MaxPool1d(2),
]  # fmt: skip
_SECOND: list[Any] = [
    nn.ReLU, nn.LeakyReLU, nn.ELU, nn.SiLU, nn.Hardswish, nn.Hardtanh, nn.Mish, nn.Hardsigmoid
]  # fmt: skip


def _body(first: nn.Module, second: nn.Module) -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv1d(2, 4, 3), first, second, nn.Conv1d(4, 3, 2)).double()


def _input() -> Tensor:
    torch.manual_seed(1)
    return torch.randn(2, 2, 40, dtype=torch.float64)


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("kind", _POOLS)
def test_modifying_a_tensor_that_backward_needs_raises(kind: str, traced: bool) -> None:
    body = _body(nn.Sigmoid(), nn.Hardswish(inplace=True))
    pool = _POOLS[kind](body, tile_size=10, traced=traced)
    with pytest.raises(RuntimeError, match=r"in place.*body\.2 \(Hardswish\).*inplace=False"):
        pool(_input())
    with torch.no_grad():  # no gradients, no problem
        values = pool(_input())
    body[2].inplace = False  # ty: ignore[invalid-assignment]
    torch.testing.assert_close(pool(_input()), values)


@pytest.mark.parametrize("kind", ["tiles", "mean"])
def test_raises_with_a_single_tile(kind: str) -> None:
    body = _body(nn.Sigmoid(), nn.Hardswish(inplace=True))
    with pytest.raises(RuntimeError, match="in place"):
        _POOLS[kind](body, tile_size=10_000)(_input())


def test_checks_a_tile_with_and_one_without_masks() -> None:
    """
    Tiles that run past a sample's end copy the input of a padded layer to mask it, so writing
    to it later is fine there, but not in the other tiles. Either can come first.
    """

    class Body(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv1d(2, 3, 1)
            self.middle = nn.Conv1d(3, 3, 3, padding=1, stride=2)
            self.last = nn.Conv1d(3, 3, 7)

        def forward(self, x: Tensor) -> Tensor:
            h = self.conv(x)
            y = self.middle(h)
            h.mul_(2)
            return self.last(nn.functional.pad(y, (6, 0)))

    body = Body().double()
    geometry = analyze(body, ndim=1, traced=True).geometry
    orders = set()
    for tile_size, size in itertools.product((18, 24, 30), range(2, 41, 2)):
        x = _input()[:, :, :size]
        plan = TilePlan(geometry, (size,), tile_size)
        inside = [ends_inside(call_body, plan, tile, None) for tile in plan]
        orders.add((inside[0], any(inside)))
        for kind in ("tiles", "mean"):
            pool = _POOLS[kind](body, tile_size=tile_size, traced=True)
            if any(inside):
                with pytest.raises(RuntimeError, match="in place"):
                    pool(x)
            else:
                pool(x).sum().backward()
    assert orders == {(True, True), (False, True), (False, False)}


def test_functional_in_place_op_raises() -> None:
    class Body(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv1d(2, 3, 3)

        def forward(self, x: Tensor) -> Tensor:
            return torch.sigmoid(self.conv(x)).mul_(2.0)

    with pytest.raises(RuntimeError, match="in place"):
        cmpool.functional.reduce(Body().double(), _input(), tile_size=10)


def test_in_place_dropout_raises_as_in_torch() -> None:
    body = _body(nn.Sigmoid(), nn.Dropout(0.5, inplace=True))
    with pytest.raises(RuntimeError, match=r"in place.*body\.2 \(Dropout\)"):
        cmpool.functional.reduce(body, _input(), traced=True, tile_size=10)


def test_frozen_layers_need_nothing_saved() -> None:
    body = _body(nn.Sigmoid(), nn.Hardswish(inplace=True))
    body[0].requires_grad_(False)  # so sigmoid's output is not needed
    pool = cmpool.Reduce(body, tile_size=10)
    pool(_input()).sum().backward()
    with pytest.raises(RuntimeError, match="in place"):
        pool(_input().requires_grad_())


@pytest.mark.parametrize("kind", ["tiles", "mean"])
def test_raises_exactly_when_plain_torch_does(kind: str) -> None:
    """Valid in-place layers keep working, with right gradients."""
    raised = 0
    for first, second in itertools.product(_FIRST, _SECOND):
        body = _body(first(), second(inplace=True))
        try:
            body(_input()).sum().backward()
        except RuntimeError:
            raised += 1
            with pytest.raises(RuntimeError, match="in place"):
                _POOLS[kind](body, tile_size=10)(_input())
            continue
        params = list(body.parameters())
        grads = torch.autograd.grad(_POOLS[kind](body, tile_size=10)(_input()).sum(), params)
        body[2].inplace = False  # ty: ignore[invalid-assignment]
        expected = torch.autograd.grad(_POOLS[kind](body, tile_size=10)(_input()).sum(), params)
        for g, eg in zip(grads, expected, strict=True):
            torch.testing.assert_close(g, eg)
    assert 0 < raised < len(_FIRST) * len(_SECOND)


def test_compiled_body_raises() -> None:
    """Here torch notices by itself, when it compiles the backward."""
    body = _body(nn.Sigmoid(), nn.Hardswish(inplace=True))
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        cmpool.functional.reduce(
            body, _input(), tile_size=10, compile_options={"backend": "aot_eager"}
        )
