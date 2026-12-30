"""
Every operation the static analysis allows, checked against the naive reference.

The operations come from the analysis' own tables, so a new entry is tested (or
fails the test for lack of a template) without anyone remembering to add it.
"""

from __future__ import annotations

import functools
import inspect
import itertools
import operator
import re
import warnings
from typing import Any

import pytest
import torch
from torch import Tensor
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

import cmpool
from cmpool import _analysis
from cmpool._analysis import analyze
from cmpool._geometry import TilePlan
from cmpool._reference import reference_max_pool
from cmpool._reference import reference_reduce
from cmpool.functional import max_pool
from cmpool.functional import reduce

GLOBALS = {"torch": torch, "nn": nn, "F": F, "operator": operator}

# Many operations accept only some values, so each is tried on these in turn.
_DOMAINS = [
    "{x}", "({x}.sigmoid() * 0.8 + 0.1)", "({x}.sigmoid() + 1.1)", "({x} > 0)",
]  # fmt: skip
_CHAINED = ["{x}", "{x}.sigmoid_().mul_(0.8).add_(0.1)", "{x}.sigmoid_().add_(1.1)"]
_REST = ["", ", {b}", ", {b}, {c}", ", 0.3", ", 0.3, 0.7", ", {b} > 0, 0.5", ", ({b} > 0)"]
_AUGMENTED = ["+=", "-=", "*=", "/=", "//=", "%=", "**="]


def _name_in(module: Any, function: Any) -> str | None:
    return next((k for k, v in vars(module).items() if v is function and k[0] != "_"), None)


@functools.cache
def pointwise(in_place: bool = False) -> dict[str, list[str]]:
    """
    Code of every elementwise operation allowed, by name: templates over the
    values {a} and, for some, {b} and {c}. All results are float64.
    """
    calls: dict[str, tuple[str, list[str]]] = {}
    names = sorted(_analysis._POINTWISE_NAMES)
    if in_place:
        for name in names:
            if hasattr(Tensor, f"{name}_"):
                calls[f"{name}_"] = ("{x}." + name + "_({rest})", _CHAINED)
    else:
        for name in names:
            if hasattr(Tensor, name):
                calls[f"Tensor.{name}"] = ("{x}." + name + "({rest})", _DOMAINS)
        for function in _analysis._POINTWISE_FUNCTIONS:
            for module in (torch, F, operator):
                name = _name_in(module, function)
                if name is not None and (module is not operator or name[0] != "i"):
                    path = f"{module.__name__}.{name}".replace("torch.nn.functional", "F")
                    path = path.replace("_operator", "operator")
                    calls[path] = (path + "({x}, {rest})", _DOMAINS)
                    break
    torch.manual_seed(0)
    values = {k: torch.randn(3, 4, 9, dtype=torch.float64) for k in "abc"}
    found: dict[str, list[str]] = {}
    for name, (call, domains) in sorted(calls.items()):
        found[name] = []
        for rest in _REST:
            # One domain per kind of arguments is enough.
            for domain in domains:
                x = domain.format(x="{a}")
                code = call.replace("{x}", x).replace("{rest}", rest.removeprefix(", "))
                code = code.replace(", )", ")")
                scope = {k: v.clone() for k, v in values.items()}
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        out = eval(code.format(**{k: k for k in "abc"}), {**GLOBALS, **scope})
                except (RuntimeError, TypeError, ValueError):
                    continue
                if not isinstance(out, Tensor) or out.shape != values["a"].shape:
                    continue
                if not out.isfinite().all():
                    continue
                if out.dtype != torch.float64:
                    code = f"({code}).double()"
                found[name].append(code)
                break
    return found


def activations() -> list[str]:
    """Code that makes each elementwise module allowed, in place too where possible."""
    out = []
    for cls in _analysis._POINTWISE_MODULES:
        args = "0.1, 0.2" if cls is nn.Threshold else ""
        out.append(f"nn.{cls.__name__}({args})")
        if "inplace" in inspect.signature(cls).parameters:
            out.append(f"nn.{cls.__name__}({args + ', ' if args else ''}inplace=True)")
    return out


################################################################################
# Checks
################################################################################


def make_body(code: str, init: str = "") -> nn.Module:
    """A conv, then `code`, whose lines read and write `h` (B, 4, S)."""
    source = "def forward(self, x):\n    h = self.conv(x)\n"
    source += "".join(f"    {line}\n" for line in code.split("\n")) + "    return h"
    scope: dict[str, Any] = {}
    exec(source, dict(GLOBALS), scope)
    body = type("Body", (nn.Module,), {"forward": scope["forward"]})()
    torch.manual_seed(0)
    body.conv = nn.Conv1d(4, 4, 3, dtype=torch.float64)
    exec(init, {**GLOBALS, "self": body})
    return body


def _check(code: str, init: str = "", grads: bool = True) -> None:
    """Pooling in tiles gives the values and gradients of the naive reference."""
    torch.manual_seed(1)
    x = torch.randn(2, 4, 23, dtype=torch.float64)
    for traced in (False, True):
        body = make_body(code, init)
        params = list(body.parameters())
        for got, want in (
            (lambda b=body, t=traced: reduce(b, x * 1, op="sum", tile_size=5, traced=t),
             lambda b=body: reference_reduce(b, x * 1, op="sum")),
            (lambda b=body, t=traced: max_pool(b, x * 1, tile_size=5, traced=t),
             lambda b=body: reference_max_pool(b, x * 1)[0]),
        ):  # fmt: skip
            try:
                expected = want()
            except RuntimeError as error:  # torch cannot do it either
                assert "derivative" in str(error)
                continue
            assert expected.isfinite().all()
            y = got()
            torch.testing.assert_close(y, expected, rtol=1e-9, atol=1e-9)
            assert y.requires_grad == expected.requires_grad
            if not grads or not y.requires_grad:
                continue
            try:
                wanted = torch.autograd.grad(expected.sum(), params, allow_unused=True)
            except RuntimeError:  # torch has no gradients for it either
                continue
            for g, w in zip(
                torch.autograd.grad(y.sum(), params, allow_unused=True), wanted, strict=True
            ):
                assert (g is None) == (w is None)
                if g is not None:
                    torch.testing.assert_close(g, w, rtol=1e-8, atol=1e-8, equal_nan=True)


def _raises_in_backward(code: str, init: str = "") -> bool:
    try:
        make_body(code, init)(torch.randn(2, 4, 23, dtype=torch.float64)).sum().backward()
    except RuntimeError as error:
        return "does not require grad" not in str(error)
    return False


def _check_in_place(code: str, init: str = "") -> None:
    if _raises_in_backward(code, init):  # then only the values can be right
        with torch.no_grad():
            _check(code, init, grads=False)
    else:
        _check(code, init)


################################################################################
# Elementwise operations
################################################################################


@pytest.mark.parametrize("name", sorted(pointwise()))
def test_pointwise_operation(name: str) -> None:
    templates = pointwise()[name]
    assert templates, f"{name} is allowed, but no template runs it: extend _REST or _DOMAINS"
    for template in templates:
        _check("h = " + template.format(a="h", b="h * 2", c="h.abs()"))


# Finite gradients wherever `h` isn't 0, but infinite derivatives (or 0 / 0) there.
_INFINITE_AT_ZERO = [
    *(f"h = (h.abs() / 9).{name}()" for name in
      ("sqrt", "rsqrt", "log", "log2", "log10", "logit", "erfinv", "reciprocal")),
    *(f"h = (1 - h.abs() / 9).{name}()" for name in ("asin", "acos", "atanh")),
    "h = (1 + h.abs()).acosh()", "h = (h.abs() / 9 - 1).log1p()", "h = 1 / h", "h = h / h.abs()",
    "h = h % (h * 2)", "h = torch.fmod(h, h * 2)", "h = h.abs() ** 0.5", "h = h.abs().pow(-1)",
    "h = torch.float_power(h.abs(), 0.5)", "h = h.abs() ** h", "h = torch.xlogy(h, h.abs())",
    "h = torch.atan2(h, h * 2)", "h = torch.hypot(h, h)", "h = torch.addcdiv(h, h, h * 2)",
    "h = h.mT\nh = (1 / h).mT", "h = (1 / h.permute(2, 1, 0)).permute(2, 1, 0)",
    "h = h + 1 / h.mean(1, keepdim=True)", "v = h.abs()\nv.sqrt_()\nh = v",
    "v = h * 1\nw = v\nw.div_(v * 2 + h)\nh = v + w", "h = h * 1\nh /= h * 2",
    "h = 1 / (h[..., 2:] - h[..., :-2])", "h = h ** (h.shape[1] - 5)",
]  # fmt: skip


def _check_finite(body: nn.Module, x: Tensor, lengths: Tensor, **options: Any) -> None:
    """The pools give the reference's gradients, which are finite."""
    x.requires_grad_()
    inputs = [x, *body.parameters()]
    geometry = analyze(body, ndim=x.dim() - 2, traced=True).geometry
    options |= {"lengths": lengths, "traced": True}
    total = reference_reduce(body, x * 1, op="sum", lengths=lengths, geometry=geometry)
    top = reference_max_pool(body, x * 1, lengths=lengths, geometry=geometry)[0]
    for pool, want in (
        (lambda: reduce(body, x * 1, op="sum", **options), total),
        (lambda: max_pool(body, x * 1, **options), top),
        (lambda: max_pool(body, x * 1, algorithm="tiles", **options), top),
    ):
        got = pool()
        torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-9)
        wanted = torch.autograd.grad(want.sum(), inputs, retain_graph=True)
        assert all(w.isfinite().all() for w in wanted)
        for g, w in zip(torch.autograd.grad(got.sum(), inputs), wanted, strict=True):
            torch.testing.assert_close(g, w, rtol=1e-8, atol=1e-8)


# With tiles of 5: past every sample's end, inside some samples, inside all of them.
@pytest.mark.parametrize("lengths", [[23, 9, 5], [23, 21, 17], [23, 23, 23]])
@pytest.mark.parametrize("padding", [0, 1])
@pytest.mark.parametrize("code", _INFINITE_AT_ZERO)
def test_infinite_derivatives_past_the_end_do_not_reach_the_gradients(
    code: str, padding: int, lengths: list[int]
) -> None:
    init = f"self.conv = nn.Conv1d(4, 4, 3, padding={padding}, bias=False, dtype=torch.float64)"
    body = make_body(code, init)
    torch.manual_seed(1)
    x = torch.randn(3, 4, 23, dtype=torch.float64)
    _check_finite(body, x, torch.tensor(lengths), tile_size=5)


_NORMALIZED = {
    "divide": "h = h / h.square().sum(1, keepdim=True)",
    "in-place": "g = h * 1\ng /= h.square().sum(1, keepdim=True)\nh = g",
    "sqrt": "h = h.abs().sqrt()",
    "log": "h = h.abs().log()",
}


@pytest.mark.parametrize("backend", [None, "eager"])
@pytest.mark.parametrize("ragged", [False, True])
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("kind", _NORMALIZED)
def test_infinite_derivatives_between_padded_layers(
    kind: str, ndim: int, ragged: bool, backend: str | None
) -> None:
    conv = f"nn.Conv{ndim}d(4, 4, 3, padding=1, bias=False, dtype=torch.float64)"
    body = make_body(f"{_NORMALIZED[kind]}\nh = self.last(h)",
                     f"self.conv = {conv}; self.last = {conv}")  # fmt: skip
    size = {1: 23, 2: 13, 3: 9}[ndim]
    torch.manual_seed(1)
    x = torch.randn(2, 4, *[size] * ndim, dtype=torch.float64)
    lengths = torch.tensor([[size] * ndim, [size - 2 * ragged] * ndim])
    options = {"compile_options": {"backend": backend}} if backend else {}
    _check_finite(body, x, lengths.squeeze(1) if ndim == 1 else lengths, tile_size=6, **options)


@pytest.mark.gpu
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("kind", ["divide", "sqrt"])
def test_infinite_derivatives_on_the_gpu(kind: str, ndim: int, compiled: bool) -> None:
    conv = f"nn.Conv{ndim}d(4, 4, 3, padding=1, bias=False, dtype=torch.float64)"
    body = make_body(f"{_NORMALIZED[kind]}\nh = self.last(h)",
                     f"self.conv = {conv}; self.last = {conv}").cuda()  # fmt: skip
    size = {1: 23, 2: 13, 3: 9}[ndim]
    x = torch.randn(2, 4, *[size] * ndim, dtype=torch.float64, device="cuda")
    lengths = torch.tensor([[size] * ndim, [size - 2] * ndim])
    options = {"compile_options": {}} if compiled else {}
    _check_finite(body, x, lengths.squeeze(1) if ndim == 1 else lengths, tile_size=6, **options)


@pytest.mark.parametrize("init", [
    "self.conv = nn.Conv1d(4, 4, 1, bias=False, dtype=torch.float64)",  # 0 from the first position
    "self.conv = nn.Conv1d(4, 4, 3, padding=1, bias=False, dtype=torch.float64)",
])  # fmt: skip
def test_samples_that_end_anywhere_in_a_tile(init: str) -> None:
    """Off by one, the pool would skip masks that it needs."""
    init += "; self.last = nn.Conv1d(4, 4, 3, padding=1, dtype=torch.float64)"
    body = make_body(f"{_NORMALIZED['divide']}\nh = self.last(h)", init)
    torch.manual_seed(1)
    x = torch.randn(2, 4, 19, dtype=torch.float64)
    for length in range(4, 20):
        for tile_size in (5, 6):
            lengths = torch.tensor([length, 19])
            _check_finite(body, x.detach(), lengths, tile_size=tile_size)
            _check_finite(body, x[:, :, :length].detach(), lengths.clamp(max=length),
                          tile_size=tile_size)  # fmt: skip


@pytest.mark.parametrize("backend", [None, "eager"])
@pytest.mark.parametrize("init", [
    "self.conv = nn.Conv1d(4, 4, 2, padding=1, bias=False)",
    "self.conv = nn.Conv1d(4, 4, 2, padding=2, dilation=4, bias=False)",
    "self.conv = nn.Conv1d(4, 4, 3, padding=2, stride=2, bias=False)",
])  # fmt: skip
def test_infinite_derivatives_next_to_a_tiles_start(init: str, backend: str | None) -> None:
    """
    A tile that starts at or after a sample's end holds only zeros of it, and its first outputs
    read the tile's padding instead of the sample's last input.
    """
    body = make_body("h = torch.tanh(1 / h)", f"{init}; self.double()")
    options = {"compile_options": {"backend": backend}} if backend else {}
    torch.manual_seed(1)
    geometry = analyze(body, ndim=1, traced=True).geometry
    checked = 0
    for size, length, tile_size in itertools.product((6, 11), (3, 4, 5, 6), (1, 4, 7)):
        x = torch.randn(2, 4, size, dtype=torch.float64)
        lengths = torch.tensor([length, length])
        total = reference_reduce(body, x, op="sum", lengths=lengths, geometry=geometry)
        plain = torch.autograd.grad(total.sum(), list(body.parameters()))
        if all(g.isfinite().all() for g in plain):  # else the body reads only padding
            checked += 1
            _check_finite(body, x, lengths, tile_size=tile_size, **options)
    assert checked > 6


@pytest.mark.parametrize("backend", [None, "eager"])
@pytest.mark.parametrize("kernel", [2, 3])
def test_infinite_derivatives_with_zeros_at_a_tiles_edge(kernel: int, backend: str | None) -> None:
    """Next to its edges, a tile sees only the zeros there: the input goes on, the tile does not."""
    conv = f"nn.Conv1d(4, 4, {kernel}, padding=1, bias=False).double()"
    body = make_body("h = torch.tanh(1 / h)", f"self.conv = {conv}")
    options = {"compile_options": {"backend": backend}} if backend else {}
    torch.manual_seed(1)
    for lengths, position in itertools.product(([20, 20], [20, 15]), range(1, 13)):
        x = torch.randn(2, 4, 20, dtype=torch.float64)
        x[:, :, position : position + kernel - 1] = 0
        _check_finite(body, x, torch.tensor(lengths), tile_size=6, **options)


@pytest.mark.parametrize("backend", [None, "eager"])
@pytest.mark.parametrize("lengths", [[23, 23], [23, 11]])
@pytest.mark.parametrize("code", [
    "h = h + h.abs().sqrt()", "v = h.exp()\nh = v * v.log()",
    "v = h.relu() + 0.1\nh = v.sqrt() * h + v",
    "v = h.abs()\nh = self.last(v) + v.log()", "v = h.abs()\nh = v.log() + self.last(v)",
    "v = h.abs()\nh = self.pool(v) + v.rsqrt()", "v = h.abs()\nh = v.rsqrt() + self.pool(v)",
    "v = h.abs()\nh = (v.mT.log() + v.mT).mT",
    "v = h.abs()\na, b = v.chunk(2, 1)\nh = torch.cat([a.log() * b, a], 1)",
    # Views that are shorter than the memory they share.
    "v = h.abs()\nw = v[:, :, 1:-1]\nh = w.log() + v[:, :, 2:]",
    "v = h.abs()\nw = v[:, :, 1:-1]\nh = v[:, :, 2:].exp() * w.log()",
    "v = h.abs()\nw = v[:, :, 1:-1]\nh = v[:, :, 2:] ** 2 / w",
    "v = h.abs()\nw = self.crop(v)\nh = w.log() + v[:, :, 2:]",
])  # fmt: skip
def test_values_that_other_operations_use_too(
    code: str, lengths: list[int], backend: str | None
) -> None:
    """The pools may overwrite values that feed no output, but others may share their memory."""

    @cmpool.local(receptive_field=3)
    class Crop(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return x[:, :, 1:-1]

    conv = "nn.Conv1d(4, 4, 3, padding=1)"
    init = f"self.conv = {conv}; self.last = {conv}; self.pool = nn.MaxPool1d(3, 1, 1)"
    body = make_body(f"{code}\nh = self.last(h)", init)  # uses all parameters
    body.crop = Crop()
    body.double()
    options = {"compile_options": {"backend": backend}} if backend else {}
    torch.manual_seed(1)
    for tile_size in (9, 12, 30):
        x = torch.randn(2, 4, 23, dtype=torch.float64)
        _check_finite(body, x, torch.tensor(lengths), tile_size=tile_size, **options)


@pytest.mark.parametrize("tile_size", [5, 100])
def test_the_input_is_never_overwritten(tile_size: int) -> None:
    class Body(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return F.pad(x.sqrt(), (2, 2)).log1p()

    x = torch.rand(2, 4, 23, dtype=torch.float64, requires_grad=True)
    before = x.detach().clone()
    for lengths in ([23, 23], [23, 9]):
        options: dict[str, Any] = {
            "lengths": torch.tensor(lengths), "tile_size": tile_size, "traced": True
        }  # fmt: skip
        reduce(Body(), x, **options).sum().backward()
        max_pool(Body(), x, **options).sum().backward()
        max_pool(Body(), x, algorithm="tiles", **options).sum().backward()
        assert torch.equal(x, before)


def test_a_large_dividend_past_the_end_does_not_overflow() -> None:
    """A dividend past the end is not masked, so the divisor's constant must not enlarge it."""
    code = "h = (h + 4e4) / (h.abs() + 1e4)\nh = self.last(h)"
    body = make_body(code, "self.last = nn.Conv1d(4, 4, 3); self.half()")
    x = torch.randn(2, 4, 23, dtype=torch.float16)
    y = reduce(body, x, op="sum", lengths=torch.tensor([23, 7]), tile_size=5, traced=True)
    for g in torch.autograd.grad(y.sum(), list(body.parameters())):
        assert g.isfinite().all()


def test_only_tiles_past_a_samples_end_are_masked() -> None:
    class Count(TorchDispatchMode):
        masks = 0

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None):
            self.masks += "masked_fill" in str(func)
            return func(*args, **(kwargs or {}))

    body = make_body("h = h / h.exp()\nh = self.last(h)",
                     "self.last = nn.Conv1d(4, 4, 3, padding=1, dtype=torch.float64)")  # fmt: skip
    x = torch.randn(2, 4, 60, dtype=torch.float64)

    def masks(lengths: list[int], tile_size: int = 10) -> int:
        with Count() as count:
            reduce(body, x, lengths=torch.tensor(lengths), tile_size=tile_size, traced=True)
        return count.masks

    # The divisor and the padded conv's input in the one or two tiles that reach the end; the
    # reduction itself masks each tile's invalid outputs.
    everywhere, equal, ragged = masks([60, 4]), masks([60, 60]), masks([60, 40])
    assert equal < ragged < everywhere
    tiles = len(TilePlan(analyze(body, ndim=1, traced=True).geometry, (60,), 10))
    assert everywhere - equal >= 2 * (tiles - 2)


def test_infinite_derivatives_in_a_tile_that_reads_only_padding() -> None:
    class Body(nn.Module):
        norm: nn.Module

        def forward(self, x: Tensor) -> Tensor:
            return F.pad(self.norm(1 / x), (3, 0))

    body = Body()
    body.norm = nn.BatchNorm1d(4, dtype=torch.float64).eval()
    x = torch.randn(2, 4, 6, dtype=torch.float64)
    geometry = analyze(body, ndim=1, traced=True).geometry
    got = reduce(body, x, op="sum", tile_size=1, traced=True)
    want = reference_reduce(body, x, op="sum", geometry=geometry)
    for g, w in zip(
        torch.autograd.grad(got.sum(), list(body.parameters())),
        torch.autograd.grad(want.sum(), list(body.parameters())),
        strict=True,
    ):
        torch.testing.assert_close(g, w)


@pytest.mark.parametrize("code", ["h = h / 2", "h = h.div(3)", "h = h ** 2", "h = h % 0.3"])
def test_finite_derivatives_cost_no_mask(code: str) -> None:
    graph = analyze(make_body(code), ndim=1, traced=True).graph
    assert graph is not None
    assert not any(node.target is _analysis._mask_singular for node in graph.graph.nodes)


@pytest.mark.parametrize("code", ["h = h / h.exp()", "h = h % h.exp()", "h = h * 1\nh /= h.exp()"])
def test_a_division_masks_only_its_divisor(code: str) -> None:
    graph = analyze(make_body(code), ndim=1, traced=True).graph
    assert graph is not None
    (mask,) = [n for n in graph.graph.nodes if n.target is _analysis._mask_singular]
    assert isinstance(mask.args[0], torch.fx.Node) and mask.args[0].target == "exp"
    assert mask.args[-2] is False  # not in place: the division does not write to it


@pytest.mark.parametrize("name", sorted(pointwise(in_place=True)))
def test_pointwise_in_place_operation(name: str) -> None:
    """Under another name: the result must show in `h` itself."""
    templates = pointwise(in_place=True)[name]
    for template in templates:
        code = "v = h\n"
        code += "b = h * 2\n" if "{b}" in template else ""
        code += "c = h + 1\n" if "{c}" in template else ""
        _check_in_place(code + template.format(a="v", b="b", c="c"))


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("view", ["h", "h.mT", "h.detach()", "h[:, 1:]"])
@pytest.mark.parametrize("op", [*_AUGMENTED, "&=", "|=", "^="])
def test_augmented_assignment(op: str, view: str, traced: bool) -> None:
    """`v **= 2` is in place for tensors, whatever name or view v is."""
    if op in ("&=", "|=", "^="):
        code = f"h = h > 0\nv = {view}\nv {op} True\nh = h.double()"
    else:
        code = f"h = h.sigmoid() + 0\nv = {view}\nv {op} 0.7"
    if view == "h":
        _check_in_place(code)
        return
    with pytest.raises(ValueError, match="modifies a tensor in place, and another view"):
        analyze(make_body(code), traced=traced)


@pytest.mark.parametrize("op", ["+=", "-=", "*=", "//=", "%=", "**="])
def test_augmented_assignment_of_numbers(op: str) -> None:
    """Sizes are plain numbers, and share no memory with the tensor they come from."""
    _check(f"n = h.shape[1]\nn {op} 2\nh = h + h[:, 1:2] * n")


@pytest.mark.parametrize("layer", activations())
def test_activation_module(layer: str) -> None:
    _check_in_place("h = self.m(h)", init=f"self.m = {layer}")
    if "inplace" in layer:
        _check_in_place("self.m(h)", init=f"self.m = {layer}")


################################################################################
# Everything else
################################################################################

# By handler: the code before the call, its other arguments, and the code after it.
_STRUCTURAL: dict[str, list[tuple[str, str, str]]] = {
    "_permute": [("", "(0, 2, 1)", ".mT"), ("", "dims=(2, 0, 1)", ".permute(1, 2, 0)")],
    "_transpose": [("", "1, -1", ".mT"), ("", "-2, 2", ".mT")],
    "_movedim": [("", "1, 2", ".mT"), ("", "(0, 1), (1, 0)", ".transpose(0, 1)")],
    "_unsqueeze": [("", "1", ".flatten(1, 2)"), ("", "dim=-1", ".squeeze(-1)")],
    "_squeeze": [(".unsqueeze(1)", "1", ""), (".unsqueeze(1)", "dim=(1,)", "")],
    "_flatten": [(".unsqueeze(1)", "1, 2", ""), ("", "1, 1", "")],
    "_unflatten": [("", "1, (2, -1)", ".sum(1)"), ("", "2, (-1,)", "")],
    "_split": [("", "2, 1", "[1]"), ("", "2, dim=-2", "[0]")],
    "_unbind": [("", "1", "[2].unsqueeze(1)"), ("", "dim=-2", "[-1].unsqueeze(1)")],
    "_along": [("", "dim=1", ""), (".mT", "dim=-1", ".mT")],
    "_reduce": [("", "1", ""), ("", "dim=1, keepdim=True", ""), ("", "-2, True", "")],
    "_size": [("", "1", ""), ("", "", "[1]")],
    "_dim": [("", "", "")],
    "_cast": [("", "", "")],
    "_layer_norm": [(".mT", "(4,)", ".mT")],
}
_CASTS = {"to": "torch.float32", "type": "torch.float32", "type_as": "h.float()"}
_OTHER = {  # whole calls, for handlers whose arguments are not `(h, numbers)`
    "matmul": ["h = {f}(h.mT, self.p).mT", "h = {f}(h.mT, self.p[0]).unsqueeze(1)"],
    "linear": ["h = {f}(h.mT, self.p).mT", "h = {f}(h.mT, self.p, self.p[0]).mT"],
    "embedding": ["h = {f}((h.sigmoid() * 3).long(), self.p).sum(-1)"],
    "cat": ["h = {f}([h, h * 2], 1)", "h = {f}(h.chunk(2, 1)[::-1], dim=-2)"],
    "stack": ["h = {f}([h, h * 2], 1).sum(1)", "h = {f}([h, h * 2], dim=-1).amax(-1)"],
    "conv": ["h = {f}(h, self.w)", "h = {f}(h, self.w, dilation=2)"],
    "max_pool": ["h = {f}(h, 2)", "h = {f}(h, 3, 1, dilation=2)"],
    "avg_pool": ["h = {f}(h, 2)", "h = {f}(h, 3, stride=2)"],
    "pad": ["h = {f}(h, (0, 0))"],
}


def _structural_cases() -> list[tuple[str, str]]:
    cases = []
    tables: list[tuple[Any, Any]] = [
        *_analysis._FUNCTIONS.items(),
        *((name, handler) for name, handler in _analysis._METHODS.items()),
        *((getattr(torch, n), _analysis._Interpreter._cast)
          for n in sorted(_analysis._CAST_NAMES) if callable(getattr(torch, n, None))),
    ]  # fmt: skip
    for target, handler in tables:
        if isinstance(target, str):
            name, call = target, "{h}." + target + "({args})"
        else:
            module = next(m for m in (F, torch, operator) if _name_in(m, target))
            name = str(_name_in(module, target))
            path = f"{ {F: 'F', torch: 'torch', operator: 'operator'}[module] }.{name}"
            call = path + "({h}, {args})"
            kind = {"concat": "cat", "concatenate": "cat"}.get(name, re.sub(r"\dd$", "", name))
            if kind in _OTHER:
                if not name.endswith(("2d", "3d")):  # the same handler as 1d
                    cases += [(path, code.format(f=path)) for code in _OTHER[kind]]
                continue
        if name == "matmul":
            cases.append(("Tensor.matmul", "h = h.mT.matmul(self.p).mT"))
            continue
        for before, args, after in _STRUCTURAL[handler.__name__]:
            if name == "normalize":
                args = "p=2.0, " + args
            if name in _CASTS:
                args = _CASTS[name]
            if name in ("max", "min", "median"):
                after = "[0]"
            result = call.format(h=f"h{before}", args=args).replace(", )", ")") + after
            if handler.__name__ == "_reduce" and "True" not in args:
                result = f"({result}).unsqueeze(1)"
            if handler.__name__ in ("_size", "_dim"):
                result = f"h * {result}"
            else:
                result = f"({result}).double()"
            label = name if isinstance(target, str) else call.split("(")[0]
            cases.append((label, f"h = {result}"))
    return cases


_CASES = _structural_cases()


@pytest.mark.parametrize("code", sorted({code for _, code in _CASES}))
def test_structural_operation(code: str) -> None:
    init = """
self.p = nn.Parameter(torch.randn(4, 4, dtype=torch.float64))
self.w = nn.Parameter(torch.randn(4, 4, 2, dtype=torch.float64))
"""
    _check(code, init)


@pytest.mark.parametrize(
    "code",
    [
        "h = h.chunk(chunks=2, dim=1)[0]",
        "h = torch.split(h, split_size_or_sections=2, dim=1)[1]",
        "h = torch.softmax(input=h, dim=1)",
        "h = torch.clone(input=h)",
        "h = torch.permute(input=h, dims=(0, 2, 1)).mT",
        "h = h.sum(axis=1, keepdims=True)",
        "h = h.cumsum(axis=1)",
        "h = torch.cat([h, h], axis=1)",
        "h = h.transpose(dim0=1, dim1=2).mT",
        "h = torch.swapaxes(h, axis0=1, axis1=2).mT",
        "h = F.max_pool1d(input=h, kernel_size=2)",
    ],
)
def test_keyword_arguments(code: str) -> None:
    _check(code)


@pytest.mark.parametrize("traced", [False, True])
def test_buffers_stay_live(traced: bool) -> None:
    """Loading a state dict changes buffers in place, after the body was analyzed."""
    init = 'self.register_buffer("b", torch.ones(4, 1, dtype=torch.float64))'
    body = make_body("h = h * (self.b * 2).clamp(0, 100)", init)
    x = torch.randn(2, 4, 23, dtype=torch.float64)
    for value in (1.0, 3.0):
        body.load_state_dict({**body.state_dict(), "b": torch.full((4, 1), value).double()})
        y = reduce(body, x, op="sum", tile_size=5, traced=traced)
        torch.testing.assert_close(y, reference_reduce(body, x, op="sum"))


def test_constant_made_in_forward() -> None:
    _check("h = h * torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=torch.float64)")


@pytest.mark.parametrize("dims", ["()", "[]"])
@pytest.mark.parametrize("name", ["sum", "mean", "amax", "amin", "logsumexp", "nansum", "all"])
def test_reducing_no_dims_is_rejected(name: str, dims: str) -> None:
    """For torch, an empty dim means all of them."""
    for call in (f"h.{name}({dims}, keepdim=True)", f"torch.{name}(h, dim={dims}, keepdim=True)"):
        with pytest.raises(ValueError, match="reduces over all axes"):
            analyze(make_body(f"h = h * {call}"))


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize(
    "code",
    [
        "self.b.add_(1)\nh = h * self.b",
        "h = h * self.b.mul_(2)",
        "b = self.b\nb += 1\nh = h * b",
        "self.b[0:1].add_(5)\nh = h * self.b",
        "torch.add(self.b, 1, out=self.b)\nh = h * self.b",
        "with torch.no_grad():\n        self.p.add_(1)\nh = h * self.p",
        "self.p.data.add_(1)\nh = h * self.p",
        "self.calls.add_(1)",
    ],
)
def test_writing_to_a_buffer_or_parameter_is_rejected(code: str, traced: bool) -> None:
    """Every tile would see another value. The analysis itself must not write either."""
    init = """
self.p = nn.Parameter(torch.ones(4, 1, dtype=torch.float64))
self.register_buffer("b", torch.ones(4, 1, dtype=torch.float64))
self.register_buffer("calls", torch.zeros(()))
"""
    body = make_body(code, init)
    before = {k: v.clone() for k, v in body.state_dict().items()}
    with pytest.raises(ValueError, match="writes to a buffer or parameter"):
        analyze(body, traced=traced)
    for name, value in body.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_writing_to_a_copy_of_a_buffer_is_fine() -> None:
    init = 'self.register_buffer("b", torch.ones(4, 1, dtype=torch.float64))'
    _check("b = self.b.clone()\nb += 1\nh = h * b", init)
    _check("b = self.b * 2\nb.mul_(3)\nh = h * b", init)


def test_linear_with_a_bias_from_the_input_is_rejected() -> None:
    init = "self.p = nn.Parameter(torch.randn(4, 4, dtype=torch.float64))\n"
    init += "self.wide = nn.Conv1d(4, 4, 3, padding=1, dtype=torch.float64)"
    code = "h = F.linear(h.mT, self.p, self.wide(h).mT).mT"
    with pytest.raises(ValueError, match="derived from the input"):
        analyze(make_body(code, init), traced=True)


@pytest.mark.parametrize(
    "code",
    [
        "h = F.linear(h.mT, weight=self.p).mT",
        "h = (h.mT @ self.one).mT",
        "h = (h.unflatten(1, (2, 2)).mT @ self.pairs).mT.flatten(1, 2)",
        "h = h.unflatten(1, (2, 2)).sum((1, 2)).unsqueeze(1)",
        "h = torch.stack([h, h * 2], -2).sum(-2)",
        "h = h.flatten(2)",
        "h = F.layer_norm(h.unflatten(1, (2, 2)).movedim(-1, 1), (2, 2)).flatten(2).mT",
        "h = self.slope(h.mT).mT",
        "v = h.clone()\nv += 1\nh = h * v",
        "v = torch.clone(h)\nv += 1\nh = h * v",
        "h = self.reflect(h)",
        "h = h[..., 0:-1]",
        "h = h[:, : h.shape[1] // 2]",
    ],
)
def test_other_allowed_uses(code: str) -> None:
    init = """
self.p = nn.Parameter(torch.randn(4, 4, dtype=torch.float64))
self.one = nn.Parameter(torch.randn(1, 4, 4, dtype=torch.float64))
self.pairs = nn.Parameter(torch.randn(2, 2, 2, dtype=torch.float64))
self.slope = nn.PReLU(dtype=torch.float64)
self.reflect = nn.Conv1d(4, 4, 3, padding_mode="reflect", dtype=torch.float64)
"""
    _check(code, init)


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize(
    ("pool", "options"),
    [
        ("max", "ceil_mode=True"),
        ("max", "padding=1"),
        ("max", "padding=1, ceil_mode=True"),
        ("avg", "ceil_mode=True"),
        ("avg", "padding=1"),
        ("avg", "padding=1, ceil_mode=True"),
        ("avg", "padding=1, count_include_pad=False"),
        ("avg", "padding=1, ceil_mode=True, count_include_pad=False"),
    ],
)
def test_padded_pool_ends_with_each_sample(pool: str, options: str, functional: bool) -> None:
    """Samples of different sizes, all below or above zero: the padding must not win or count."""
    if functional:
        code, init = f"h = F.{pool}_pool1d(h, 3, 2, {options})", ""
    else:
        code, init = "h = self.m(h)", f"self.m = nn.{pool.title()}Pool1d(3, 2, {options})"
    for sign in ("-", "+"):
        body = make_body(f"h = {sign}h.exp()\n{code}", init)
        x = torch.randn(4, 4, 24, dtype=torch.float64)
        lengths = torch.tensor([24, 23, 14, 9])
        got = reduce(body, x, op="sum", lengths=lengths, tile_size=5, traced=True)
        torch.testing.assert_close(got, reference_reduce(body, x, op="sum", lengths=lengths))
        got = max_pool(body, x, lengths=lengths, tile_size=5, traced=True)
        torch.testing.assert_close(got, reference_max_pool(body, x, lengths=lengths)[0])


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("options", ["padding=1", "ceil_mode=True", "padding=1, ceil_mode=True"])
def test_padded_average_with_a_fixed_divisor(options: str, functional: bool) -> None:
    """Only the 2D and 3D pools have one."""
    options += ", divisor_override=2"
    conv = nn.Conv2d(2, 3, 3).double()
    if functional:
        forward = eval(f"lambda self, x: F.avg_pool2d(self.conv(x), 3, 2, {options})", GLOBALS)
        body = type("Body", (nn.Module,), {"forward": forward})()
        body.conv = conv
    else:
        body = nn.Sequential(conv, eval(f"nn.AvgPool2d(3, 2, {options})", GLOBALS))
    x = torch.randn(3, 2, 16, 15, dtype=torch.float64)
    lengths = torch.tensor([[16, 15], [9, 14], [15, 8]])
    got = reduce(body, x, op="sum", lengths=lengths, tile_size=7, traced=True)
    torch.testing.assert_close(got, reference_reduce(body, x, op="sum", lengths=lengths))
