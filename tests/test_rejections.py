"""
Every operation the static analysis allows is rejected where it is not local:
along the batch or a spatial axis, or with weights that differ per position.

As in test_operations.py, the operations come from the analysis' own tables.
Each body here runs in torch, so it is rejected for what it does, not for a
mistake in the test.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from test_operations import make_body
from torch import nn
from torch.nn import functional as F

import cmpool
from cmpool import _analysis
from cmpool import _geometry
from cmpool._analysis import analyze

_BATCH = r"batch axis"
_SPATIAL = r"spatial axis|spatial \d axis"

# The arguments that name an axis {d}, by handler. The rest of the table takes no axis, or
# only moves axes.
_AXIS_ARGUMENTS = {
    "_split": ["2, {d}", "2, dim={d}"],
    "_unbind": ["{d}", "dim={d}"],
    "_along": ["{d}", "dim={d}"],
    "_reduce": ["{d}", "dim={d}, keepdim=True"],
    "_squeeze": ["{d}", "dim=({d},)"],
    "_unflatten": ["{d}, (2, -1)"],
    "_cat": ["{d}", "dim={d}"],
}
_SEVERAL_AXES = {"sum", "mean", "amax", "amin", "logsumexp", "nansum", "nanmean"}
_MOVES_OR_TAKES_NO_AXIS = {
    "_permute", "_transpose", "_movedim", "_unsqueeze", "_flatten", "_size", "_dim", "_cast",
    "_linear", "_layer_norm", "_embedding", "_conv", "_pool", "_pad",
}  # fmt: skip


def _reject(code: str, match: str, init: str = "", traced: bool = True) -> None:
    body = make_body(code, init)
    body(torch.randn(2, 4, 10, dtype=torch.float64))  # `h` is (2, 4, 8)
    with pytest.raises(ValueError) as info:
        analyze(body, traced=traced)
    # Without the quoted source line.
    info.match(rf"\A(?:(?!\n  at )[\s\S])*(?:{match})")


def _axis_cases() -> list[tuple[str, str]]:
    cases = []
    tables: list[tuple[Any, Any]] = [*_analysis._FUNCTIONS.items(), *_analysis._METHODS.items()]
    for target, handler in tables:
        kind = handler.__name__
        if kind in _MOVES_OR_TAKES_NO_AXIS or target is torch.stack:
            continue
        if isinstance(target, str):
            name, call = target, f"h.{target}("
        else:
            module = "F" if getattr(F, target.__name__, None) is target else "torch"
            name = target.__name__
            call = f"{module}.{name}({'[h, h]' if kind == '_cat' else 'h'}, "
        templates = _AXIS_ARGUMENTS[kind]
        if name == "normalize":
            templates = ["2.0, {d}", "dim={d}"]
        if name in _SEVERAL_AXES:
            templates = [*templates, "(1, {d})", "dim=({d}, 1), keepdim=True"]
        for template in templates:
            cases += [(f"{call}{template.format(d=d)})", _BATCH) for d in (0, -3)]
            cases += [(f"{call}{template.format(d=d)})", _SPATIAL) for d in (2, -1)]
    return cases


@pytest.mark.parametrize(("code", "match"), _axis_cases())
def test_operation_along_a_wrong_axis(code: str, match: str) -> None:
    _reject(f"h = {code}", match)


@pytest.mark.parametrize(
    ("code", "match"),
    [
        # The default axis.
        ("torch.cat([h, h])", _BATCH),
        ("h.split(1)[0]", _BATCH),
        ("h.chunk(2)[0]", _BATCH),
        ("torch.tensor_split(h, 2)[0]", _BATCH),
        ("h.unbind()[0]", _BATCH),
        ("torch.unbind(h)[0]", _BATCH),
        ("F.glu(h)", _SPATIAL),
        ("h.flatten()", _BATCH),
        ("h.flatten(1)", _SPATIAL),
        ("h.flatten(0, 1)", _BATCH),
        ("h.sum()", "all axes"),
        ("F.normalize(h.mT)", _SPATIAL),
        # The last axes.
        ("h @ self.square", _SPATIAL),
        ("h @ self.square[0]", _SPATIAL),
        ("torch.matmul(h, self.square)", _SPATIAL),
        ("F.linear(h, self.square)", _SPATIAL),
        ("F.layer_norm(h, (8,))", _SPATIAL),
        ("F.layer_norm(h, (4, 8))", _SPATIAL),
        ("F.layer_norm(h.mT, (8, 4))", _SPATIAL),
        ("F.rms_norm(h.mT, (8, 4))", _SPATIAL),
        # Layouts that the layers do not expect.
        ("F.conv1d(h.mT, self.wide)", "expects input of shape"),
        ("F.max_pool1d(h.mT, 2)", "expects input of shape"),
        ("F.avg_pool1d(h.mT, 2)", "expects input of shape"),
        ("F.pad(h.mT, (1, 1))", "expects input of shape"),
        # Values that differ between positions or samples.
        ("h + self.square[:1]", _SPATIAL),
        ("h * self.square[:4]", _SPATIAL),
        ("h.mT * self.square[:, :4]", _SPATIAL),
        ("h + torch.arange(2).view(2, 1, 1)", _BATCH),
        ("torch.where(self.square[:4] > 0, h, 0.0)", _SPATIAL),
        ("(h.mT.unsqueeze(2) @ self.stack).squeeze(2)", _SPATIAL),
        ("(h.mT @ self.two)", _BATCH),
    ],
)  # fmt: skip
def test_mixing_positions_or_samples(code: str, match: str) -> None:
    init = """
self.square = nn.Parameter(torch.randn(8, 8, dtype=torch.float64))
self.wide = nn.Parameter(torch.randn(4, 8, 3, dtype=torch.float64))
self.stack = nn.Parameter(torch.randn(8, 4, 4, dtype=torch.float64))
self.two = nn.Parameter(torch.randn(2, 4, 4, dtype=torch.float64))
"""
    _reject(f"h = {code}", match, init)


@pytest.mark.parametrize(
    ("layer", "code", "match"),
    [
        ("nn.Linear(8, 8)", "self.m(h)", _SPATIAL),
        ("nn.LayerNorm(8)", "self.m(h)", _SPATIAL),
        ("nn.LayerNorm((4, 8))", "self.m(h)", _SPATIAL),
        ("nn.LayerNorm((8, 4))", "self.m(h.mT)", _SPATIAL),
        ("nn.RMSNorm(8)", "self.m(h)", _SPATIAL),
        ("nn.PReLU(8)", "self.m(h.mT)", _SPATIAL),
        ("nn.BatchNorm1d(8)", "self.m(h.mT)", _SPATIAL),
        ("nn.Softmax(0)", "self.m(h)", _BATCH),
        ("nn.LogSoftmax(-1)", "self.m(h)", _SPATIAL),
        ("nn.Softmin(2)", "self.m(h)", _SPATIAL),
        ("nn.GLU()", "self.m(h)", _SPATIAL),
        ("nn.GLU(0)", "self.m(h)", _BATCH),
        ("nn.Flatten()", "self.m(h)", _SPATIAL),
        ("nn.Flatten(0, 1)", "self.m(h)", _BATCH),
        ("nn.Unflatten(2, (2, 4))", "self.m(h)", _SPATIAL),
        ("nn.Conv1d(8, 4, 3)", "self.m(h.mT)", "expects input of shape"),
        ("nn.MaxPool1d(2)", "self.m(h.mT)", "expects input of shape"),
        ("nn.AvgPool1d(2)", "self.m(h.mT)", "expects input of shape"),
        ("nn.ConstantPad1d(1, 0.0)", "self.m(h.mT)", "expects input of shape"),
        ("Local()", "self.m(h.mT)", "expects input of shape"),
    ],
)
def test_layer_along_a_wrong_axis(layer: str, code: str, match: str) -> None:
    _reject(f"h = {code}", match, init=f"{_LOCAL}\nself.m = {layer}.double().eval()")


_LOCAL = """
import cmpool
@cmpool.local(receptive_field=1)
class Local(nn.Module):
    def forward(self, x):
        return x
"""


@pytest.mark.parametrize(
    "index",
    [
        "..., 0", "..., -1", "..., ::2", "..., 1:5", "..., :5", "..., :0", "..., -5:",
        "..., -5:-1", "..., 1:-1:2", "..., [0, 1]", "..., torch.tensor([0, 1])",
        "..., torch.arange(8) > 2", ":, 0, 0", "None, ..., 1:5",
    ],
)  # fmt: skip
def test_index_on_a_spatial_axis(index: str) -> None:
    _reject(f"h = h[{index}]", "spatial axis 0")


@pytest.mark.parametrize("index", ["0", ":1", "1:", "::2", "[0, 1]", "0, ...", "[1], :, 1:-1"])
def test_index_on_the_batch_axis(index: str) -> None:
    _reject(f"h = h[{index}]", _BATCH)


@pytest.mark.parametrize(
    "index",
    [":, torch.tensor([True, False, True, True])", ":, [0, 1], None, [0]", ":, True", ":, [[0]]"],
)
def test_index_that_moves_or_picks_axes(index: str) -> None:
    _reject(f"h = h[{index}]", "index|spatial axis")


@pytest.mark.parametrize("dim", ["2d", "3d"])
@pytest.mark.parametrize(
    "layer",
    [
        "nn.Conv{d}(4, 4, 1)", "nn.MaxPool{d}(1)", "nn.AvgPool{d}(1)", "nn.ConstantPad{d}(0, 0.0)",
    ],
)  # fmt: skip
def test_layers_of_other_dims(layer: str, dim: str) -> None:
    """The first layer sets the number of spatial dims."""
    body = nn.Sequential(nn.Conv1d(4, 4, 3), eval(layer.format(d=dim), {"nn": nn}))
    with pytest.raises(ValueError, match=r"spatial dims|expects input of shape"):
        analyze(body, traced=True)


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize(
    "call", ["self.m(h)", "F.relu(h, inplace=True)", "h.relu_()", "F.relu_(h)"]
)
def test_in_place_with_another_view(call: str, traced: bool) -> None:
    code = f"v = h.transpose(1, 2)\nh = {call}\nh = h + v.transpose(1, 2)"
    match = "another view of the same memory"
    if call == "F.relu_(h)":
        match += "|not on the static-analysis allowlist"
    _reject(code, match, init="self.m = nn.ReLU(inplace=True)", traced=traced)


def test_local_needs_a_module_class() -> None:
    for wrong in (3, int, nn.ReLU()):
        with pytest.raises(TypeError, match=r"decorates nn\.Module subclasses"):
            cmpool.local(receptive_field=1)(wrong)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize(
    "view",
    [
        "nn.Identity()", "nn.Flatten(1, 1)", "nn.Unflatten(1, (2, 2))", "nn.Dropout(0.5).eval()",
        "torch.detach(h)", "h.contiguous()", "h.to(h.dtype)", "h.mT",
        "h.transpose(1, 2)", "h.flatten(1, 1)", "h.unsqueeze(1)",
        "torch.transpose(h, 1, 2)", "torch.flatten(h, 1, 1)", "torch.unsqueeze(h, 1)",
          "h[:, 0]",
    ],
)  # fmt: skip
def test_in_place_on_a_view(view: str, traced: bool) -> None:
    """Changing the view changes `h`."""
    call = "self.m(h)" if view.startswith("nn.") else view
    init = f"self.m = {view}" if view.startswith("nn.") else ""
    code = f"v = {call}\nv += 1\nh = h * 2"
    _reject(code, "another view of the same memory", init=init, traced=traced)


@pytest.mark.parametrize(
    "layer",
    [
        "nn.Conv1d(4, 4, 3, padding=1)", "nn.Conv1d(4, 4, 3, padding='same')",
        "nn.MaxPool1d(3, 1, padding=1)", "nn.MaxPool1d(2, ceil_mode=True)",
        "nn.AvgPool1d(3, 1, padding=1)", "nn.AvgPool1d(2, ceil_mode=True)",
        "nn.ConstantPad1d(1, 0.0)", "nn.ReflectionPad1d(1)", "nn.CircularPad1d(1)",
    ],
)  # fmt: skip
def test_padding_that_cmpool_cannot_see(layer: str) -> None:
    """Inside a declared module, and in a body that only strict=False would accept."""

    @cmpool.local(receptive_field=3)
    class Declared(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inner = eval(layer, {"nn": nn})

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.inner(x)

    with pytest.raises(ValueError, match="pads inside"):
        analyze(Declared(), ndim=1, traced=True)

    class Unknown(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inner = eval(layer, {"nn": nn})

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.inner(x if x.sum() > 0 else -x)

    with pytest.raises(ValueError, match="pads, but static analysis cannot follow"):
        analyze(Unknown(), geometry=cmpool.Geometry(3), strict=False)


@pytest.mark.parametrize("everywhere", [False, True])
@pytest.mark.parametrize("kind", ["forward", "forward_pre", "full_backward", "full_backward_pre"])
def test_hooks_that_the_traced_graph_would_skip(kind: str, everywhere: bool) -> None:
    body = make_body("h = h * 2")
    pool = cmpool.MaxPool(body, traced=True)
    x = torch.randn(2, 4, 10, dtype=torch.float64)
    pool(x)
    if everywhere:
        register = getattr(nn.modules.module, f"register_module_{kind}_hook")
    else:
        register = getattr(body, f"register_{kind}_hook")
    handle = register(lambda *_: None)
    try:
        with pytest.raises(ValueError, match="these hooks would not run"):
            pool(x)
    finally:
        handle.remove()
    pool(x)


def test_forward_that_fills_a_dict() -> None:
    """Only while tracing, so the traced graph would leave it as it is."""
    init = "self.seen = {}"
    code = "self.seen['last'] = len(self.seen) + 1000 * id(h)\nh = h * 2"
    with pytest.raises(ValueError, match="changes its attribute 'seen'"):
        analyze(make_body(code, init), traced=True)


def test_channel_dropout_for_other_dims() -> None:
    body = make_body("h = self.m(h)", "self.m = nn.Dropout2d(0.5)")
    pool = cmpool.MaxPool(body, traced=True)
    with pytest.raises(ValueError, match="is for 2 spatial dims, but the body works on 1"):
        pool(torch.randn(2, 4, 10, dtype=torch.float64))


@pytest.mark.parametrize("length", [0, -3])
def test_lengths_below_one(length: int) -> None:
    """Also with a pad_value, which would otherwise make up a whole sample."""
    body = make_body("h = h * 2")
    x = torch.randn(2, 4, 10, dtype=torch.float64)
    for pool in (cmpool.MaxPool(body, pad_value=0.0), cmpool.Reduce(body, pad_value=0.0)):
        with pytest.raises(ValueError, match="lengths"):
            pool(x, lengths=torch.tensor([10, length]))


@pytest.mark.parametrize(
    "arguments",
    [
        {"receptive_field": ()}, {"receptive_field": 0}, {"receptive_field": 3, "stride": 0},
        {"receptive_field": (3, 3), "padding": (1, 1, 1)},
        {"receptive_field": 3, "padding": ((1, 1, 1),)},
        {"receptive_field": 3, "min_size": 2},
    ],
)  # fmt: skip
def test_invalid_geometry(arguments: dict[str, Any]) -> None:
    with pytest.raises((TypeError, ValueError)):
        cmpool.Geometry(**arguments)


def test_forward_that_replaces_a_number_in_a_list() -> None:
    """Python may give the new number the address of the old one."""
    code = "self.seen[0] = self.seen[0] + 1.5\nh = h * 2"
    with pytest.raises(ValueError, match="changes its attribute 'seen'"):
        analyze(make_body(code, "self.seen = [1000.5]"), traced=True)


@pytest.mark.parametrize("wrong", ["y[:1]", "y[0]", "y.unsqueeze(-1)", "y[..., 1:]"])
def test_local_module_with_a_wrong_shape(wrong: str) -> None:
    @cmpool.local(receptive_field=1)
    class Declared(nn.Module):
        def forward(self, y: torch.Tensor) -> torch.Tensor:
            return eval(wrong, {"y": y})

    x = torch.randn(3, 4, 10)
    for pool in (
        cmpool.MaxPool(Declared(), geometry=cmpool.Geometry(1), tile_size=5),
        cmpool.Reduce(Declared(), geometry=cmpool.Geometry(1), tile_size=5),
    ):
        with pytest.raises(ValueError, match="body mapped an input of shape"):
            pool(x)


@pytest.mark.parametrize("tile_size", [0, -4, (4, 4)])
def test_invalid_tile_size(tile_size: Any) -> None:
    body = make_body("h = h * 2")
    with pytest.raises(ValueError, match="tile_size"):
        cmpool.MaxPool(body, tile_size=tile_size)(torch.randn(2, 4, 10, dtype=torch.float64))


def test_geometry_functions_check_their_arguments() -> None:
    one, two = cmpool.Geometry(3, 1), cmpool.Geometry(3, 2)
    # The last pair differs in nothing but the stride.
    padded, sparse = cmpool.Geometry(1, 1, 1), cmpool.Geometry(1, 3)
    for a, b in ((one, two), (one, cmpool.Geometry((3, 3))), (padded, sparse)):
        with pytest.raises(ValueError):
            _geometry.merge_branches(a, b)
    for kernel, dilation in ((0, 1), (3, 0), (-1, 1)):
        with pytest.raises(ValueError, match="kernel_size and dilation"):
            cmpool.Geometry.conv(kernel, dilation=dilation)
    for left, right in ((-1, 2), (2, -1)):
        with pytest.raises(ValueError, match="Crop amounts"):
            _geometry.crop((left,), (right,))
