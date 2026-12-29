"""Tests for static analysis of bodies."""

from __future__ import annotations

import copy
import gc
import itertools
import operator
import pickle
import re
import warnings
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch import Tensor
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import prune

import cmpool
import cmpool.functional
from cmpool import Geometry
from cmpool import MaxPool
from cmpool._analysis import analyze
from cmpool._analysis import refresh
from cmpool._geometry import compose
from cmpool._geometry import crop
from cmpool._geometry import identity
from cmpool._geometry import input_extent
from cmpool._geometry import input_slice
from cmpool._reference import reference_max_pool

################################################################################
# Geometry inference
################################################################################

_CONV = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}
_MAX = {1: nn.MaxPool1d, 2: nn.MaxPool2d, 3: nn.MaxPool3d}
_AVG = {1: nn.AvgPool1d, 2: nn.AvgPool2d, 3: nn.AvgPool3d}


class _Crop(nn.Module):
    def __init__(self, left: int, right: int) -> None:
        super().__init__()
        self.left = left
        self.right = right

    def forward(self, x: Tensor) -> Tensor:
        stop = -self.right if self.right else None
        return x[..., self.left : stop]


# Each layer: (kind, kernel, stride, dilation). Crops use kernel as left and stride as right.
_layer = st.tuples(
    st.sampled_from(["conv", "max", "avg", "crop", "act"]),
    st.integers(1, 4),
    st.integers(1, 3),
    st.integers(1, 2),
)


def _stack(layers: list[tuple[str, int, int, int]], ndim: int) -> tuple[nn.Module, Geometry]:
    modules: list[nn.Module] = [_CONV[ndim](2, 3, 1)]
    geometries = [identity(ndim)]
    for kind, k, s, d in layers:
        if kind == "conv":
            modules.append(_CONV[ndim](3, 3, k, stride=s, dilation=d))
            geometries.append(Geometry.conv(k, s, d, ndim=ndim))
        elif kind == "max":
            modules.append(_MAX[ndim](k, stride=s, dilation=d))
            geometries.append(Geometry.conv(k, s, d, ndim=ndim))
        elif kind == "avg":
            modules.append(_AVG[ndim](k, stride=s))
            geometries.append(Geometry.conv(k, s, ndim=ndim))
        elif kind == "crop":
            # Crops the last spatial dim only.
            modules.append(_Crop(k, s))
            left = (0,) * (ndim - 1) + (k,)
            right = (0,) * (ndim - 1) + (s,)
            geometries.append(crop(left, right))
        else:
            modules.append(nn.GELU())
    return nn.Sequential(*modules), Geometry.chain(geometries)


@given(
    layers=st.lists(_layer, max_size=5),
    ndim=st.sampled_from([1, 2, 3]),
    extra=st.integers(0, 20),
)
def test_inferred_geometry_composes_layers_and_predicts_output_sizes(layers, ndim, extra) -> None:
    if ndim == 3:
        layers, extra = layers[:3], extra % 4  # keep the 3D input small
    body, expected = _stack(layers, ndim)
    geometry = analyze(body).geometry
    assert geometry == expected
    size = tuple(r + extra for r in geometry.receptive_field)
    out = body(torch.randn(1, 2, *size))
    assert tuple(out.shape[2:]) == geometry.num_outputs(size)


################################################################################
# Accepted bodies
################################################################################


class _Gated(nn.Module):
    """
    Byte embedding, strided conv, gated by the second half of the channels.
    """

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(256, 8)
        self.conv = nn.Conv1d(8, 6, 4, stride=4)

    def forward(self, x: Tensor) -> Tensor:
        h = self.embed(x.squeeze(1).long()).mT  # (B, E, N)
        a, b = self.conv(h).chunk(2, dim=1)
        return a * torch.sigmoid(b)


class _Residual(nn.Module):
    """
    Unpadded residual block: the skip branch is cropped to the conv branch.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(3, 3, 3)
        self.conv2 = nn.Conv1d(3, 3, 3)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv2(F.relu(self.conv1(x))) + x[..., 2:-2]


class _ChannelsLast(nn.Module):
    """
    LayerNorm and Linear over channels in a channels-last view.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(3, 4, 3, stride=2)
        self.norm = nn.LayerNorm(4)
        self.linear = nn.Linear(4, 5)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv(x).permute(0, 2, 1)
        return self.linear(self.norm(h)).transpose(1, 2).softmax(dim=1)


class _Functional(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(3, 3, 5))
        self.scale = nn.Parameter(torch.ones(3, 1))

    def forward(self, x: Tensor) -> Tensor:
        h = F.conv1d(x, self.weight, stride=2, dilation=2)  # R 9, S 2
        return F.max_pool1d(h, 3) * self.scale  # R 13, S 6


class _Concat(nn.Module):
    """
    Two branches with the same geometry, joined along channels.
    """

    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Conv1d(3, 2, 3)
        self.b = nn.Sequential(nn.Conv1d(3, 2, 2), nn.Conv1d(2, 2, 2))

    def forward(self, x: Tensor) -> Tensor:
        h = torch.cat([self.a(x), self.b(x)], dim=1)
        return h.unflatten(1, (2, 2)).amax(dim=2)


class _Crop2d(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, stride=(1, 2))
        self.norm = nn.BatchNorm2d(4)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(self.conv(x))[:, :, 1:, :-1].relu()  # R (3 + 1, 3 + 2), S (1, 2)


@cmpool.local(receptive_field=7, stride=2)
class _Opaque(nn.Module):
    """
    Untraceable (control flow on the input size), but declared.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(3, 3, 7, stride=2)
        self.drop = nn.Dropout(0.1)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] > 100:
            return self.drop(self.conv(x))
        return self.conv(x)


class _Layouts(nn.Module):
    """
    Channels moved last and back, functional layer_norm and linear, stack,
    flatten, unsqueeze, None-indexing and both forms of permute.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(3, 4, 3, stride=2)
        self.weight = nn.Parameter(torch.randn(5, 4))
        self.bias = nn.Parameter(torch.randn(5))

    def forward(self, x: Tensor) -> Tensor:
        h = torch.movedim(self.conv(x), 1, -1)  # (B, N, 4)
        h = F.linear(F.layer_norm(h, (4,)), self.weight, self.bias).movedim(-1, 1)  # (B, 5, N)
        s = torch.stack([h, h.mT.mT.tanh()], dim=2).flatten(1, 2)  # (B, 10, N)
        u = s.unsqueeze(2).permute(dims=(0, 1, 3, 2)).permute([0, 1, 3, 2])  # (B, 10, 1, N)
        return u[:, :, 0] + s[:, None].sum(dim=1)


class _Parts(nn.Module):
    """
    Unflatten and unbind channels, elementwise max of two parts, keepdim
    reduce, and a part of a chunk.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(3, 6, 2)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv(x).unflatten(1, (2, 3))  # (B, 2, 3, N)
        a, b = h.unbind(1)
        m = h.amax(dim=1, keepdim=True).squeeze(1)  # (B, 3, N)
        part = h.chunk(3, dim=2)[0][:, :, 0]  # (B, 2, N)
        return torch.cat([torch.max(a, b), m, part], dim=1)


class _Sizes(nn.Module):
    """
    Reads channel sizes, dims, dtype and device; builds constants in forward.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(3, 4, 3)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv(x)
        scale = torch.arange(h.shape[1], dtype=h.dtype, device=h.device).view(1, h.size(1), 1)
        total = h.flatten(1, h.dim() - 2).sum(dim=h.ndim - 2, keepdim=True)
        return h * scale + total * torch.ones(1, 1, 1) * 2 + h.size()[1]


class _FromSizes(nn.Module):
    """
    Constants with one value per channel, made from the number of channels.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(3, 6, 3)
        self.scale = nn.Parameter(torch.randn(6))
        self.table = nn.Parameter(torch.randn(2, 3))

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv(x)
        C = h.shape[1]
        h = h * self.scale.view(1, C, 1) + self.table.reshape(C, 1)
        h = h + torch.arange(C)[None, :, None] / C
        h = torch.where(torch.arange(C).view(-1, 1) < C // 2, h, -h)
        return (h.mT + torch.linspace(0, 1, C)).mT * C**0.5


class _Embed(nn.Module):
    """
    Functional embedding of tokens picked from the channel axis.
    """

    def __init__(self) -> None:
        super().__init__()
        self.table = nn.Parameter(torch.randn(256, 4))
        self.conv = nn.Conv1d(4, 4, 2, stride=2)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.embedding(x[:, 0].long(), self.table).transpose(1, 2))


class _Misc(nn.Module):
    """
    Channel modules (PReLU per channel, GLU, Flatten, Unflatten), functional
    avg pool, max with dim, matmul with a vector, casts, .data, and constants
    computed from buffers by methods and modules.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(3, 4, 3, padding="valid")
        self.prelu = nn.PReLU(4)
        self.glu = nn.GLU(dim=1)
        self.unflatten = nn.Unflatten(1, (2, 1))
        self.flatten = nn.Flatten(1, 2)
        self.linear = nn.Linear(2, 2)
        self.vec: Tensor
        self.register_buffer("vec", torch.randn(2))

    def forward(self, x: Tensor) -> Tensor:
        h = F.avg_pool1d(self.glu(self.prelu(self.conv(x))), 2, 1)  # (B, 2, N)
        v, _ = torch.max(h, dim=1, keepdim=True)
        h = self.flatten(self.unflatten(h)).unflatten(1, (2,))
        w = (h.mT @ self.vec).unsqueeze(1)  # (B, 1, N)
        bias = self.linear(self.vec).sum() + self.vec.mean()
        return torch.clone(h.data) * w + v + bias


class _Shuffle(nn.Module):
    """
    Channel shuffles: joining all parts of a split, and an index list.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(3, 4, 3)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv(x)
        h = torch.cat(h.chunk(2, dim=1)[::-1], dim=1) + torch.stack(h.unbind(1), dim=1)
        return h[:, [2, 0, 1]] * h[:, torch.tensor([0, 1, 3])]


class _InPlace(nn.Module):
    """
    In-place ops on the input, on a value used again by the same name, and on
    a view whose base is not used again.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(3, 4, 3)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        x *= 2
        h = self.conv(self.act(x))
        self.act(h)
        h.add_(1)
        h += x[..., 1:-1].sum(dim=1, keepdim=True)
        return h[:, 1:].tanh_()


# (body, geometry, input channels, token input)
_VALID = [
    (_Gated(), Geometry(4, 4), 1, True),
    (_Residual(), Geometry(5), 3, False),
    (_ChannelsLast(), Geometry(3, 2), 3, False),
    (_Functional(), Geometry(13, 6), 3, False),
    (_Concat(), Geometry(3), 3, False),
    (_Crop2d(), Geometry((4, 5), (1, 2)), 3, False),
    (nn.Sequential(nn.Conv1d(3, 3, 3), _Opaque(), nn.ReLU()), Geometry(9, 2), 3, False),
    (nn.Conv1d(3, 3, 1), Geometry(1), 3, False),
    (_Layouts(), Geometry(3, 2), 3, False),
    (_Parts(), Geometry(2), 3, False),
    (_Sizes(), Geometry(3), 3, False),
    (_FromSizes(), Geometry(3), 3, False),
    (_Embed(), Geometry(2, 2), 1, True),
    (_Misc(), Geometry(4), 3, False),
    (_Shuffle(), Geometry(3), 3, False),
    (_InPlace(), Geometry(3), 3, False),
]


_IDS = [type(case[0]).__name__ for case in _VALID]


@pytest.mark.parametrize(("body", "geometry", "channels", "tokens"), _VALID, ids=_IDS)
def test_valid_body_is_accepted_with_its_geometry(body, geometry, channels, tokens) -> None:
    assert analyze(body).geometry == geometry


@pytest.mark.parametrize(("body", "geometry", "channels", "tokens"), _VALID, ids=_IDS)
def test_valid_body_pooled_in_tiles_matches_reference(body, geometry, channels, tokens) -> None:
    """Acceptance must be right: a wrong geometry would make tiles disagree with the whole."""
    body = body.double().eval()
    torch.manual_seed(0)
    size = tuple(
        r + 3 * s + 5 for r, s in zip(geometry.receptive_field, geometry.stride, strict=True)
    )
    if tokens:
        x = torch.randint(0, 256, (2, channels, *size)).double()
    else:
        x = torch.randn(2, channels, *size, dtype=torch.float64)
    short = tuple(r + s for r, s in zip(geometry.receptive_field, geometry.stride, strict=True))
    lengths = torch.tensor([size, short])
    modes: list[dict[str, Any]] = [{}, {"k": 2}, {"output_size": (2,) * geometry.ndim}]
    for mode in modes:
        values = cmpool.functional.max_pool(body, x, lengths=lengths, tile_size=2, **mode)
        expected, _ = reference_max_pool(body, x, lengths=lengths, geometry=geometry, **mode)
        torch.testing.assert_close(values, expected, rtol=0, atol=1e-12)


def test_mode_sensitive_modules_are_recorded_with_paths() -> None:
    body = nn.Sequential(nn.Conv1d(3, 3, 3), nn.BatchNorm1d(3), _Opaque(), nn.Dropout(0.5))
    analysis = analyze(body)
    assert sorted(path for path, _ in analysis.mode_sensitive) == ["body.1", "body.2.drop"]
    assert [d.path for d in analysis.dropouts] == ["body.3"]


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("op", [operator.iadd, operator.isub, operator.imul, operator.itruediv])
def test_in_place_operator_on_a_view_attribute_is_seen(op, traced: bool) -> None:
    """`x.mT` is a view, so `+=` on it changes x."""

    def through_input(self, x: Tensor) -> Tensor:
        view = x.mT
        op(view, 3.0)  # view += 3.0
        return torch.tanh(x)

    def through_view(self, x: Tensor) -> Tensor:
        return torch.tanh(op(x.mT, 3.0).mT)

    x = torch.randn(2, 4, 12, dtype=torch.float64)
    options: dict[str, Any] = {"geometry": Geometry(1), "traced": traced, "tile_size": 4}
    with pytest.raises(ValueError, match="modifies a tensor in place, and another view"):
        cmpool.functional.max_pool(_module(through_input), x, **options)
    body = _module(through_view)
    values = cmpool.functional.max_pool(body, x, **options)
    torch.testing.assert_close(values, body(x.clone()).amax(dim=2))


@pytest.mark.parametrize("traced", [False, True])
def test_in_place_layer_with_another_view_is_seen(traced: bool) -> None:
    def forward(self, x: Tensor) -> Tensor:
        h = self.c(x)
        view = h.transpose(1, 2)
        return self.act(h) + view.transpose(1, 2)

    body = _module(forward, c=nn.Conv1d(3, 3, 3), act=nn.ReLU(inplace=True))
    with pytest.raises(ValueError, match="modifies a tensor in place, and another view"):
        analyze(body, traced=traced)


@pytest.mark.parametrize("pad", [(1, 2), (0, 1)])
def test_pad_of_the_last_dim_only(pad: tuple[int, int]) -> None:
    """`F.pad` takes the last dim first and leaves out the rest."""
    torch.manual_seed(0)
    body = _module(
        lambda s, x: s.d(F.pad(s.c(x), pad)), c=nn.Conv2d(2, 4, 3), d=nn.Conv2d(4, 3, 2)
    ).double()
    assert analyze(body, traced=True).geometry == Geometry((4, 4), 1, ((0, 0), pad), (4, 3))
    x = torch.randn(2, 2, 23, 21, dtype=torch.float64)
    lengths = torch.tensor([[23, 21], [14, 11]])
    assert cmpool.verify(cmpool.MaxPool(body, traced=True, tile_size=9), x, lengths=lengths).ok


def test_in_place_op_updates_every_name_of_its_target() -> None:
    """`h` below reads 5 inputs after the add, not 1."""

    def method(self, x: Tensor) -> Tensor:
        h = self.a(x)
        h.add_(self.b(x))
        return h

    def operator(self, x: Tensor) -> Tensor:
        h = result = self.a(x)
        result += self.b(x)
        return h

    for forward in (method, operator):
        body = _module(forward, a=nn.Conv1d(2, 3, 1), b=nn.Conv1d(2, 3, 5, padding=2))
        assert analyze(body, traced=True).geometry == Geometry(5, 1, 2)


def test_unused_mode_sensitive_modules_are_not_recorded() -> None:
    class Body(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv1d(3, 3, 3)
            self.unused = nn.BatchNorm1d(3)

        def forward(self, x: Tensor) -> Tensor:
            return self.conv(x)

    assert analyze(Body()).mode_sensitive == ()


################################################################################
# Rejected bodies
################################################################################


def _module(forward, **modules: nn.Module | nn.Parameter) -> nn.Module:
    """
    A body whose forward is `forward(self, x)`, with the given submodules and
    parameters.
    """
    body_type = type("Body", (nn.Module,), {"forward": forward})
    body = body_type()
    for name, value in modules.items():
        setattr(body, name, value)
    return body


_conv = nn.Conv1d(3, 3, 3)


def _write_to_view(self, x: Tensor) -> Tensor:
    h = self.c(x)
    part = h[..., :-1]
    part *= 2
    return h


@pytest.mark.parametrize(
    ("body", "match"),
    [
        (nn.Sequential(_conv, nn.GroupNorm(1, 3)), r"body\.1 \(GroupNorm\) normalizes across"),
        (nn.Sequential(_conv, nn.InstanceNorm1d(3)), r"InstanceNorm1d\) normalizes"),
        (nn.Sequential(_conv, nn.AdaptiveMaxPool1d(1)), "mixes information across"),
        (nn.Sequential(_conv, nn.LSTM(3, 3)), "mixes information across"),
        (nn.Conv1d(3, 3, 3, padding=1), r"body \(Conv1d\) pads its input\. .*traced=True"),
        (nn.Conv1d(3, 3, 3, padding="same"), "need traced=True"),
        (nn.Sequential(_conv, nn.MaxPool1d(2, ceil_mode=True)), "need traced=True"),
        (_module(lambda s, x: F.pad(s.c(x), (1, 1)), c=_conv), r"F\.pad\) pads its input"),
        # The dim of these is 0 by default, the batch.
        (_module(lambda s, x: s.c(x).split(2)[0], c=_conv), "batch"),
        (_module(lambda s, x: torch.split(s.c(x), 2)[0], c=_conv), "batch"),
        (_module(lambda s, x: s.c(x).chunk(2)[0], c=_conv), "batch"),
        (_module(lambda s, x: s.c(x)[:, :, 0], c=_conv), "index|slic"),
        (nn.Sequential(_conv, nn.ConvTranspose1d(3, 3, 2)), "resamples its input"),
        (nn.Sequential(_conv, nn.Upsample(scale_factor=2)), "resamples its input"),
        (nn.Sequential(_conv, nn.ReflectionPad1d(1)), r"copying values .* not support yet"),
        (nn.Sequential(_conv, nn.ReplicationPad1d(1)), "copying values"),
        (nn.Sequential(_conv, nn.CircularPad1d(1)), "not local"),
        (nn.Conv1d(3, 3, 3, padding=1, padding_mode="reflect"), "copying values"),
        (nn.Conv1d(3, 3, 3, padding=1, padding_mode="circular"), "pads circularly"),
        (_module(lambda s, x: F.pad(s.c(x), (1, 1), mode="reflect"), c=_conv), "copying"),
        (_module(lambda s, x: F.pad(s.c(x), (-1, 1)), c=_conv), "negative padding"),
        (_module(lambda s, x: F.pad(s.c(x), (1, 1, 1, 1)), c=_conv), "more than the spatial"),
        (nn.Sequential(_conv, nn.BatchNorm1d(3, track_running_stats=False)), "batch statis"),
        (_module(lambda s, x: F.dropout(s.c(x), 0.1), c=_conv), "functional dropout"),
        (_module(lambda s, x: s.c(x) + torch.randn_like(x[..., 2:]), c=_conv), "random"),
        (
            _module(lambda s, x: s.c(x) + s.p, c=_conv, p=nn.Parameter(torch.zeros(3, 50))),
            "varies along the spatial 0 axis",
        ),
        (
            _module(lambda s, x: s.c(x) + torch.arange(x.shape[-1] - 2), c=_conv),
            "spatial size",
        ),
        (_module(lambda s, x: s.c(x)[..., : x.shape[-1] // 2], c=_conv), "spatial size"),
        (_module(lambda s, x: s.c(x)[..., ::2], c=_conv), r"Only constant crops"),
        (_module(lambda s, x: s.c(x)[..., 1:5], c=_conv), r"Only constant crops"),
        (_module(lambda s, x: s.c(x)[:1], c=_conv), "batch axis"),
        (
            _module(lambda s, x: s.c(x) - s.c(x).mean(dim=2, keepdim=True), c=_conv),
            "spatial axis",
        ),
        (_module(lambda s, x: s.c(x).max(), c=_conv), "all axes"),
        (_module(lambda s, x: s.c(x).view(1, 3, -1), c=_conv), "reshapes"),
        (_module(lambda s, x: s.c(x).squeeze(), c=_conv), "without a dim"),
        (_module(lambda s, x: s.c(x) + x[..., 1:-1][..., :-1], c=_conv), "different output grids"),
        (
            _module(lambda s, x: torch.cat([s.c(x), x[..., :-1]], dim=1), c=_conv),
            "different output grids",
        ),
        (_module(lambda s, x: torch.cat([s.c(x), s.c(x)], dim=2), c=_conv), "spatial axis"),
        (_module(lambda s, x: s.c(x).mT, c=_conv), "must return one tensor of shape"),
        (_module(lambda s, x: s.c(x.mT.mT.mT), c=_conv), "expects input of shape"),
        (_module(lambda s, x: s.c(x) if x.sum() > 0 else x, c=_conv), "could not trace"),
        (nn.Sequential(_conv, nn.PixelShuffle(1)), "not on the static-analysis allowlist"),
        (_module(lambda s, x: torch.fft.rfft(s.c(x)).real, c=_conv), "not on the static"),
        (nn.Sequential(_conv, nn.Conv2d(3, 3, 1)), "has 2 spatial dims, but the body"),
        (_module(lambda s, x: torch.where(s.c(x) > 0), c=_conv), "positions over the whole"),
        (_module(lambda s, x: s.m(s.c(x), x), c=_conv, m=nn.Identity()), "called with argu"),
        (nn.Sequential(_conv, nn.MaxPool1d(2, return_indices=True)), "returns indices"),
        (
            _module(lambda s, x: F.max_pool1d(s.c(x), 2, return_indices=True), c=_conv),
            r"max_pool1d_with_indices\) is not on the static-analysis allowlist",
        ),
        (nn.Sequential(_conv, nn.Softmax()), "has dim=None"),
        (_module(lambda s, x: s.c(x).softmax(dim=None), c=_conv), "has dim=None"),
        (nn.Sequential(_conv, nn.Softmax(dim=2)), "along a spatial axis"),
        (_module(lambda s, x: s.c(x).softmax(dim=0), c=_conv), "along the batch axis"),
        (_module(lambda s, x: s.c(x).flatten(1.5), c=_conv), "uses dim=1.5"),
        (_module(lambda s, x: s.c(x) + torch.zeros(1, 1, 1, 1), c=_conv), "more dims"),
        (_module(lambda s, x: s.c(x) + s.c(x).mT, c=_conv), "lines up axes that differ"),
        (
            _module(lambda s, x: s.c(x) * s.w[5], c=_conv, w=nn.Parameter(torch.ones(2))),
            "could not evaluate",
        ),
        (_module(lambda s, x: torch.cat([s.c(x), torch.zeros(1, 1, 1)], 1), c=_conv), "constant"),
        (
            _module(lambda s, x: s.c(x) + torch.arange(x.shape[1]), c=_conv),
            "made from its sizes that varies along",
        ),
        (
            _module(lambda s, x: s.c(x).mul(torch.ones((x.size(1), 1))[:, 0]), c=_conv),
            "varies along",
        ),
        (
            _module(lambda s, x: torch.where(torch.arange(x.shape[1]) > 1, s.c(x), 0.0), c=_conv),
            "varies along",
        ),
        (
            _module(
                lambda s, x: s.c(x) * s.w.view(x.shape[1]),
                c=_conv,
                w=nn.Parameter(torch.ones(1, 5)),
            ),
            "varies along",
        ),
        (_module(lambda s, x: s.c(x) * torch.ones(1, 1, 1, x.shape[1]), c=_conv), "more dims"),
        (_module(lambda s, x: torch.cat([s.c(x), s.c(x).mT], 1), c=_conv), "different layouts"),
        (_module(lambda s, x: s.c(x).permute(0, 0, 2), c=_conv), "invalid permutation"),
        (_module(lambda s, x: s.c(x) * s.c(x).itemsize, c=_conv), "reads the attribute"),
        (
            _module(lambda s, x: s.c(x) * s.w[x.shape[1]], c=_conv, w=nn.Parameter(torch.ones(5))),
            "indexes with a value derived",
        ),
        (_module(lambda s, x: s.c(x)[0, 0, 0, 0], c=_conv), "invalid index"),
        (_module(lambda s, x: s.c(x).mT @ s.c(x), c=_conv), "multiplies values derived"),
        (
            _module(
                lambda s, x: (s.c(x).mT @ s.w).mT, c=_conv, w=nn.Parameter(torch.ones(2, 3, 3))
            ),
            "different matrix at each position along the batch axis",
        ),
        (
            _module(lambda s, x: s.c(x).mT @ s.w, c=_conv, w=nn.Parameter(torch.ones(1, 1, 3, 3))),
            "more dims",
        ),
        (_module(lambda s, x: s.c(x) / x.shape[0], c=_conv), "batch size"),
        (_module(lambda s, x: s.c(x)[:, [True, False, True]], c=_conv), "indexes a channel axis"),
        (_module(lambda s, x: s.c(x)[:, [0], [1]], c=_conv), "indexes a channel axis"),
        (_module(lambda s, x: torch.add(s.c(x), 1, out=s.c(x)), c=_conv), r"\(out=\)"),
        (_module(_write_to_view, c=_conv), "another view of the same memory is used later"),
        (_module(lambda s, x: F.conv1d(s.c(x), s.c(x)), c=_conv), "weight derived"),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_invalid_body_is_rejected_with_reason(body, match) -> None:
    with pytest.raises(ValueError) as info:
        analyze(body)
    # Leave out the quoted source line: for the lambdas above it holds `match` itself.
    assert re.search(match, str(info.value).split("\n  at ")[0])


def test_error_points_at_the_source_line() -> None:
    def forward(self, x: Tensor) -> Tensor:
        return self.c(x) + x  # mismatched geometry

    with pytest.raises(ValueError, match=r"test_analysis\.py:\d+: return self\.c\(x\) \+ x"):
        analyze(_module(forward, c=_conv))


def test_ndim_without_spatial_layers_must_be_given() -> None:
    with pytest.raises(ValueError, match="how many spatial dims"):
        analyze(nn.ReLU())
    assert analyze(nn.ReLU(), ndim=2).geometry == identity(2)


def test_given_geometry_must_match() -> None:
    with pytest.raises(ValueError, match="does not match"):
        analyze(nn.Conv1d(3, 3, 3), geometry=Geometry(3, 2))
    assert analyze(nn.Conv1d(3, 3, 3), geometry=Geometry(3)).geometry == Geometry(3)


################################################################################
# Caching and declarations
################################################################################


def test_analysis_is_cached_per_body() -> None:
    calls = []

    def forward(self, x: Tensor) -> Tensor:
        calls.append(1)
        return self.c(x)

    body = _module(forward, c=_conv)
    first = analyze(body)
    assert analyze(body) is first
    assert analyze(body, ndim=1) is first
    assert len(calls) == 1


def test_declaration_does_not_apply_to_subclasses() -> None:
    class Sub(_Opaque):
        pass

    with pytest.raises(ValueError, match="could not trace"):
        analyze(Sub())


def test_local_rejects_non_modules() -> None:
    with pytest.raises(TypeError, match=r"nn\.Module subclasses"):
        cmpool.local(receptive_field=3)(object)  # ty: ignore[invalid-argument-type]


################################################################################
# Padded bodies (traced=True)
################################################################################

_PAD = {1: nn.ConstantPad1d, 2: nn.ConstantPad2d}


class _PaddedResidual(nn.Module):
    """ResNet basic block, plain or downsampling (strided conv plus 1x1 strided skip)."""

    def __init__(self, ndim: int, stride: int) -> None:
        super().__init__()
        self.a = _CONV[ndim](3, 3, 3, stride=stride, padding=1)
        self.b = _CONV[ndim](3, 3, 3, padding=1)
        self.skip = _CONV[ndim](3, 3, 1, stride=stride) if stride > 1 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return torch.relu(self.b(torch.relu(self.a(x))) + self.skip(x))


@st.composite
def _padded_layer(draw: st.DrawFn, ndim: int) -> nn.Module:
    kind = draw(st.sampled_from(["conv", "same", "max", "avg", "pad", "res"]))
    k, s, d = draw(st.integers(1, 4)), draw(st.integers(1, 3)), draw(st.integers(1, 2))
    p = draw(st.integers(0, k // 2))
    if kind == "conv":
        return _CONV[ndim](3, 3, k, stride=s, dilation=d, padding=draw(st.integers(0, 2)))
    if kind == "same":
        return _CONV[ndim](3, 3, k, dilation=d, padding="same")
    if kind == "max":
        return _MAX[ndim](k, s, p, dilation=d, ceil_mode=draw(st.booleans()))
    if kind == "avg":
        return _AVG[ndim](k, s, p, ceil_mode=draw(st.booleans()),
                          count_include_pad=draw(st.booleans()))  # fmt: skip
    if kind == "pad":
        sides = draw(st.lists(st.integers(0, 2), min_size=2 * ndim, max_size=2 * ndim))
        return _PAD[ndim](tuple(sides), draw(st.floats(-1, 1)))  # ty: ignore[invalid-argument-type]
    return _PaddedResidual(ndim, s)


@st.composite
def _padded_body(draw: st.DrawFn, ndim: int) -> nn.Module:
    layers = draw(st.lists(_padded_layer(ndim), min_size=1, max_size=4))
    return nn.Sequential(_CONV[ndim](2, 3, 1), *layers).double().eval()


def _junk(x: Tensor, size: tuple[int, ...]) -> Tensor:
    """x placed in a random tensor of `size` per spatial dim (cut if larger)."""
    out = torch.randn(*x.shape[:2], *size, dtype=x.dtype)
    common = tuple(slice(0, min(a, b)) for a, b in zip(x.shape[2:], size, strict=True))
    out[(slice(None), slice(None), *common)] = x[(slice(None), slice(None), *common)]
    return out


@pytest.mark.filterwarnings("ignore:Using padding='same' with even kernel")
@given(data=st.data(), ndim=st.sampled_from([1, 2]))
def test_masked_graph_matches_each_sample_on_slices(data: st.DataObject, ndim: int) -> None:
    """
    The traced graph with masks, on a ragged batch with junk past each sample's
    end (and past x), matches the body run per sample on its true extent: on the
    whole input and on stride-aligned slices (the tiles of the pool).
    """
    body = data.draw(_padded_body(ndim), label="body")
    try:
        analysis = analyze(body, traced=True)
    except ValueError as error:
        assert "invalid geometry" in str(error)  # e.g. dilated ceil_mode pools
        return
    g, graph = analysis.geometry, analysis.graph
    assert graph is not None
    span = 30 if ndim == 1 else 14
    size = tuple(data.draw(st.integers(m, m + span), label="size") for m in g.min_size)
    lengths = [
        tuple(data.draw(st.integers(m, n)) for m, n in zip(g.min_size, size, strict=True))
        for _ in range(3)
    ]
    x = torch.randn(3, 2, *size, dtype=torch.float64)
    expected = []
    for b, length in enumerate(lengths):
        y = body(x[(b, slice(None), *map(slice, length))][None])[0]
        assert tuple(y.shape[1:]) == g.num_outputs(length)
        expected.append(y)
    ends = torch.tensor(lengths)

    # If all samples end where x does, or later, the masks change nothing.
    full = torch.tensor([size] * 3)
    torch.testing.assert_close(graph(x), graph(x, full), rtol=0, atol=0, equal_nan=True)

    y = graph(_junk(x, tuple(n + 5 for n in size)), ends)
    for b, want in enumerate(expected):
        got = y[(b, slice(None), *map(slice, want.shape[1:]))]
        # A dilated max pool window can read only padding: -inf (then NaN) in both.
        torch.testing.assert_close(got, want, equal_nan=True)

    # A slice for outputs [start, start + count), as the pool's tiles cut it.
    n_max = g.num_outputs(size)
    start = tuple(data.draw(st.integers(0, n - 1), label="start") for n in n_max)
    count = tuple(data.draw(st.integers(1, 4), label="count") for _ in range(ndim))
    rng = input_slice(g, start, tuple(a + c for a, c in zip(start, count, strict=True)))
    lo = tuple(a for a, _ in rng)
    extent = input_extent(g, count)
    piece = x[
        (slice(None), slice(None), *(slice(a, a + e) for a, e in zip(lo, extent, strict=True)))
    ]
    y = graph(_junk(piece, extent), ends - torch.tensor(lo))
    offset = tuple(a // s for a, s in zip(lo, g.stride, strict=True))
    for b, want in enumerate(expected):
        box = [
            range(a, min(a + c, n)) for a, c, n in zip(start, count, want.shape[1:], strict=True)
        ]
        for j in itertools.product(*box):
            q = tuple(ji - o for ji, o in zip(j, offset, strict=True))
            got = y[(b, slice(None), *q)]
            torch.testing.assert_close(got, want[(slice(None), *j)], equal_nan=True)


def test_padded_examples_infer_geometry() -> None:
    assert analyze(_PaddedResidual(1, 1), traced=True).geometry == Geometry(5, 1, 2)
    assert analyze(_PaddedResidual(2, 2), traced=True).geometry == Geometry((7, 7), 2, 3)
    same = nn.Conv1d(3, 3, 4, padding="same")
    assert analyze(same, traced=True).geometry == Geometry(4, 1, [(1, 2)])
    functional = _module(
        lambda s, x: F.conv1d(x, s.w, padding="same"), w=nn.Parameter(torch.zeros(3, 3, 4))
    )
    assert analyze(functional, traced=True).geometry == Geometry(4, 1, [(1, 2)])
    pool = nn.Sequential(_conv, nn.AvgPool1d(2, ceil_mode=True, count_include_pad=False))
    assert analyze(pool, traced=True).geometry == compose(
        Geometry.conv(3), Geometry.conv(2, 2, ceil_mode=True)
    )
    analysis = analyze(_PaddedResidual(1, 2), traced=True)
    assert analysis.padding == ("body.a (Conv1d)", "body.b (Conv1d)")


def test_unpadded_body_runs_traced_too() -> None:
    body = nn.Sequential(nn.Conv1d(2, 3, 3), nn.ReLU(), nn.Conv1d(3, 3, 2, 2))
    analysis = analyze(body, traced=True)
    assert analysis.padding == ()
    assert analysis.graph is not None
    x = torch.randn(2, 2, 20)
    torch.testing.assert_close(analysis.graph(x, torch.tensor([[20], [13]])), body(x))


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (
            lambda: (_PaddedResidual(1, 1), {"strict": False, "traced": True}),
            "cannot be combined with strict",
        ),
        (
            lambda: (
                _module(lambda s, x: s.c(torch.fft.rfft(x).real), c=nn.Conv1d(3, 3, 3, padding=1)),
                {"strict": False, "geometry": Geometry(3, 1, 1)},
            ),
            r"body\.c \(Conv1d\) pads, but static analysis cannot follow",
        ),
        (
            lambda: (
                _module(lambda s, x: torch.fft.rfft(x).real, c=_conv),
                {"strict": False, "geometry": Geometry(3, 1, 1)},
            ),
            r"geometry=.* pads, but static analysis cannot follow",
        ),
        (
            lambda: (
                _module(lambda s, x: torch.fft.rfft(s.c(F.pad(x, (1, 1)))).real, c=_conv),
                {"strict": False, "geometry": Geometry(3)},
            ),
            r"F\.pad\) pads, but",
        ),
    ],
    ids=["traced-strict", "padded-module", "padded-geometry", "padded-before-unknown"],
)
def test_padding_must_be_visible_to_static_analysis(make, match) -> None:
    body, kwargs = make()
    with pytest.raises(ValueError, match=match):
        analyze(body, **kwargs)


def test_local_modules_must_be_unpadded() -> None:
    @cmpool.local(receptive_field=3)
    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c = nn.Conv1d(3, 3, 3, padding=1)

        def forward(self, x: Tensor) -> Tensor:
            return self.c(x)[..., 1:-1]

    with pytest.raises(ValueError, match=r"declared with @cmpool\.local but pads inside"):
        analyze(nn.Sequential(_conv, Block()), traced=True)


################################################################################
# The traced-graph contract
################################################################################


def test_branch_on_training_is_rejected() -> None:
    def forward(self, x: Tensor) -> Tensor:
        y = self.c(x)
        return y + 1 if self.training else y

    body = _module(forward, c=nn.Conv1d(3, 3, 3, padding=1)).eval()
    with pytest.raises(ValueError, match="differs between train and eval"):
        analyze(body, traced=True)
    assert not body.training  # mode restored


@pytest.mark.parametrize("effect", ["counter", "append"])
def test_attribute_writes_in_forward_are_rejected(effect: str) -> None:
    def forward(self, x: Tensor) -> Tensor:
        if effect == "counter":
            self.calls += 1
        else:
            self.seen.append(x)
        return self.c(x)

    body = _module(forward, c=nn.Conv1d(3, 3, 3, padding=1))
    vars(body).update(calls=0, seen=[])
    with pytest.raises(ValueError, match="changes its attribute"):
        analyze(body, traced=True)


def test_refresh_rejects_hooks_on_the_body() -> None:
    body = nn.Sequential(nn.Conv1d(3, 3, 3, padding=1))
    analysis = analyze(body, traced=True)
    assert refresh(body, analysis) is analysis
    handle = body.register_forward_hook(lambda m, i, o: o)
    with pytest.raises(ValueError, match="forward hooks"):
        refresh(body, analysis)
    handle.remove()
    handle = torch.nn.modules.module.register_module_forward_pre_hook(lambda m, i: None)
    try:
        with pytest.raises(ValueError, match="forward pre hooks"):
            refresh(body, analysis)
    finally:
        handle.remove()
    body[0].register_forward_hook(lambda m, i, o: o)  # submodule hooks run in the graph
    assert refresh(body, analysis) is analysis


def test_refresh_notices_replaced_modules_tensors_and_forwards() -> None:
    body = nn.Sequential(nn.Conv1d(3, 3, 3, padding=1), nn.ReLU())
    analysis = analyze(body, traced=True)
    body[0] = nn.Conv1d(3, 3, 5, padding=2)
    fresh = refresh(body, analysis)
    assert fresh is not analysis
    assert fresh.geometry == Geometry(5, 1, 2)
    assert fresh.graph is not None and fresh.graph.get_submodule("body.0") is body[0]
    assert refresh(body, fresh) is fresh

    body[1].forward = lambda x: x * 2  # of a torch layer, which the analysis can't look into
    with pytest.raises(ValueError, match="has its forward replaced"):
        refresh(body, fresh)

    functional = _module(
        lambda s, x: F.conv1d(x, s.w, padding=1), w=nn.Parameter(torch.zeros(3, 3, 3))
    )
    analysis = analyze(functional, traced=True)
    functional.w = nn.Parameter(torch.ones(3, 3, 3))
    fresh = refresh(functional, analysis)
    assert fresh is not analysis
    x = torch.randn(1, 3, 8)
    assert fresh.graph is not None
    torch.testing.assert_close(fresh.graph(x, torch.tensor([[8]])), functional(x))
    with torch.no_grad():
        functional.get_parameter("w").add_(1)  # in place: the graph sees it
    assert refresh(functional, fresh) is fresh
    w = functional.get_parameter("w")
    functional.forward = lambda x: 2 * F.conv1d(x, w, padding=1)
    fresh = refresh(functional, fresh)
    assert fresh.graph is not None
    torch.testing.assert_close(fresh.graph(x, torch.tensor([[8]])), functional(x))


################################################################################
# Tracing: swapped parameters, inference mode, threads
################################################################################


class _Scaled(nn.Module):
    """Uses a parameter of its own, not only layers that do."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(4, 4, 3, padding=1, dtype=torch.float64)
        self.scale = nn.Parameter(torch.randn(4, 1, dtype=torch.float64))

    def forward(self, x):
        return self.conv(x) * self.scale


def test_functional_call_uses_the_parameters_it_is_given():
    torch.manual_seed(0)
    x = torch.randn(2, 4, 40, dtype=torch.float64)
    body = _Scaled()
    pool = MaxPool(body, traced=True, tile_size=8)
    for _ in range(3):
        new = {name: torch.randn_like(p) for name, p in body.named_parameters()}
        got = torch.func.functional_call(pool, {f"body.{k}": v for k, v in new.items()}, (x,))
        want = torch.func.functional_call(body, new, (x,)).amax(2)
        torch.testing.assert_close(got, want)
        torch.testing.assert_close(pool(x), body(x).amax(2))  # its own parameters again


def test_pool_made_in_inference_mode_can_train():
    class Body(_Scaled):
        def forward(self, x):
            return super().forward(x) * torch.tensor([[1.0], [2.0], [3.0], [4.0]])

    x = torch.randn(2, 4, 40, dtype=torch.float64)
    body = Body()
    with torch.inference_mode():
        pool = MaxPool(body, traced=True, tile_size=8)
        pool(x)
    params = list(body.parameters())
    got = torch.autograd.grad(pool(x).sum(), params)
    want = torch.autograd.grad(body(x).amax(2).sum(), params)
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b)


def test_pools_made_and_run_in_several_threads():
    x = torch.randn(2, 4, 40, dtype=torch.float64)
    shared = _Scaled()

    def work(_: int) -> None:
        for body in (_Scaled(), shared):
            pool = MaxPool(body, traced=True, tile_size=8)
            torch.testing.assert_close(pool(x), body(x).amax(2))

    call = nn.Module.__call__
    with ThreadPoolExecutor(8) as threads:
        list(threads.map(work, range(40)))
    assert nn.Module.__call__ is call  # tracing left nothing behind


def test_matmul_with_the_matrix_as_a_keyword():
    class Body(_Scaled):
        def forward(self, x):
            return torch.matmul(self.conv(x).mT, other=self.scale.mT * self.scale).mT

    x = torch.randn(2, 4, 40, dtype=torch.float64)
    body = Body()
    pool = MaxPool(body, traced=True, tile_size=8)
    torch.testing.assert_close(pool(x), body(x).amax(2))


def test_linear_with_a_vector_drops_the_last_axis():
    class Body(_Scaled):
        def forward(self, x):
            return F.linear(self.conv(x).mT, self.scale[:, 0]).unsqueeze(1)

    x = torch.randn(2, 4, 40, dtype=torch.float64)
    body = Body()
    pool = MaxPool(body, traced=True, tile_size=8)
    torch.testing.assert_close(pool(x), body(x).amax(2))


@cmpool.local(receptive_field=3)
class _LocalConv(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(4, 4, 3)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


@pytest.mark.parametrize(
    ("make", "options"),
    [
        (lambda: nn.Conv1d(4, 4, 3), {}),
        (lambda: nn.Conv1d(4, 4, 3, padding=1), {"traced": True}),
        (lambda: nn.Conv1d(4, 4, 3), {"compile_options": {"backend": "eager"}}),
        (lambda: nn.Sequential(nn.Conv1d(4, 4, 3)), {"traced": True}),
        (_LocalConv, {}),
    ],
)
def test_bodies_are_freed(make: Callable[[], nn.Module], options: dict) -> None:
    body = make()
    pool = cmpool.MaxPool(body, **options)
    pool(torch.randn(2, 4, 30)).sum().backward()
    ref = weakref.ref(body)
    del body, pool
    gc.collect()
    assert ref() is None


def test_copies_and_pickles_of_a_body_are_analyzed_anew() -> None:
    body = nn.Sequential(nn.Conv1d(4, 4, 3))
    x = torch.randn(2, 4, 30)
    want = cmpool.MaxPool(body, traced=True)(x)
    shallow = copy.copy(body)
    shallow._modules = {"0": nn.Conv1d(4, 4, 5)}
    assert cmpool.MaxPool(shallow).geometry == Geometry(5)
    assert cmpool.MaxPool(body).geometry == Geometry(3)
    for other in (copy.deepcopy(body), pickle.loads(pickle.dumps(body))):
        assert torch.equal(cmpool.MaxPool(other, traced=True)(x), want)
    assert list(body.state_dict()) == ["0.weight", "0.bias"]


class _OwnConv(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(4, 4, 3))

    def forward(self, x: Tensor) -> Tensor:
        return F.conv1d(x, self.weight)


class _Double(nn.Module):
    def forward(self, w: Tensor) -> Tensor:
        return 2 * w


def test_parametrized_custom_modules_get_a_clear_error() -> None:
    def make() -> nn.Module:
        module = _OwnConv()
        nn.utils.parametrize.register_parametrization(module, "weight", _Double())
        return module

    x = torch.randn(2, 4, 30)
    for body in (make(), nn.Sequential(make(), nn.Conv1d(4, 4, 3))):
        with pytest.raises(ValueError, match="is not a torch layer, but has a parametrization"):
            cmpool.MaxPool(body)
    body = make()
    with pytest.warns(UserWarning, match="has a parametrization"):
        pool = cmpool.MaxPool(body, strict=False, geometry=Geometry(3))
        torch.testing.assert_close(pool(x), body(x).amax(2))


@pytest.mark.parametrize("kind", ["weight_norm", "pruning"])
def test_hooks_that_compute_a_custom_modules_tensor(kind: str) -> None:
    def make(module: nn.Module) -> nn.Module:
        if kind == "pruning":
            return prune.l1_unstructured(module, "weight", amount=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return nn.utils.weight_norm(module)

    x = torch.randn(2, 4, 30)
    body = make(_OwnConv())
    torch.testing.assert_close(cmpool.MaxPool(body)(x), body(x).amax(2))
    with pytest.raises(ValueError, match="has the older"):
        cmpool.MaxPool(make(_OwnConv()), traced=True)
    body = nn.Sequential(make(nn.Conv1d(4, 4, 3)))
    torch.testing.assert_close(cmpool.MaxPool(body, traced=True)(x), body(x).amax(2))


def test_attribute_changes_are_noticed_every_time() -> None:
    """Python often gives a new object the id of the one it replaces."""

    class Caches(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv1d(4, 4, 3)
            self.last: object = object()

        def forward(self, x: Tensor) -> Tensor:
            self.last = None  # frees the old one
            self.last = object()
            return self.conv(x)

    for _ in range(20):
        with pytest.raises(ValueError, match="changes its attribute 'last'"):
            cmpool.MaxPool(Caches(), traced=True)


def test_a_forward_replaced_twice_is_noticed_every_time() -> None:
    class Scale(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return x

    x = torch.randn(2, 4, 30)
    for _ in range(20):
        scale: Any = Scale()
        body = nn.Sequential(nn.Conv1d(4, 4, 3), scale)
        scale.forward = lambda x: 2 * x
        pool = cmpool.MaxPool(body, traced=True)
        pool(x)
        del scale.forward
        scale.forward = lambda x: 3 * x
        torch.testing.assert_close(pool(x), body(x).amax(2))
