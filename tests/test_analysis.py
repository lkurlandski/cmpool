"""Tests for static analysis of bodies."""

from __future__ import annotations

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch import Tensor
from torch import nn
from torch.nn import functional as F

import cmpool
from cmpool import Geometry
from cmpool.analysis import analyze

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
    geometries = [Geometry.identity(ndim)]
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
            geometries.append(Geometry.crop(left, right))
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


@pytest.mark.parametrize(
    ("body", "geometry"),
    [
        (_Gated(), Geometry(4, 4)),
        (_Residual(), Geometry(5)),
        (_ChannelsLast(), Geometry(3, 2)),
        (_Functional(), Geometry(13, 6)),
        (_Concat(), Geometry(3)),
        (_Crop2d(), Geometry((4, 5), (1, 2))),
        (nn.Sequential(nn.Conv1d(3, 3, 3), _Opaque(), nn.ReLU()), Geometry(9, 2)),
        (nn.Conv1d(3, 3, 1), Geometry(1)),
    ],
    ids=lambda v: type(v).__name__,
)
def test_valid_body_is_accepted_with_its_geometry(body, geometry) -> None:
    assert analyze(body).geometry == geometry


def test_mode_sensitive_modules_are_recorded_with_paths() -> None:
    body = nn.Sequential(nn.Conv1d(3, 3, 3), nn.BatchNorm1d(3), _Opaque(), nn.Dropout(0.5))
    paths = [path for path, _ in analyze(body).mode_sensitive]
    assert sorted(paths) == ["body.1", "body.2.drop", "body.3"]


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


@pytest.mark.parametrize(
    ("body", "match"),
    [
        (nn.Sequential(_conv, nn.GroupNorm(1, 3)), r"body\.1 \(GroupNorm\) normalizes across"),
        (nn.Sequential(_conv, nn.InstanceNorm1d(3)), r"InstanceNorm1d\) normalizes"),
        (nn.Sequential(_conv, nn.AdaptiveMaxPool1d(1)), "mixes information across"),
        (nn.Sequential(_conv, nn.LSTM(3, 3)), "mixes information across"),
        (nn.Conv1d(3, 3, 3, padding=1), r"body \(Conv1d\) pads"),
        (nn.Conv1d(3, 3, 3, padding="same"), "pads"),
        (nn.Sequential(_conv, nn.MaxPool1d(2, ceil_mode=True)), "pads"),
        (nn.Sequential(_conv, nn.ConvTranspose1d(3, 3, 2)), "pads its input or resamples"),
        (_module(lambda s, x: F.pad(s.c(x), (1, 1)), c=_conv), r"F\.pad\) pads"),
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
        (_module(lambda s, x: s.c(x) + x[..., 1:-1][..., :-1], c=_conv), "different geometry"),
        (
            _module(lambda s, x: torch.cat([s.c(x), x[..., :-1]], dim=1), c=_conv),
            "different layouts or geometry",
        ),
        (_module(lambda s, x: torch.cat([s.c(x), s.c(x)], dim=2), c=_conv), "spatial axis"),
        (_module(lambda s, x: s.c(x).mT, c=_conv), "must return one tensor of shape"),
        (_module(lambda s, x: s.c(x.mT.mT.mT), c=_conv), "expects input of shape"),
        (_module(lambda s, x: s.c(x) if x.sum() > 0 else x, c=_conv), "could not trace"),
        (nn.Sequential(_conv, nn.PixelShuffle(1)), "not on the static-analysis allowlist"),
        (_module(lambda s, x: torch.fft.rfft(s.c(x)).real, c=_conv), "not on the static"),
        (nn.Sequential(_conv, nn.Conv2d(3, 3, 1)), "has 2 spatial dims, but the body"),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_invalid_body_is_rejected_with_reason(body, match) -> None:
    with pytest.raises(ValueError, match=match):
        analyze(body)


def test_error_points_at_the_source_line() -> None:
    def forward(self, x: Tensor) -> Tensor:
        return self.c(x) + x  # mismatched geometry

    with pytest.raises(ValueError, match=r"test_analysis\.py:\d+: return self\.c\(x\) \+ x"):
        analyze(_module(forward, c=_conv))


def test_ndim_without_spatial_layers_must_be_given() -> None:
    with pytest.raises(ValueError, match="how many spatial dims"):
        analyze(nn.ReLU())
    assert analyze(nn.ReLU(), ndim=2).geometry == Geometry.identity(2)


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
