"""
Dropout in train mode inside a body.

A call must pool one randomly thinned network: the same mask for an input position in
every tile, in the winner recompute and in backward. The oracle is plain torch: a
one-tile run records the mask of each dropout call (hooks on `nn.Identity` layers around
it), a copy of the body gets those masks as constants, and the naive reference runs it
whole, one sample at a time.
"""

from __future__ import annotations

import copy
import itertools
import math
import traceback
import warnings
from collections.abc import Sequence
from typing import Any

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch import Tensor
from torch import nn
from torch._dynamo.testing import CompileCounter
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

import cmpool
from cmpool import Geometry
from cmpool._analysis import analyze
from cmpool._dropout import Masks
from cmpool._dropout import SeededDropout
from cmpool._reference import reference_max_pool
from cmpool._reference import reference_reduce

_CONV = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}
_CHANNEL = {1: nn.Dropout1d, 2: nn.Dropout2d, 3: nn.Dropout3d}
_DROPOUTS = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d,
             nn.AlphaDropout, nn.FeatureAlphaDropout)  # fmt: skip
_WHOLE = 100_000  # a tile size larger than any input here


@pytest.fixture(autouse=True)
def _record_only_the_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """The hooks here record masks: leave out the probe that a body with hooks gets."""
    monkeypatch.setattr("cmpool._tiling.forward_hooks", lambda module: ())


################################################################################
# Bodies
################################################################################


def _tapped(drop: nn.Module) -> nn.Sequential:
    """A dropout layer between two layers whose hooks see its input and output."""
    return nn.Sequential(nn.Identity(), drop, nn.Identity())


class _Block(nn.Module):
    """
    conv -> tanh -> dropout -> conv, plus a conv of the same geometry around it.

    The skip keeps outputs distinct when dropout zeroes a whole window, so that no
    winner hangs on float noise.
    """

    def __init__(
        self, ndim: int, channels: tuple[int, int], drop: nn.Module, *,
        k: Sequence[int] = (3, 2), s: int = 1, p: Sequence[int] = (0, 0),
    ) -> None:  # fmt: skip
        super().__init__()
        c_in, c_out = channels
        self.a = _CONV[ndim](c_in, 4, k[0], stride=s, padding=p[0])
        self.drop = _tapped(drop)
        self.b = _CONV[ndim](4, c_out, k[1], padding=p[1])
        self.skip = _CONV[ndim](
            c_in, c_out, k[0] + (k[1] - 1) * s, stride=s, padding=p[0] + p[1] * s
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.b(self.drop(torch.tanh(self.a(x)))) + self.skip(x)


class _ChannelsLast(nn.Module):
    """Dropout on a (B, T, C) layout, as in Linear-based blocks."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(2, 4, 4, stride=2)
        self.linear = nn.Linear(4, 5)
        self.drop = _tapped(nn.Dropout(0.4))
        self.out = nn.Conv1d(5, 3, 3)
        self.skip = nn.Conv1d(2, 3, 8, stride=2)

    def forward(self, x: Tensor) -> Tensor:
        h = self.drop(torch.tanh(self.linear(self.conv(x).permute(0, 2, 1))))
        return self.out(h.transpose(1, 2)) + self.skip(x)


class _CalledTwice(nn.Module):
    """One dropout module called at two places, with different strides."""

    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Conv1d(2, 4, 3)
        self.b = nn.Conv1d(4, 4, 3, stride=2)
        self.c = nn.Conv1d(4, 3, 2)
        self.skip = nn.Conv1d(2, 3, 7, stride=2)
        self.drop = _tapped(nn.Dropout(0.3))

    def forward(self, x: Tensor) -> Tensor:
        h = self.drop(torch.tanh(self.a(x)))
        return self.c(self.drop(torch.tanh(self.b(h)))) + self.skip(x)


class _InPlace(nn.Module):
    """Dropout whose input is also used later: in-place dropout changes that use too."""

    def __init__(self, inplace: bool) -> None:
        super().__init__()
        self.a = nn.Conv1d(2, 4, 3, stride=2)
        self.drop = nn.Dropout(0.3, inplace=inplace)
        self.b = nn.Conv1d(4, 3, 2)

    def forward(self, x: Tensor) -> Tensor:
        h = self.a(x)
        dropped = self.drop(h)
        if not self.drop.inplace:
            h = dropped
        return self.b(dropped * 0.5 + h.exp())


def _bodies() -> dict[str, tuple[int, nn.Module]]:
    """Name -> (ndim, body), in float64 and train mode."""
    torch.manual_seed(0)
    drop = nn.Dropout
    bodies = {
        "1d": (1, _Block(1, (2, 3), drop(0.5), k=(4, 3), s=2)),
        "1d-padded": (1, _Block(1, (2, 3), drop(0.3), k=(3, 3), s=2, p=(1, 1))),
        "1d-stride>k": (1, _Block(1, (2, 3), drop(0.3), k=(2, 2), s=3)),
        "1d-deep": (1, nn.Sequential(
            _Block(1, (2, 3), drop(0.2), s=2, p=(1, 0)), nn.Tanh(),
            _Block(1, (3, 3), drop(0.5), s=2, p=(2, 1)), nn.Tanh(),
            _Block(1, (3, 3), nn.Dropout1d(0.3), k=(2, 2)))),
        "1d-pools": (1, nn.Sequential(
            nn.Conv1d(2, 4, 3, padding=1), nn.Tanh(), nn.AvgPool1d(3, 2, 1, ceil_mode=True),
            _Block(1, (4, 4), drop(0.4), p=(1, 0)), nn.MaxPool1d(2, 1))),
        "1d-input": (1, nn.Sequential(_tapped(drop(0.3)), nn.Conv1d(2, 3, 4, stride=3))),
        "1d-last": (1, nn.Sequential(nn.Conv1d(2, 3, 4, stride=3), _tapped(drop(0.3)))),
        "1d-channelwise": (1, _Block(1, (2, 3), nn.Dropout1d(0.4), k=(4, 3), s=2)),
        "1d-alpha": (1, _Block(1, (2, 3), nn.AlphaDropout(0.3), s=2)),
        "1d-feature-alpha": (1, _Block(1, (2, 3), nn.FeatureAlphaDropout(0.3), s=2)),
        "1d-channels-last": (1, _ChannelsLast()),
        "1d-called-twice": (1, _CalledTwice()),
        "2d": (2, _Block(2, (2, 3), drop(0.5), s=2)),
        "2d-padded": (2, nn.Sequential(
            _Block(2, (2, 3), drop(0.3), k=(3, 3), s=2, p=(1, 1)), nn.Tanh(),
            _Block(2, (3, 3), nn.Dropout2d(0.4), p=(1, 0)))),
        "3d": (3, _Block(3, (2, 3), drop(0.4), k=(2, 2), s=2, p=(1, 0))),
    }  # fmt: skip
    return {name: (ndim, body.double().train()) for name, (ndim, body) in bodies.items()}


_NAMES = list(_bodies())
_SIZE = {1: (61,), 2: (17, 14), 3: (9, 8, 10)}
_LENGTHS = {1: [[61], [23], [40]], 2: [[17, 14], [9, 13], [12, 7]],
            3: [[9, 8, 10], [6, 8, 5], [9, 5, 7]]}  # fmt: skip


def _batch(ndim: int) -> tuple[Tensor, Tensor]:
    torch.manual_seed(1)
    return torch.randn(3, 2, *_SIZE[ndim], dtype=torch.float64), torch.tensor(_LENGTHS[ndim])


def _simple(p: float = 0.5) -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Conv1d(2, 4, 5, stride=2), nn.Tanh(), nn.Dropout(p), nn.Conv1d(4, 3, 3)
    ).double()


################################################################################
# Oracle
################################################################################


def _alpha(p: float) -> tuple[float, float, float]:
    """(scale, shift) of kept and value of dropped elements under alpha dropout."""
    a = 1.7580993408473766
    scale = 1 / math.sqrt((1 - p) * (1 + p * a * a))
    return scale, scale * a * p, scale * a * (p - 1)


def _constants(drop: nn.Module) -> tuple[float, float, float]:
    p = float(drop.p)  # ty: ignore[invalid-argument-type]
    if isinstance(drop, (nn.AlphaDropout, nn.FeatureAlphaDropout)):
        return _alpha(p)
    return 1 / (1 - p), 0.0, 0.0


class _Fixed(nn.Module):
    """
    Dropout with recorded masks (one per call of the layer, whole batch). The
    reference calls the body once per sample, in order.
    """

    def __init__(self, drop: nn.Module, masks: list[Tensor]) -> None:
        super().__init__()
        self.constants = _constants(drop)
        self.masks = masks
        self.calls = 0

    def forward(self, h: Tensor) -> Tensor:
        row, call = divmod(self.calls, len(self.masks))
        self.calls += 1
        keep = self.masks[call][(slice(row, row + 1), *(slice(0, n) for n in h.shape[1:]))]
        # A tile ends at the last input position that an output reads; the whole sample may go
        # on (stride > 1). No output depends on the rest, so any mask does there.
        missing = [n - m for n, m in zip(h.shape, keep.shape, strict=True)]
        keep = F.pad(keep, [side for n in reversed(missing) for side in (0, n)], value=True)
        scale, shift, dropped = self.constants
        kept = keep.to(h.dtype)
        return h * kept * scale + shift * kept + dropped * (1 - kept)


def _record(body: nn.Module, run: Any) -> dict[str, list[Tensor]]:
    """
    The masks (True: kept) of each dropout layer while `run()` runs, by layer name.
    """
    masks: dict[str, list[Tensor]] = {}
    handles = []
    for name, tap in body.named_modules():
        if not (isinstance(tap, nn.Sequential) and len(tap) == 3 and isinstance(tap[1], _DROPOUTS)):
            continue
        found = masks[f"{name}.1"] = []
        dropped = _constants(tap[1])[2]
        handles.append(
            tap[2].register_forward_hook(
                lambda module, args, out, found=found, dropped=dropped: found.append(
                    (out.detach() - dropped).abs() > 1e-9
                )
            )
        )
    try:
        run()
    finally:
        for handle in handles:
            handle.remove()
    return masks


def _oracle(body: nn.Module, x: Tensor, seed: int, **options: Any) -> nn.Module:
    """A copy of `body` with the masks that a call seeded with `seed` uses."""

    def run() -> None:
        torch.manual_seed(seed)
        with torch.no_grad():
            cmpool.functional.max_pool(
                body, x, traced=True, tile_size=_WHOLE, algorithm="tiles", **options
            )

    fixed = copy.deepcopy(body)
    for name, masks in _record(body, run).items():
        assert masks
        fixed.set_submodule(name, _Fixed(body.get_submodule(name), masks))
    return fixed


def _gradients(values: Tensor, inputs: Sequence[Tensor]) -> list[Tensor]:
    weights = torch.randn(values.shape, generator=torch.Generator().manual_seed(3)).to(values)
    return list(torch.autograd.grad((values * weights).sum(), inputs))


_MODES: dict[str, dict[str, Any]] = {
    "max": {},
    "top3": {"k": 3},
    "grid": {"output_size": 2},
    "max-tiles": {"algorithm": "tiles"},
    "top3-tiles": {"k": 3, "algorithm": "tiles"},
    "grid-tiles": {"output_size": 2, "algorithm": "tiles"},
    "sum": {"op": "sum"},
    "mean": {"op": "mean"},
    "logsumexp": {"op": "logsumexp"},
    "attention": {"op": "attention"},
}


def _assert_matches_oracle(
    body: nn.Module, x: Tensor, mode: str, *, seed: int = 11, tile_size: Any = None,
    lengths: Tensor | None = None, pad_value: float | None = None,
) -> None:  # fmt: skip
    geometry = analyze(body, traced=True).geometry
    common: dict[str, Any] = {"lengths": lengths, "pad_value": pad_value}
    fixed = _oracle(body, x, seed, **common)
    options = dict(_MODES[mode])
    op = options.get("op")
    extra: list[Tensor] = []
    if op == "attention":
        torch.manual_seed(5)
        options["op"] = attention = cmpool.AttentionPool(3 if x.dim() else 0).double()
        nn.init.normal_(attention.query)
        extra = list(attention.parameters())
    x = x.clone().requires_grad_()
    rx = x.detach().clone().requires_grad_()
    torch.manual_seed(seed)
    if op is None:
        values, indices = cmpool.functional.max_pool(
            body, x, traced=True, tile_size=tile_size, return_indices=True, **common, **options
        )
        options.pop("algorithm", None)
        if "output_size" in options:
            options["output_size"] = (options["output_size"],) * geometry.ndim
        expected, expected_indices = reference_max_pool(
            fixed, rx, geometry=geometry, **common, **options
        )
        assert torch.equal(indices, expected_indices)
    else:
        values = cmpool.functional.reduce(
            body, x, traced=True, tile_size=tile_size, **common, **options
        )
        expected = reference_reduce(fixed, rx, geometry=geometry, **common, **options)
    torch.testing.assert_close(values, expected, rtol=1e-10, atol=1e-10)
    torch.rand(7)  # backward must not depend on the RNG's state
    grads = _gradients(values, [x, *body.parameters(), *extra])
    expected_grads = _gradients(expected, [rx, *fixed.parameters(), *extra])
    for g, eg in zip(grads, expected_grads, strict=True):
        torch.testing.assert_close(g, eg, rtol=1e-9, atol=1e-9)


################################################################################
# Equivalence with the oracle
################################################################################


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("name", _NAMES)
def test_pool_equals_one_thinned_network(name: str, mode: str) -> None:
    ndim, body = _bodies()[name]
    if name in ("1d-pools", "1d-last") and mode in ("top3", "top3-tiles", "grid", "grid-tiles"):
        pytest.skip("repeated values: ties can hang on float noise")
    x, lengths = _batch(ndim)
    if name == "1d-pools":
        pytest.skip("4 channels") if mode == "attention" else None
    for tile_size in (1, 13):
        _assert_matches_oracle(body, x, mode, tile_size=tile_size, lengths=lengths)


@pytest.mark.parametrize("mode", ["max", "max-tiles", "mean"])
def test_samples_padded_to_the_shortest_input(mode: str) -> None:
    torch.manual_seed(0)
    body = _Block(1, (2, 3), nn.Dropout(0.4), k=(6, 4), s=2).double()  # needs 12 positions
    x = torch.randn(3, 2, 30, dtype=torch.float64)
    lengths = torch.tensor([30, 5, 12])
    _assert_matches_oracle(body, x, mode, tile_size=14, lengths=lengths, pad_value=0.5)
    _assert_matches_oracle(body, x[..., :9], mode, pad_value=0.5)


@pytest.mark.parametrize("mode", ["max", "max-tiles", "mean"])
def test_in_place_dropout_changes_its_input_as_in_torch(mode: str) -> None:
    options = _MODES[mode]
    pool: Any = cmpool.functional.reduce if "op" in options else cmpool.functional.max_pool
    results = []
    for inplace in (True, False):
        torch.manual_seed(0)
        body = _InPlace(inplace).double()
        x = torch.randn(2, 2, 60, dtype=torch.float64)
        torch.manual_seed(5)
        y = pool(body, x, traced=True, tile_size=16, **options)
        results.append([y.detach(), *_gradients(y, list(body.parameters()))])
    for a, b in zip(*results, strict=True):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("mode", ["max", "max-tiles", "mean"])
def test_junk_past_a_samples_end_changes_nothing(mode: str) -> None:
    body = _bodies()["1d-padded"][1]
    x, lengths = _batch(1)
    junk = x.clone()
    junk[1, :, 23:] = math.nan
    junk[2, :, 40:] = math.inf
    results = []
    for value in (x, junk):
        torch.manual_seed(4)
        options = {k: v for k, v in _MODES[mode].items()}
        pool = cmpool.functional.reduce if "op" in options else cmpool.functional.max_pool
        y = pool(body, value, traced=True, lengths=lengths, tile_size=16, **options)
        results.append([y.detach(), *_gradients(y, list(body.parameters()))])
    for a, b in zip(*results, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@st.composite
def _random_body(draw: st.DrawFn, ndim: int) -> nn.Module:
    blocks: list[nn.Module] = []
    channels = 2
    for _ in range(draw(st.integers(1, 3))):
        p = draw(st.sampled_from([0.1, 0.5, 0.8]))
        kinds = [nn.Dropout, _CHANNEL[ndim], nn.AlphaDropout, nn.FeatureAlphaDropout]
        k = (draw(st.integers(1, 4)), draw(st.integers(1, 3)))
        pad = (draw(st.integers(0, 2)), draw(st.integers(0, 2)))
        s = draw(st.integers(1, 3))
        drop = draw(st.sampled_from(kinds))(p)
        blocks += [_Block(ndim, (channels, 3), drop, k=k, s=s, p=pad), nn.Tanh()]
        channels = 3
    torch.manual_seed(draw(st.integers(0, 2**16)))
    for module in nn.Sequential(*blocks).modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d)):
            module.reset_parameters()
    return nn.Sequential(*blocks[:-1]).double()


@given(data=st.data())
@pytest.mark.parametrize("ndim", [1, 2])
def test_random_bodies_equal_one_thinned_network(ndim: int, data: st.DataObject) -> None:
    body = data.draw(_random_body(ndim))
    try:
        geometry = analyze(body, traced=True).geometry
    except ValueError as error:
        assert "invalid geometry" in str(error)
        return
    span = 30 if ndim == 1 else 9
    size = [data.draw(st.integers(m, m + span)) for m in geometry.min_size]
    lengths = torch.tensor(
        [[data.draw(st.integers(m, n)) for m, n in zip(geometry.min_size, size, strict=True)]
         for _ in range(2)]
    )  # fmt: skip
    x = torch.randn(2, 2, *size, dtype=torch.float64)
    mode = data.draw(st.sampled_from([m for m in _MODES if not m.startswith("top3")]))
    _assert_matches_oracle(
        body, x, mode, seed=data.draw(st.integers(0, 2**40)), lengths=lengths,
        tile_size=data.draw(st.integers(1, max(size) + 10)),
    )  # fmt: skip


################################################################################
# The masks
################################################################################


def _raw_masks(drop: nn.Module, shape: Sequence[int], seed: int | None = 0) -> Tensor:
    """The mask of `drop` over a whole (B, C, *N) activation, as +1 (kept) and -1."""
    ndim = len(shape) - 2
    body = nn.Sequential(_CONV[ndim](1, shape[1], 1), _tapped(drop)).double()
    x = torch.randn(shape[0], 1, *shape[2:], dtype=torch.float64)

    def run() -> None:
        if seed is not None:
            torch.manual_seed(seed)
        with torch.no_grad():
            cmpool.functional.reduce(body, x, traced=True, tile_size=_WHOLE)

    (masks,) = _record(body, run).values()
    assert len(masks) == 1 and masks[0].shape == tuple(shape)
    return masks[0].double() * 2 - 1


def _assert_uncorrelated(products: Tensor) -> None:
    """The mean of n independent +-1 values is within 5 standard errors of 0."""
    assert abs(float(products.mean())) < 5 / math.sqrt(products.numel())


@pytest.mark.parametrize("p", [0.05, 0.5, 0.9])
def test_dropped_fraction_is_p_along_every_axis(p: float) -> None:
    keep = (_raw_masks(nn.Dropout(p), (8, 32, 4096)) + 1) / 2
    sigma = math.sqrt(p * (1 - p))
    assert abs(float(keep.mean()) - (1 - p)) < 5 * sigma / math.sqrt(keep.numel())
    for dims in ((1, 2), (0, 2), (0, 1), (2,), (0,)):  # per sample, channel, position, ...
        n = math.prod(keep.shape[d] for d in dims)
        z = (keep.mean(dim=dims) - (1 - p)) / (sigma / math.sqrt(n))
        if n > 1000:  # nearly normal
            assert float(z.abs().max()) < 6.5
        m = z.numel()  # the spread is binomial too: neither clustered nor evened out
        kurtosis = 3 + (1 / (p * (1 - p)) - 6) / n
        assert abs(float(z.square().mean()) - 1) < 5 * math.sqrt((kurtosis - 1) / m)


def test_neighboring_mask_elements_are_independent() -> None:
    m = _raw_masks(nn.Dropout(0.5), (8, 32, 4096))
    for db, dc, dt in itertools.product((0, 1, 4), (0, 1, 2, 16), (0, 1, 2, 3, 64, 1024)):
        if (db, dc, dt) != (0, 0, 0):
            shifted = m[db:, dc:, dt:]
            _assert_uncorrelated(m[: 8 - db, : 32 - dc, : 4096 - dt] * shifted)
            _assert_uncorrelated(m[db:, : 32 - dc, dt:] * m[: 8 - db, dc:, : 4096 - dt])


def test_masks_have_no_product_structure() -> None:
    # A mask that combines one random sign per channel and per position passes the
    # tests above, but the product over a rectangle's corners is then always 1.
    m = _raw_masks(nn.Dropout(0.5), (8, 32, 4096))
    for dc, dt in ((1, 1), (3, 5), (16, 256)):
        a, b = m[:, :-dc, :-dt], m[:, dc:, :-dt]
        _assert_uncorrelated(a * b * m[:, :-dc, dt:] * m[:, dc:, dt:])
    _assert_uncorrelated(m[:-1, :, :-1] * m[1:, :, :-1] * m[:-1, :, 1:] * m[1:, :, 1:])


def test_patterns_along_positions_are_uniform() -> None:
    bits = (_raw_masks(nn.Dropout(0.5), (8, 32, 4096)) > 0).long().unflatten(2, (-1, 8))
    codes = (bits * 2 ** torch.arange(8)).sum(-1).flatten()
    counts = torch.bincount(codes, minlength=256).double()
    expected = codes.numel() / 256
    chi2 = float(((counts - expected) ** 2 / expected).sum())
    assert abs(chi2 - 255) < 5 * math.sqrt(2 * 255)


def test_masks_differ_between_dims_calls_and_seeds() -> None:
    m = _raw_masks(nn.Dropout(0.5), (2, 16, 64, 64))
    i, j = torch.triu_indices(64, 64, 1)
    _assert_uncorrelated(m[:, :, i, j] * m[:, :, j, i])
    for seed in (1, 2, 2**31):
        _assert_uncorrelated(m * _raw_masks(nn.Dropout(0.5), (2, 16, 64, 64), seed))
    torch.manual_seed(0)
    calls = [_raw_masks(nn.Dropout(0.5), (2, 16, 64, 64), None) for _ in range(3)]
    for a, b in itertools.combinations(calls, 2):
        _assert_uncorrelated(a * b)


def test_layers_and_repeated_calls_have_their_own_masks() -> None:
    drop = _tapped(nn.Dropout(0.5))
    other = _tapped(nn.Dropout(0.5))
    # Alpha dropout first: it never makes zeros, which would hide the next mask.
    body = nn.Sequential(nn.Conv1d(1, 16, 1), drop, nn.Conv1d(16, 16, 1), other,
                         nn.Conv1d(16, 16, 1), drop).double()  # fmt: skip
    x = torch.randn(2, 1, 4096, dtype=torch.float64)
    masks = _record(
        body, lambda: cmpool.functional.max_pool(body, x, traced=True, algorithm="tiles")
    )
    found = [m.double() * 2 - 1 for layer in masks.values() for m in layer]
    assert len(found) == 3
    for a, b in itertools.combinations(found, 2):
        _assert_uncorrelated(a * b)


def test_masks_at_positions_beyond_32_bits() -> None:
    drop = SeededDropout(nn.Dropout(0.5), 0, ("batch", "feature", 0), (2,))
    x = torch.ones(2, 16, 4096, dtype=torch.float64)

    def mask(position: int) -> Tensor:
        starts = torch.tensor([[2 * position]] * 2)
        return drop(x, Masks(torch.tensor([1, 2]), torch.arange(2), starts)) - 1

    far = mask(2**32 + 5)
    assert torch.equal(mask(2**32 + 105)[..., :-100], far[..., 100:])
    for other in (5, 2**33 + 5):
        _assert_uncorrelated(far * mask(other))


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("alpha", [False, True])
def test_channelwise_dropout_drops_whole_channels(ndim: int, alpha: bool) -> None:
    drop = nn.FeatureAlphaDropout(0.5) if alpha else _CHANNEL[ndim](0.5)
    m = _raw_masks(drop, (32, 64, *(4, 5, 3)[:ndim])).flatten(2)
    assert torch.equal(m, m[..., :1].expand_as(m))
    _assert_uncorrelated(m[..., 0])
    _assert_uncorrelated(m[1:, :, 0] * m[:-1, :, 0])
    _assert_uncorrelated(m[:, 1:, 0] * m[:, :-1, 0])


@pytest.mark.parametrize("p", [0.0, 0.3, 1.0])
@pytest.mark.parametrize(
    "kind", [nn.Dropout, nn.Dropout1d, nn.AlphaDropout, nn.FeatureAlphaDropout]
)
def test_output_values_are_those_of_torch(kind: Any, p: float) -> None:
    """On a constant input, torch gives at most two values: kept and dropped."""
    x = torch.full((16, 64, 8), 0.7, dtype=torch.float64)
    ours, theirs = [], F.__dict__[{
        nn.Dropout: "dropout", nn.Dropout1d: "dropout1d", nn.AlphaDropout: "alpha_dropout",
        nn.FeatureAlphaDropout: "feature_alpha_dropout"}[kind]](x, p, training=True)  # fmt: skip
    body = nn.Sequential(nn.Identity(), kind(p), nn.Identity())
    handle = body[2].register_forward_hook(lambda module, args, out: ours.append(out))
    cmpool.functional.reduce(body, x, traced=True, geometry=Geometry(1))
    handle.remove()
    torch.testing.assert_close(ours[0].unique(), theirs.unique(), rtol=1e-12, atol=1e-12)


def test_dropped_nan_stays_nan_as_in_torch() -> None:
    body = nn.Sequential(nn.Conv1d(1, 2, 1), nn.Dropout(0.9)).double()
    x = torch.randn(1, 1, 20, dtype=torch.float64)
    x[..., 7] = math.nan
    for _ in range(5):
        assert cmpool.functional.max_pool(body, x, traced=True, tile_size=4).isnan().all()


################################################################################
# Randomness: seeding and state
################################################################################


@pytest.mark.parametrize("mode", ["max", "max-tiles", "mean"])
def test_torch_seed_controls_the_masks(mode: str) -> None:
    options = _MODES[mode]
    kind: Any = cmpool.Reduce if "op" in options else cmpool.MaxPool
    pool = kind(_simple(), traced=True, tile_size=16, **options)
    x = torch.randn(2, 2, 100, dtype=torch.float64)
    torch.manual_seed(5)
    first, second = pool(x), pool(x)
    after = torch.get_rng_state()
    assert not torch.equal(first, second)
    torch.manual_seed(5)
    assert torch.equal(pool(x), first)
    assert torch.equal(pool(x), second)
    # A call uses up the same randomness whatever the input and tile size.
    torch.manual_seed(5)
    small = kind(_simple(), traced=True, tile_size=7, **options)
    torch.manual_seed(5)
    small(x[..., :50]), small(x[:1])
    assert torch.equal(torch.get_rng_state(), after)


def test_a_samples_mask_does_not_depend_on_the_batch_size_or_length() -> None:
    pool = cmpool.MaxPool(_simple(), traced=True, output_size=4, tile_size=16)
    x = torch.randn(3, 2, 100, dtype=torch.float64)
    lengths = torch.tensor([60, 60, 60])
    torch.manual_seed(5)
    expected = pool(x[..., :60])
    torch.manual_seed(5)
    torch.testing.assert_close(pool(x, lengths=lengths), expected)
    torch.manual_seed(5)
    torch.testing.assert_close(pool(x[:2, :, :60]), expected[:2])


def test_inactive_dropout_uses_no_randomness_and_needs_no_flag() -> None:
    x = torch.randn(2, 2, 100, dtype=torch.float64)
    body = _simple()
    expected = cmpool.functional.max_pool(body.eval(), x)
    state = torch.get_rng_state()
    assert torch.equal(cmpool.functional.max_pool(body, x, traced=True), expected)
    body.train()
    body[2].p = 0.0  # ty: ignore[invalid-assignment]
    assert torch.equal(cmpool.functional.max_pool(body, x), expected)
    assert torch.equal(cmpool.functional.max_pool(body, x, traced=True), expected)
    assert torch.equal(torch.get_rng_state(), state)


def test_mode_and_p_are_read_on_every_call() -> None:
    body = _simple()
    pool = cmpool.Reduce(body, traced=True, tile_size=16)
    x = torch.randn(2, 2, 100, dtype=torch.float64)

    def seeded(p: float) -> Tensor:
        body[2].p = p  # ty: ignore[invalid-assignment]
        torch.manual_seed(0)
        return pool(x)

    a, b = seeded(0.5), seeded(0.2)
    assert not torch.allclose(a, b)
    assert torch.equal(seeded(0.5), a)
    pool.eval()
    assert torch.equal(pool(x), pool(x))
    pool.train()
    assert torch.equal(seeded(0.5), a)
    # Everything dropped: only the last layer's bias is left.
    bias = body[3].bias
    assert isinstance(bias, Tensor)
    torch.testing.assert_close(seeded(1.0), bias.expand(2, 3))


def test_inference_with_dropout_on_varies_around_the_mean() -> None:
    """Monte Carlo dropout under no_grad; a linear body's mean over masks is its eval output."""
    torch.manual_seed(0)
    body = nn.Sequential(nn.Conv1d(2, 4, 3), nn.Dropout(0.5), nn.Conv1d(4, 3, 3)).double()
    pool = cmpool.Reduce(body, op="mean", traced=True, tile_size=16)
    x = torch.randn(1, 2, 40, dtype=torch.float64)
    with torch.no_grad():
        draws = torch.stack([pool(x) for _ in range(600)])
        expected = pool.eval()(x)
    error = draws.std(dim=0) / math.sqrt(len(draws))
    assert float(error.min()) > 0
    assert float(((draws.mean(dim=0) - expected) / error).abs().max()) < 5


def test_pool_inside_activation_checkpointing() -> None:
    pool = cmpool.MaxPool(_simple(), traced=True, tile_size=16)
    x = torch.randn(2, 2, 100, dtype=torch.float64)
    torch.manual_seed(5)
    expected = _gradients(pool(x), list(pool.parameters()))
    torch.manual_seed(5)
    y = checkpoint(pool, x, use_reentrant=False)
    torch.rand(3)
    for g, eg in zip(_gradients(y, list(pool.parameters())), expected, strict=True):
        torch.testing.assert_close(g, eg)


def test_pool_can_be_copied_and_its_state_dict_is_the_bodys() -> None:
    pool = cmpool.MaxPool(_simple(), traced=True, tile_size=16)
    keys = list(pool.state_dict())
    x = torch.randn(2, 2, 100, dtype=torch.float64)
    torch.manual_seed(5)
    y = pool(x)
    torch.manual_seed(5)
    assert torch.equal(copy.deepcopy(pool)(x), y)
    assert list(pool.state_dict()) == keys


################################################################################
# Together with other features
################################################################################


@pytest.mark.parametrize("mode", ["max", "top3", "grid", "mean", "attention"])
@pytest.mark.parametrize("name", ["1d-deep", "2d-padded"])
def test_stream_equals_the_pool(name: str, mode: str) -> None:
    ndim, body = _bodies()[name]
    x, lengths = _batch(ndim)
    options = dict(_MODES[mode])
    if options.get("op") == "attention":
        options["op"] = cmpool.AttentionPool(3).double()
    kind: Any = cmpool.Reduce if "op" in options else cmpool.MaxPool
    pool = kind(body, traced=True, tile_size=13, **options)
    torch.manual_seed(5)
    with torch.no_grad():
        expected = pool(x, lengths=lengths)
    torch.manual_seed(5)
    stream = pool.stream(lengths=lengths)
    for chunk in x.split(5, dim=2):
        stream.update(chunk)
    torch.testing.assert_close(stream.result(), expected, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(stream.result(), expected, rtol=1e-10, atol=1e-10)
    # Another stream draws other masks.
    other = pool.stream(lengths=lengths)
    other.update(x)
    assert not torch.allclose(other.result(), expected)


def test_stream_result_in_the_middle_of_the_input() -> None:
    pool = cmpool.MaxPool(_simple(), traced=True, tile_size=16)
    x = torch.randn(2, 2, 100, dtype=torch.float64)
    torch.manual_seed(5)
    stream = pool.stream()
    stream.update(x[..., :41])
    middle = stream.result()
    stream.update(x[..., 41:])
    for got, end in ((middle, 41), (stream.result(), 100)):
        torch.manual_seed(5)
        torch.testing.assert_close(got, pool(x[..., :end]))


@pytest.mark.parametrize("mode", ["max", "grid-tiles", "mean"])
@pytest.mark.parametrize("name", ["1d-deep", "2d-padded", "1d-called-twice"])
def test_verify_and_check_accept_active_dropout(name: str, mode: str) -> None:
    ndim, body = _bodies()[name]
    x, lengths = _batch(ndim)
    options = _MODES[mode]
    kind: Any = cmpool.Reduce if "op" in options else cmpool.MaxPool
    pool = kind(body, traced=True, tile_size=13, **options)
    pool.check(x)
    x.requires_grad_()
    for _ in range(2):
        report = cmpool.verify(pool, x, lengths=lengths, atol=1e-9, rtol=1e-9)
        assert report.ok, report


@pytest.mark.parametrize("mode", ["max", "top3-tiles", "mean"])
def test_compiled_body_matches_eager_with_bounded_graphs(mode: str) -> None:
    """Neither the seed nor a tile's position may be compiled in."""
    torch.compiler.reset()
    counter = CompileCounter()
    options = _MODES[mode]
    kind: Any = cmpool.Reduce if "op" in options else cmpool.MaxPool
    body = _bodies()["1d-deep"][1]
    pool = kind(body, traced=True, tile_size=40, compile_options={"backend": counter}, **options)
    eager = kind(body, traced=True, tile_size=40, compile_options=False, **options)
    for n in [30, 33, 50, 100, 333, 1000]:
        x = torch.randn(2, 2, n, dtype=torch.float64)
        results = []
        for p in (pool, eager):
            torch.manual_seed(n)
            y = p(x, lengths=torch.tensor([n, n // 2 + 10]))
            results.append([y.detach(), *_gradients(y, list(body.parameters()))])
        for a, b in zip(*results, strict=True):
            torch.testing.assert_close(a, b)
    assert counter.frame_count == (2 if mode == "max" else 1)


@pytest.mark.parametrize("name", ["1d-deep", "1d-alpha"])
@pytest.mark.parametrize("mode", ["max", "max-tiles", "mean"])
def test_float32_matches_float64(name: str, mode: str) -> None:
    """The other tests use float64, for which dropout takes a different path."""
    options = _MODES[mode]
    pool: Any = cmpool.functional.reduce if "op" in options else cmpool.functional.max_pool
    body = _bodies()[name][1]
    x, lengths = _batch(1)
    results = []
    for dtype in (torch.float32, torch.float64):
        module = copy.deepcopy(body).to(dtype)
        torch.manual_seed(5)
        y = pool(module, x.to(dtype), traced=True, lengths=lengths, tile_size=13, **options)
        grads = _gradients(y, list(module.parameters()))
        results.append([t.detach().double() for t in (y, *grads)])
    for a, b in zip(*results, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-4)


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_inductor_matches_eager(device: str) -> None:
    body = _bodies()["2d-padded"][1].to(device)
    x, lengths = _batch(2)
    results = []
    for compile_options in ({}, False):
        torch.manual_seed(3)
        y = cmpool.functional.max_pool(body, x, traced=True, k=2, tile_size=13, lengths=lengths,
                                       compile_options=compile_options)  # fmt: skip
        results.append([y.detach(), *_gradients(y, list(body.parameters()))])
    for a, b in zip(*results, strict=True):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("mode", ["max", "max-tiles", "mean"])
def test_autocast_bf16_keeps_the_masks(mode: str) -> None:
    options = _MODES[mode]
    kind: Any = cmpool.Reduce if "op" in options else cmpool.MaxPool
    pool = kind(_simple().float(), traced=True, tile_size=16, **options)
    x = torch.randn(2, 2, 100)
    torch.manual_seed(5)
    expected = pool(x)
    torch.manual_seed(5)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = pool(x)
    torch.testing.assert_close(y.float(), expected, rtol=0.05, atol=0.05)
    for g in _gradients(y, list(pool.parameters())):
        assert g.isfinite().all()


################################################################################
# Rejected
################################################################################


@pytest.mark.parametrize("pool", [cmpool.functional.max_pool, cmpool.functional.reduce])
def test_active_dropout_without_traced_raises(pool: Any) -> None:
    with pytest.raises(ValueError, match=r"body\.2 \(Dropout\) is in train mode.*traced=True"):
        pool(_simple(), torch.randn(2, 2, 40, dtype=torch.float64))


@cmpool.local(receptive_field=3)
class _Declared(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(2, 2, 3)
        self.drop = nn.Dropout(0.5)

    def forward(self, x: Tensor) -> Tensor:
        return self.drop(self.conv(x))


def test_active_dropout_that_cmpool_cannot_see_raises() -> None:
    x = torch.randn(2, 2, 40)
    body = nn.Sequential(_Declared(), nn.Dropout(0.1))
    with pytest.raises(ValueError, match=r"body\.0\.drop \(Dropout\) is in train mode.*local"):
        cmpool.functional.max_pool(body, x, traced=True)
    body[0].eval()
    cmpool.functional.max_pool(body, x, traced=True)


@pytest.mark.parametrize("traced", [False, True])
def test_batchnorm_in_train_mode_still_raises(traced: bool) -> None:
    body = nn.Sequential(nn.Conv1d(2, 2, 3), nn.BatchNorm1d(2), nn.Dropout(0.1))
    with pytest.raises(ValueError, match=r"body\.1 \(BatchNorm1d\) is in train mode"):
        cmpool.functional.max_pool(body, torch.randn(2, 2, 40), traced=traced)


def test_functional_dropout_still_raises() -> None:
    class Body(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return F.dropout(x, 0.1, training=self.training)

    with pytest.raises(ValueError, match="functional dropout"):
        cmpool.functional.max_pool(Body(), torch.randn(2, 2, 40), traced=True)


def test_hooks_on_active_dropout_raise() -> None:
    """cmpool computes the dropout itself, so they would not run."""
    body = _simple()
    x = torch.randn(2, 2, 40, dtype=torch.float64)
    calls = []
    handle = body[2].register_forward_hook(lambda *args: calls.append(1))
    with pytest.raises(ValueError, match=r"body\.2 \(Dropout\) has forward hooks"):
        cmpool.functional.max_pool(body, x, traced=True)
    body.eval()
    cmpool.functional.max_pool(body, x, traced=True)
    assert calls
    handle.remove()
    cmpool.functional.max_pool(body.train(), x, traced=True)


def test_channelwise_dropout_needs_channels_first() -> None:
    """On another layout torch would drop something else than channels."""

    class Body(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.drop = nn.Dropout1d(0.5)

        def forward(self, x: Tensor) -> Tensor:
            return self.drop(x.permute(0, 2, 1)).permute(0, 2, 1)

    body, x = Body(), torch.randn(2, 2, 40)
    geometry = Geometry(1)
    cmpool.functional.max_pool(body.eval(), x, geometry=geometry, traced=True)
    with pytest.raises(ValueError, match=r"body\.drop \(Dropout1d\) .*channels-first"):
        cmpool.functional.max_pool(body.train(), x, geometry=geometry, traced=True)


################################################################################
# GPU
################################################################################


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["max", "max-tiles", "mean"])
def test_gpu_uses_the_same_masks_as_the_cpu(mode: str) -> None:
    options = _MODES[mode]
    pool: Any = cmpool.functional.reduce if "op" in options else cmpool.functional.max_pool
    body = _bodies()["2d-padded"][1]
    x, lengths = _batch(2)
    results = []
    for device in ("cpu", "cuda"):
        module = copy.deepcopy(body).to(device)
        torch.manual_seed(5)
        y = pool(module, x, traced=True, lengths=lengths, tile_size=13, **options)
        grads = _gradients(y, list(module.parameters()))
        results.append([y.detach().cpu(), *(g.cpu() for g in grads)])
    for a, b in zip(*results, strict=True):
        torch.testing.assert_close(a, b)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["max", "max-tiles", "mean"])
def test_memory_is_flat_and_syncs_do_not_grow(mode: str, monkeypatch) -> None:
    options = _MODES[mode]
    pool: Any = cmpool.functional.reduce if "op" in options else cmpool.functional.max_pool
    torch.manual_seed(0)
    body = nn.Sequential(
        nn.Conv1d(4, 32, 8, stride=4), nn.ReLU(), nn.Dropout(0.5), nn.Conv1d(32, 64, 3)
    ).cuda()

    def run(n: int) -> None:
        x = torch.randn(2, 4, n).pin_memory()
        body.zero_grad(set_to_none=True)
        pool(body, x, traced=True, tile_size=8192, **options).sum().backward()
        torch.cuda.synchronize()

    def peak(n: int) -> int:
        body.zero_grad(set_to_none=True)
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        run(n)
        return torch.cuda.max_memory_allocated() - base

    def syncs(n: int) -> int:
        count = 0

        def record(*args: Any, **kwargs: Any) -> None:  # only syncs from cmpool's own code
            nonlocal count
            count += any("src/cmpool" in f.filename for f in traceback.extract_stack())

        with warnings.catch_warnings():
            warnings.simplefilter("always")
            monkeypatch.setattr(warnings, "showwarning", record)
            torch.cuda.set_sync_debug_mode("warn")
            try:
                run(n)
            finally:
                torch.cuda.set_sync_debug_mode(0)
        return count

    run(100_000)  # warm up allocator and cuDNN
    small, large = peak(200_000), peak(1_600_000)
    assert large / small < 1.1, (small, large)
    assert syncs(200_000) == syncs(40_000)


@pytest.mark.parametrize("inplace", [False, True])
def test_dropout_of_everything(inplace: bool) -> None:
    body = nn.Sequential(nn.Conv1d(2, 3, 3), nn.Dropout(1.0, inplace=inplace))
    values = cmpool.MaxPool(body, traced=True, tile_size=10)(torch.randn(2, 2, 40))
    assert (values == 0).all()


@pytest.mark.gpu
def test_verify_when_only_unused_layers_have_parameters() -> None:
    """The reference must run on the pool's device, not on that of the input."""

    class Body(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.unused = nn.Linear(4, 4)
            self.drop = nn.Dropout(0.5)

        def forward(self, x: Tensor) -> Tensor:
            return self.drop(x)

    geometry = cmpool.Geometry((1,), (1,))
    pool = cmpool.Reduce(Body().cuda(), op="sum", geometry=geometry, traced=True)
    x = torch.randn(2, 4, 9, dtype=torch.float64)
    assert cmpool.verify(pool, x).ok
