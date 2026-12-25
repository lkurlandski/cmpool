"""Tests for the torch-free geometry module.

The ground truth is a brute-force simulation: each layer is applied to a list
of dependency sets (which input positions each position depends on).
"""

from __future__ import annotations

import ast
import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cmpool._geometry import Geometry
from cmpool._geometry import TilePlan
from cmpool._geometry import compose
from cmpool._geometry import crop
from cmpool._geometry import identity
from cmpool._geometry import input_extent
from cmpool._geometry import input_range
from cmpool._geometry import merge_branches
from cmpool._geometry import outputs_per_tile

# ----------------------------------------------------- brute-force simulation
#
# Each position holds the set of things it depends on: input indices, and one
# ("pad", layer, position) token per padding position it reads, named by the
# padding's global position at that layer. A run on an input slice then matches
# the run on the whole sample exactly when it saw the same inputs and the same
# padding. Input past the end of x is ("junk", i).
#
# `end` is the sample's valid length at a layer's input, in global positions. A
# padded layer replaces positions at or past it with padding first: the masks of
# the traced graph. The run on the whole sample needs no mask, but applies it as
# a no-op.

Deps = list[frozenset]


def _pad(path: str, position: int) -> frozenset:
    return frozenset({("pad", path, position)})


def _masked(x: Deps, offset: int, end: int, path: str) -> Deps:
    return [v if offset + i < end else _pad(path, offset + i) for i, v in enumerate(x)]


@dataclass(frozen=True)
class Conv:
    """A conv or pool as torch defines it (symmetric padding, ceil_mode)."""

    k: int
    s: int
    d: int
    p: int = 0
    ceil: bool = False

    def geometry(self) -> Geometry:
        return Geometry.conv(self.k, self.s, self.d, self.p, ceil_mode=self.ceil)

    def apply(self, x: Deps, offset: int, end: int, path: str) -> Deps:
        m, span = len(x), (self.k - 1) * self.d + 1
        top = m + 2 * self.p - span
        # torch's ceil_mode keeps a window that overhangs the end, even on an
        # input shorter than the kernel, unless it starts in the right padding.
        if self.ceil:
            n = -(-top // self.s) + 1
            if (n - 1) * self.s >= m + self.p:
                n -= 1
        else:
            n = top // self.s + 1 if top >= 0 else 0
        if m < 1 or n < 1:
            return []
        if self.geometry().padded:
            x = _masked(x, offset, end, path)
        assert offset % self.s == 0

        def at(i: int) -> frozenset:
            return x[i] if 0 <= i < m else _pad(path, offset + i)

        return [
            frozenset().union(*(at(j * self.s - self.p + t * self.d) for t in range(self.k)))
            for j in range(n)
        ]


@dataclass(frozen=True)
class Pad:
    """A constant pad, possibly asymmetric."""

    left: int
    right: int

    def geometry(self) -> Geometry:
        return Geometry.conv(1, padding=[(self.left, self.right)])

    def apply(self, x: Deps, offset: int, end: int, path: str) -> Deps:
        if not x:
            return []
        if self.geometry().padded:
            x = _masked(x, offset, end, path)
        m = len(x)
        return [
            x[j - self.left] if 0 <= j - self.left < m else _pad(path, offset + j - self.left)
            for j in range(m + self.left + self.right)
        ]


@dataclass(frozen=True)
class Crop:
    a: int
    b: int

    def geometry(self) -> Geometry:
        return crop(self.a, self.b)

    def apply(self, x: Deps, offset: int, end: int, path: str) -> Deps:
        if len(x) - self.a - self.b < 1:
            return []
        return x[self.a : len(x) - self.b]


@dataclass(frozen=True)
class Merge:
    """Two branches from the same input, merged position by position."""

    a: tuple
    b: tuple

    def geometry(self) -> Geometry:
        return merge_branches(chain(self.a), chain(self.b))

    def apply(self, x: Deps, offset: int, end: int, path: str) -> Deps:
        ya = run(list(self.a), x, offset, end, path + "a")
        yb = run(list(self.b), x, offset, end, path + "b")
        if not ya or not yb:
            return []
        assert len(ya) == len(yb)
        return [u | v for u, v in zip(ya, yb, strict=True)]


Layer = Conv | Pad | Crop | Merge


def run(layers: list[Layer], x: Deps, offset: int, end: int, path: str = "") -> Deps:
    """Run layers on a slice starting at global input position `offset`."""
    for i, layer in enumerate(layers):
        x = layer.apply(x, offset, end, f"{path}{i}.")
        if not x:
            return []
        g = layer.geometry()
        end = g.num_outputs(end)[0]
        offset //= g.stride[0]
    return x


def simulate(layers: list[Layer], n: int) -> Deps:
    return run(layers, [frozenset({i}) for i in range(n)], 0, n)


def chain(layers: Sequence[Layer]) -> Geometry:
    return Geometry.chain([layer.geometry() for layer in layers])


def _conv(k: int, s: int, d: int, p: int, ceil: bool) -> Conv:
    # torch's pools allow ceil_mode only with padding <= half the kernel.
    return Conv(k, s, d, p, ceil and 2 * p <= (k - 1) * d + 1)


simple_st = st.one_of(
    st.builds(
        _conv,
        k=st.integers(1, 5),
        s=st.integers(1, 4),
        d=st.integers(1, 3),
        p=st.integers(0, 3),
        ceil=st.booleans(),
    ),
    st.builds(Crop, a=st.integers(0, 3), b=st.integers(0, 3)),
    st.builds(Pad, left=st.integers(0, 3), right=st.integers(0, 3)),
)


@st.composite
def merge_st(draw: st.DrawFn) -> Merge:
    """A random branch and a partner with the same output grid (a residual block)."""
    a = draw(st.lists(simple_st, min_size=1, max_size=3))
    g = chain(a)
    (s,) = g.stride
    ((left, right),) = g.padding
    shift = left + right - g.receptive_field[0] + s
    k, p = draw(st.integers(1, 4)), draw(st.integers(0, 2))
    extra = shift - (2 * p - k + s)
    first = Pad(0, extra) if extra >= 0 else Crop(0, -extra)
    return Merge(tuple(a), (first, Conv(k, s, 1, p)))


layers_st = st.lists(st.one_of(simple_st, merge_st()), min_size=1, max_size=4)


# ------------------------------------------------------------ composition


@given(layers=layers_st, n=st.integers(1, 150))
def test_num_outputs_matches_simulation(layers: list[Layer], n: int) -> None:
    assert chain(layers).num_outputs(n) == (len(simulate(layers, n)),)


@given(layers=layers_st, n=st.integers(1, 150))
def test_dependencies_lie_inside_window(layers: list[Layer], n: int) -> None:
    g = chain(layers)
    for p, deps in enumerate(simulate(layers, n)):
        (window,) = g.input_window(p)
        assert {i for i in deps if isinstance(i, int)} <= set(range(window.start, window.stop))


@given(layers=layers_st)
def test_min_size_is_tight(layers: list[Layer]) -> None:
    g = chain(layers)
    (m,) = g.min_size
    assert len(simulate(layers, m)) >= 1
    assert m <= g.receptive_field[0]
    if m > 1:
        assert len(simulate(layers, m - 1)) == 0


@given(layers=layers_st, data=st.data())
def test_tiles_with_masks_match_whole_sample(layers: list[Layer], data: st.DataObject) -> None:
    """
    The exactness rule: running on each tile's slice, with masks at the sample's
    end and junk past the end of x, gives every valid output exactly as the run
    on the whole sample does. Tiles of one output are the recompute windows.
    """
    g = chain(layers)
    size = data.draw(st.integers(1, 120), label="size")  # x's length
    length = data.draw(st.integers(1, size), label="length")  # this sample's
    tile = data.draw(st.integers(1, 40), label="tile")
    whole = simulate(layers, length)
    plan = TilePlan(g, size, tile)
    (extent,) = plan.tile_input_extent
    (s,) = g.stride
    for t in plan:
        (a,), (b,), (offset,) = t.out_start, t.out_stop, t.out_offset
        (start,) = t.in_start
        assert start % s == 0
        x = [
            frozenset({i}) if i < size else frozenset({("junk", i)})
            for i in range(start, start + extent)
        ]
        y = run(layers, x, start, length)
        assert offset == a - start // s
        for j in range(a, min(b, len(whole))):
            assert y[j - a + offset] == whole[j]


@given(layers=layers_st, n_out=st.integers(1, 50))
def test_input_extent_inverts_num_outputs_without_padding(layers: list[Layer], n_out: int) -> None:
    g = chain(layers)
    if g.padded:
        return
    (extent,) = input_extent(g, n_out)
    assert g.num_outputs(extent) == (n_out,)
    assert g.num_outputs(extent - 1) == (n_out - 1,)


def test_residual_crop_matches_conv() -> None:
    """A skip cropped by 1 per side has the geometry of a k=3 conv."""
    assert crop(1, 1) == Geometry.conv(3)


def test_examples() -> None:
    malconv = Geometry.conv(512, 512)
    assert malconv == Geometry((512,), (512,))
    assert malconv.num_outputs(2048) == (4,)
    assert malconv.num_outputs(511) == (0,)
    g = Geometry.chain([Geometry.conv(3, 2), Geometry.conv(3)])
    assert g == Geometry((7,), (2,))
    assert g.input_window(2) == (slice(4, 11),)
    g2 = Geometry.conv((3, 5), (1, 2), ndim=2)
    assert g2 == Geometry((3, 5), (1, 2))
    assert g2.num_outputs((10, 10)) == (8, 3)


def test_padded_examples() -> None:
    # A ResNet basic block: two 3x3 p1 convs plus identity; and its downsampling
    # form, 3x3 s2 p1 then 3x3 p1, plus a 1x1 s2 skip.
    main = Geometry.chain([Geometry.conv(3, padding=1), Geometry.conv(3, padding=1)])
    block = merge_branches(main, identity(1))
    assert block == Geometry(5, 1, 2)
    assert block.num_outputs(10) == (10,)
    assert block.min_size == (1,)
    down = Geometry.chain([Geometry.conv(3, 2, padding=1), Geometry.conv(3, padding=1)])
    down = merge_branches(down, Geometry.conv(1, 2))
    assert down == Geometry(7, 2, 3)
    assert down.num_outputs(11) == (6,)
    # The stem of a ResNet: 7x7 s2 p3 conv, then a 3x3 s2 p1 max pool.
    stem = Geometry.chain([Geometry.conv(7, 2, padding=3), Geometry.conv(3, 2, padding=1)])
    assert stem.num_outputs(224) == (56,)
    assert stem == Geometry(11, 4, 5)
    assert stem.input_window(0) == (slice(0, 6),)
    assert input_range(stem, 0, 1) == ((-5, 6),)
    # "same" with an even kernel pads more on the right.
    assert Geometry.conv(4, padding=[(1, 2)]).num_outputs(9) == (9,)
    # ResNet-D shortcut: 2x2 s2 avg pool with ceil_mode keeps the odd last row.
    assert Geometry.conv(2, 2, ceil_mode=True).num_outputs(7) == (4,)
    assert Geometry.conv(3, 2, padding=1, ceil_mode=True).num_outputs(112) == (57,)
    assert repr(Geometry.conv(3)) == "Geometry(receptive_field=(3,), stride=(1,))"


def test_merge_needs_the_same_output_grid() -> None:
    with pytest.raises(ValueError, match="different output grids"):
        merge_branches(Geometry.conv(3), identity(1))
    with pytest.raises(ValueError, match="different output grids"):
        merge_branches(Geometry.conv(1, 2), identity(1))
    # Unpadded branches: same rule as before (same receptive field and stride).
    assert merge_branches(Geometry.conv(3), crop(1, 1)) == Geometry.conv(3)


@pytest.mark.parametrize("ceil_mode", [False, True])
@pytest.mark.parametrize("op", ["conv", "max", "avg"])
def test_conv_matches_torch_output_sizes(op: str, ceil_mode: bool) -> None:
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    if op == "conv" and ceil_mode:
        return
    for k, s, d, p, n in itertools.product(
        range(1, 5), range(1, 4), (1, 2), range(3), range(1, 25)
    ):
        span = (k - 1) * d + 1
        if op != "conv" and 2 * p > k:
            continue  # torch's pools need padding <= half the kernel
        if op == "avg" and d > 1:
            continue
        x = torch.zeros(1, 1, n)
        try:
            if op == "conv":
                y = F.conv1d(x, torch.zeros(1, 1, k), stride=s, padding=p, dilation=d)
            elif op == "max":
                y = F.max_pool1d(x, k, s, p, d, ceil_mode=ceil_mode)
            else:
                y = F.avg_pool1d(x, k, s, p, ceil_mode=ceil_mode)
            expected = y.shape[-1]
        except RuntimeError:
            expected = 0
        if op != "conv" and ceil_mode and 2 * p > span:
            continue
        g = Geometry.conv(k, s, d, p, ceil_mode=ceil_mode)
        assert g.num_outputs(n) == (expected,), (k, s, d, p, n)


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        Geometry((0,), (1,))
    with pytest.raises(ValueError):
        Geometry((3, 3), (1,))
    with pytest.raises(ValueError):
        Geometry(())
    with pytest.raises(TypeError):
        Geometry((3.0,), (1,))  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError):
        compose(Geometry.conv(3), identity(2))
    with pytest.raises(ValueError):
        input_range(Geometry.conv(3), 2, 2)
    with pytest.raises(ValueError):
        Geometry(3, 1, -1)
    with pytest.raises(ValueError):
        Geometry(3, 1, [(1, 2), (0, 0)])
    with pytest.raises(TypeError):
        Geometry(3, 1, [(1, 2, 3)])  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="min_size"):
        Geometry(5, 1, 0, min_size=4)
    with pytest.raises(ValueError, match="ceil_mode"):
        Geometry.conv(1, padding=1, ceil_mode=True)


# -------------------------------------------------------------------- tiling

geom_st = st.integers(1, 3).flatmap(
    lambda nd: st.builds(
        Geometry,
        st.tuples(*[st.integers(1, 9)] * nd),
        st.tuples(*[st.integers(1, 4)] * nd),
        st.lists(st.tuples(st.integers(0, 4), st.integers(0, 4)), min_size=nd, max_size=nd),
    )
)


@given(data=st.data(), g=geom_st)
def test_tile_plan_partitions_outputs(data: st.DataObject, g: Geometry) -> None:
    size = data.draw(st.tuples(*[st.integers(1, 40)] * g.ndim))
    tile = data.draw(st.tuples(*[st.integers(1, 30)] * g.ndim))
    plan = TilePlan(g, size, tile)
    tiles = list(plan)
    assert len(tiles) == len(plan)

    # Every output position is covered exactly once, in raster order of tiles.
    seen: list[tuple[int, ...]] = []
    for t in tiles:
        assert t.full_outputs == plan.outputs_per_tile
        assert all(0 < n <= f for n, f in zip(t.num_outputs, t.full_outputs, strict=True))
        seen += list(
            itertools.product(*(range(a, b) for a, b in zip(t.out_start, t.out_stop, strict=True)))
        )
    expected = list(itertools.product(*(range(n) for n in plan.num_outputs)))
    assert sorted(seen) == expected
    assert len(seen) == len(expected)
    assert [t.index for t in tiles] == sorted(t.index for t in tiles)

    for t in tiles:
        # The input slice is the hull of the tile's output windows, its start
        # moved down onto the stride grid (by less than one stride) or to 0.
        first = input_range(g, t.out_start, tuple(a + 1 for a in t.out_start))
        last = input_range(g, tuple(b - 1 for b in t.out_stop), t.out_stop)
        assert t.in_stop == tuple(b for _, b in last)
        extent = input_extent(g, t.num_outputs)
        for d, ((a, _), start, s) in enumerate(zip(first, t.in_start, g.stride, strict=True)):
            assert start % s == 0
            assert start == 0 or a - s < start <= a
            assert start == 0 or t.in_stop[d] - start == extent[d]
            assert t.out_offset[d] == t.out_start[d] - start // s
            assert start < size[d] or a >= size[d]  # or all its outputs read padding


@given(g=geom_st, data=st.data())
def test_outputs_per_tile_rounds_down(g: Geometry, data: st.DataObject) -> None:
    tile = data.draw(st.tuples(*[st.integers(1, 60)] * g.ndim))
    per = outputs_per_tile(g, tile)
    one = input_extent(g, (1,) * g.ndim)
    for p, t, e, s in zip(per, tile, one, g.stride, strict=True):
        assert p == ((t - e) // s + 1 if t >= e else 1)
    # The input extent of a full tile never exceeds the request unless one output
    # alone is larger than the request.
    for e, t, e1 in zip(input_extent(g, per), tile, one, strict=True):
        assert e <= max(t, e1)


def test_empty_plan() -> None:
    plan = TilePlan(Geometry.conv(5), 3, 10)
    assert plan.num_outputs == (0,)
    assert len(plan) == 0
    assert list(plan) == []


# --------------------------------------------------------- framework-free


def test_geometry_does_not_import_torch() -> None:
    """_geometry.py must stay torch-free."""
    src = Path(__file__).parents[1] / "src" / "cmpool" / "_geometry.py"
    tree = ast.parse(src.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        assert not any(n.split(".")[0] in {"torch", "numpy"} for n in names), names


@given(data=st.data(), ndim=st.integers(1, 3))
def test_bands_partition_the_plan_and_share_their_input_rows(data: st.DataObject, ndim) -> None:
    """Rows of a band, and full bands, do not depend on the input's size along the first dim."""

    def ints(low: int, high: int) -> tuple[int, ...]:
        return tuple(data.draw(st.integers(low, high)) for _ in range(ndim))

    receptive_field = ints(1, 6)
    padding = tuple((data.draw(st.integers(0, r)), data.draw(st.integers(0, r)))
                    for r in receptive_field)  # fmt: skip
    g = Geometry(receptive_field, ints(1, 8), padding)
    size = tuple(max(n, m) for n, m in zip(ints(1, 40), g.min_size, strict=True))
    tile_size = ints(1, 12)
    plan = TilePlan(g, size, tile_size)
    longer = TilePlan(g, (2**40, *size[1:]), tile_size)
    assert list(plan) == [tile for i in range(plan.grid[0]) for tile in plan.band(i)]
    for i in range(plan.grid[0]):
        band, stop = list(plan.band(i)), plan.band_start(i) + plan.tile_input_extent[0]
        assert {tile.in_start[0] for tile in band} == {plan.band_start(i)}
        assert all(tile.in_stop[0] <= stop for tile in band)
        if stop <= size[0]:
            assert band == list(longer.band(i))


def test_sizes_accept_numpy_ints_but_not_bools_or_fractions() -> None:
    n: Any = np.int64(3)
    stride: Any = [np.int32(2)]
    geometry = Geometry(n, stride=stride, padding=n, min_size=n)
    assert geometry == Geometry(3, 2, 3, 3)
    assert all(type(v) is int for v in (*geometry.receptive_field, *geometry.padding[0]))
    assert outputs_per_tile(Geometry(3), n) == (1,)
    for bad in (True, 3.0, [True], [3.0], "3"):
        with pytest.raises(TypeError, match="receptive_field must"):
            Geometry(bad)  # ty: ignore[invalid-argument-type]
        with pytest.raises(TypeError, match="padding entries"):
            Geometry(3, padding=bad)  # ty: ignore[invalid-argument-type]
