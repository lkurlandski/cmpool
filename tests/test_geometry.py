"""Tests for the torch-free geometry module.

The ground truth is a brute-force simulation: each layer is applied to a list
of dependency sets (which input positions each position depends on).
"""

from __future__ import annotations

import ast
import itertools
from dataclasses import dataclass
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from cmpool._geometry import Geometry
from cmpool._geometry import TilePlan

# ----------------------------------------------------- brute-force simulation


@dataclass(frozen=True)
class Conv:
    k: int
    s: int
    d: int

    def geometry(self) -> Geometry:
        return Geometry.conv(self.k, self.s, self.d)

    def apply(self, deps: list[frozenset[int]]) -> list[frozenset[int]]:
        span = (self.k - 1) * self.d + 1
        if len(deps) < span:
            return []
        n = (len(deps) - span) // self.s + 1
        return [
            frozenset().union(*(deps[j * self.s + t * self.d] for t in range(self.k)))
            for j in range(n)
        ]


@dataclass(frozen=True)
class Crop:
    a: int
    b: int

    def geometry(self) -> Geometry:
        return Geometry.crop(self.a, self.b)

    def apply(self, deps: list[frozenset[int]]) -> list[frozenset[int]]:
        if len(deps) - self.a - self.b < 1:
            return []
        return deps[self.a : len(deps) - self.b]


Layer = Conv | Crop

layers_st = st.lists(
    st.one_of(
        st.builds(
            Conv,
            k=st.integers(1, 5),
            s=st.integers(1, 4),
            d=st.integers(1, 3),
        ),
        st.builds(Crop, a=st.integers(0, 3), b=st.integers(0, 3)),
    ),
    min_size=1,
    max_size=4,
)


def simulate(layers: list[Layer], n: int) -> list[frozenset[int]]:
    deps = [frozenset({i}) for i in range(n)]
    for layer in layers:
        deps = layer.apply(deps)
    return deps


def chain(layers: list[Layer]) -> Geometry:
    return Geometry.chain([layer.geometry() for layer in layers])


# ------------------------------------------------------------ composition


@given(layers=layers_st, n=st.integers(1, 200))
def test_num_outputs_matches_simulation(layers: list[Layer], n: int) -> None:
    assert chain(layers).num_outputs(n) == (len(simulate(layers, n)),)


@given(layers=layers_st, n=st.integers(1, 200))
def test_dependencies_lie_inside_window(layers: list[Layer], n: int) -> None:
    g = chain(layers)
    for p, deps in enumerate(simulate(layers, n)):
        (window,) = g.input_window(p)
        assert deps <= set(range(window.start, window.stop))


@given(layers=layers_st)
def test_window_is_tight(layers: list[Layer]) -> None:
    """An input of exactly R gives one output; R - 1 gives none."""
    g = chain(layers)
    (r,) = g.receptive_field
    assert len(simulate(layers, r)) == 1
    assert len(simulate(layers, r - 1)) == 0


@given(layers=layers_st, n=st.integers(1, 200))
def test_crop_commutation(layers: list[Layer], n: int) -> None:
    """Running on output p's window reproduces p's dependencies, shifted."""
    g = chain(layers)
    for p, deps in enumerate(simulate(layers, n)):
        (window,) = g.input_window(p)
        (local,) = simulate(layers, window.stop - window.start)
        assert {i + window.start for i in local} == deps


@given(layers=layers_st, n_out=st.integers(1, 50))
def test_input_extent_inverts_num_outputs(layers: list[Layer], n_out: int) -> None:
    g = chain(layers)
    (extent,) = g.input_extent(n_out)
    assert g.num_outputs(extent) == (n_out,)
    assert g.num_outputs(extent - 1) == (n_out - 1,)


def test_residual_crop_matches_conv() -> None:
    """D24: a skip cropped by 1 per side has the geometry of a k=3 conv."""
    assert Geometry.crop(1, 1) == Geometry.conv(3)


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
        Geometry.conv(3).then(Geometry.identity(2))
    with pytest.raises(ValueError):
        Geometry.conv(3).input_range(2, 2)


# -------------------------------------------------------------------- tiling

geom_st = st.integers(1, 3).flatmap(
    lambda nd: st.builds(
        Geometry,
        st.tuples(*[st.integers(1, 9)] * nd),
        st.tuples(*[st.integers(1, 4)] * nd),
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
        # The input box is exactly the hull of the tile's output windows.
        first = g.input_window(t.out_start)
        last = g.input_window(tuple(b - 1 for b in t.out_stop))
        assert t.in_start == tuple(w.start for w in first)
        assert t.in_stop == tuple(w.stop for w in last)
        assert all(b <= n for b, n in zip(t.in_stop, size, strict=True))


@given(g=geom_st, data=st.data())
def test_outputs_per_tile_rounds_down(g: Geometry, data: st.DataObject) -> None:
    tile = data.draw(st.tuples(*[st.integers(1, 60)] * g.ndim))
    per = g.outputs_per_tile(tile)
    for p, t, r, s in zip(per, tile, g.receptive_field, g.stride, strict=True):
        assert p == ((t - r) // s + 1 if t >= r else 1)
    # The input extent of a full tile never exceeds the request unless one output
    # alone is larger than the request.
    for e, t, r in zip(g.input_extent(per), tile, g.receptive_field, strict=True):
        assert e <= max(t, r)


def test_empty_plan() -> None:
    plan = TilePlan(Geometry.conv(5), 3, 10)
    assert plan.num_outputs == (0,)
    assert len(plan) == 0
    assert list(plan) == []


# --------------------------------------------------------- framework-free


def test_geometry_does_not_import_torch() -> None:
    """D2: _geometry.py must stay torch-free."""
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
