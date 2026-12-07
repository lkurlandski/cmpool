"""Tests of the shared runtime that the pools' equivalence tests do not pin down."""

from __future__ import annotations

from cmpool import Geometry
from cmpool._tiling import resolve_tile_size


def test_default_tile_size_grows_with_dims_and_halo() -> None:
    assert resolve_tile_size(Geometry(5, 2), None) == (2**19,)
    assert resolve_tile_size(Geometry((5, 5), (2, 2)), None) == (2048, 2048)
    assert resolve_tile_size(Geometry((5,) * 3, (2,) * 3), None) == (352,) * 3
    # A side is at least 4 halos (R - S) and at least R.
    assert resolve_tile_size(Geometry((1000, 5), (8, 2)), None) == (3968, 2048)
    assert resolve_tile_size(Geometry((400,) * 3, (400,) * 3), None) == (400,) * 3
    assert resolve_tile_size(Geometry(5, 2), 40) == 40
