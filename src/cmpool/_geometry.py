"""
Framework-free geometry: receptive fields, strides, windows and tiling.

Must not import torch (D2). All values are tuples with one entry per spatial dim.

For an unpadded body (v1), output position p reads the input window
[stride * p, stride * p + receptive_field). `Geometry.input_range` is the only
place that maps outputs to inputs, so padding support (D28) changes it there.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "Geometry",
    "Tile",
    "TilePlan",
]


def _as_tuple(value: int | Sequence[int], ndim: int | None, name: str) -> tuple[int, ...]:
    if isinstance(value, int):
        return (value,) * (1 if ndim is None else ndim)
    out = tuple(value)
    if ndim is not None and len(out) != ndim:
        raise ValueError(f"{name} has {len(out)} dims, expected {ndim}.")
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in out):
        raise TypeError(f"{name} must contain ints, got {out!r}.")
    return out


################################################################################
# Geometry
################################################################################


@dataclass(frozen=True)
class Geometry:
    """
    Receptive field and total stride of a body, per spatial dim.

    Args:
        receptive_field: Receptive field per spatial dim (an int means 1D).
        stride: Total stride per spatial dim (an int is broadcast).
    """

    receptive_field: tuple[int, ...]
    stride: tuple[int, ...]

    def __init__(
        self, receptive_field: int | Sequence[int], stride: int | Sequence[int] = 1
    ) -> None:
        rf = _as_tuple(receptive_field, None, "receptive_field")
        st = _as_tuple(stride, len(rf), "stride")
        if len(rf) == 0:
            raise ValueError("Geometry needs at least one spatial dim.")
        if min(rf) < 1 or min(st) < 1:
            raise ValueError(f"receptive_field and stride must be >= 1, got {rf} and {st}.")
        object.__setattr__(self, "receptive_field", rf)
        object.__setattr__(self, "stride", st)

    @property
    def ndim(self) -> int:
        return len(self.receptive_field)

    @classmethod
    def identity(cls, ndim: int) -> Geometry:
        return cls((1,) * ndim, (1,) * ndim)

    @classmethod
    def conv(
        cls,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] = 1,
        dilation: int | Sequence[int] = 1,
        *,
        ndim: int | None = None,
    ) -> Geometry:
        """
        Geometry of one unpadded conv or local pooling layer.
        """
        k = _as_tuple(kernel_size, ndim, "kernel_size")
        s = _as_tuple(stride, len(k), "stride")
        d = _as_tuple(dilation, len(k), "dilation")
        if min(k) < 1 or min(d) < 1:
            raise ValueError(f"kernel_size and dilation must be >= 1, got {k} and {d}.")
        return cls(tuple((ki - 1) * di + 1 for ki, di in zip(k, d, strict=True)), s)

    @classmethod
    def crop(
        cls,
        left: int | Sequence[int],
        right: int | Sequence[int],
        *,
        ndim: int | None = None,
    ) -> Geometry:
        """
        Geometry of a constant crop x[..., left : N - right], which acts like a
        stride-1 kernel of size left + right + 1 (D24).
        """
        a = _as_tuple(left, ndim, "left")
        b = _as_tuple(right, len(a), "right")
        if min(a) < 0 or min(b) < 0:
            raise ValueError(f"Crop amounts must be >= 0, got {a} and {b}.")
        return cls(tuple(ai + bi + 1 for ai, bi in zip(a, b, strict=True)), 1)

    def then(self, other: Geometry) -> Geometry:
        """
        Geometry of `other` applied after `self`.
        """
        if other.ndim != self.ndim:
            raise ValueError(f"Expected {self.ndim} spatial dims, got {other.ndim}.")
        rf = []
        st = []
        for r1, s1, r2, s2 in zip(
            self.receptive_field, self.stride, other.receptive_field, other.stride, strict=True
        ):
            rf.append(r1 + (r2 - 1) * s1)
            st.append(s1 * s2)
        return Geometry(rf, st)

    @classmethod
    def chain(cls, layers: Sequence[Geometry]) -> Geometry:
        """
        Compose layers in order, first layer first.
        """
        if not layers:
            raise ValueError("chain needs at least one layer.")
        out = layers[0]
        for layer in layers[1:]:
            out = out.then(layer)
        return out

    def num_outputs(self, input_size: int | Sequence[int]) -> tuple[int, ...]:
        """
        Number of output positions per dim for an input of `input_size`.
        """
        n = _as_tuple(input_size, self.ndim, "input_size")
        return tuple(
            (ni - r) // s + 1 if ni >= r else 0
            for ni, r, s in zip(n, self.receptive_field, self.stride, strict=True)
        )

    def input_range(
        self,
        out_start: int | Sequence[int],
        out_stop: int | Sequence[int],
    ) -> tuple[tuple[int, int], ...]:
        """
        Input (start, stop) per dim read by the outputs [out_start, out_stop).
        Requires 0 <= out_start < out_stop in every dim.
        """
        a = _as_tuple(out_start, self.ndim, "out_start")
        b = _as_tuple(out_stop, self.ndim, "out_stop")
        out = []
        for ai, bi, r, s in zip(a, b, self.receptive_field, self.stride, strict=True):
            if ai < 0 or bi <= ai:
                raise ValueError(f"Need 0 <= out_start < out_stop, got [{ai}, {bi}).")
            out.append((s * ai, s * (bi - 1) + r))
        return tuple(out)

    def input_extent(self, num_outputs: int | Sequence[int]) -> tuple[int, ...]:
        """
        Input size per dim that yields exactly `num_outputs` (>= 1) outputs.
        """
        n = _as_tuple(num_outputs, self.ndim, "num_outputs")
        return tuple(stop - start for start, stop in self.input_range((0,) * self.ndim, n))

    def input_window(self, output_index: int | Sequence[int]) -> tuple[slice, ...]:
        """
        Input slices read by one output position.
        """
        p = _as_tuple(output_index, self.ndim, "output_index")
        stop = tuple(pi + 1 for pi in p)
        return tuple(slice(a, b) for a, b in self.input_range(p, stop))

    def outputs_per_tile(self, tile_size: int | Sequence[int]) -> tuple[int, ...]:
        """
        Output positions per tile for a tile of `tile_size` input elements per
        dim, rounded down to whole outputs but at least one.
        """
        t = _as_tuple(tile_size, self.ndim, "tile_size")
        if min(t) < 1:
            raise ValueError(f"tile_size must be >= 1, got {t}.")
        return tuple(max(1, n) for n in self.num_outputs(t))


################################################################################
# Tiling
################################################################################


@dataclass(frozen=True)
class Tile:
    """
    A box of output positions and the input box it reads.

    `out_start`/`out_stop` are clipped to the output grid, and the input box
    always lies inside the input. `full_outputs` is the plan's constant
    outputs-per-tile; a clipped tile can be padded up to it so the body always
    sees one shape.
    """

    index: tuple[int, ...]
    out_start: tuple[int, ...]
    out_stop: tuple[int, ...]
    in_start: tuple[int, ...]
    in_stop: tuple[int, ...]
    full_outputs: tuple[int, ...]

    @property
    def num_outputs(self) -> tuple[int, ...]:
        return tuple(b - a for a, b in zip(self.out_start, self.out_stop, strict=True))


@dataclass(frozen=True)
class TilePlan:
    """
    Raster-order partition of the output grid into tiles.

    Args:
        geometry: Body geometry.
        input_size: Input size per spatial dim.
        tile_size: Tile size in input elements per dim (D27).
    """

    geometry: Geometry
    input_size: tuple[int, ...]
    outputs_per_tile: tuple[int, ...]

    def __init__(
        self,
        geometry: Geometry,
        input_size: int | Sequence[int],
        tile_size: int | Sequence[int],
    ) -> None:
        object.__setattr__(self, "geometry", geometry)
        object.__setattr__(self, "input_size", _as_tuple(input_size, geometry.ndim, "input_size"))
        object.__setattr__(self, "outputs_per_tile", geometry.outputs_per_tile(tile_size))

    @property
    def num_outputs(self) -> tuple[int, ...]:
        return self.geometry.num_outputs(self.input_size)

    @property
    def grid(self) -> tuple[int, ...]:
        """
        Number of tiles per dim.
        """
        return tuple(
            -(-n // t) for n, t in zip(self.num_outputs, self.outputs_per_tile, strict=True)
        )

    @property
    def tile_input_extent(self) -> tuple[int, ...]:
        """
        Input size per dim of a full (unclipped) tile.
        """
        return self.geometry.input_extent(self.outputs_per_tile)

    def __len__(self) -> int:
        n = 1
        for g in self.grid:
            n *= g
        return n

    def __iter__(self) -> Iterator[Tile]:
        num_outputs = self.num_outputs
        per = self.outputs_per_tile
        for index in itertools.product(*(range(g) for g in self.grid)):
            out_start = tuple(i * t for i, t in zip(index, per, strict=True))
            out_stop = tuple(
                min(a + t, n) for a, t, n in zip(out_start, per, num_outputs, strict=True)
            )
            rng = self.geometry.input_range(out_start, out_stop)
            yield Tile(
                index=index,
                out_start=out_start,
                out_stop=out_stop,
                in_start=tuple(a for a, _ in rng),
                in_stop=tuple(b for _, b in rng),
                full_outputs=per,
            )
