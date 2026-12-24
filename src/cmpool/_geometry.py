"""
Framework-free geometry: receptive fields, strides, padding, windows and tiling.

Must not import torch. All values are tuples with one entry per spatial dim.

Output position p reads the input window
[stride * p - pad_left, stride * p - pad_left + receptive_field), clipped to the
input. Positions outside the input are padding: a padded layer adds them at
the edges of whatever it is given, so a tile's input slice starts on the stride
grid and its outputs next to artificial edges are dropped (`input_slice`).
"""

from __future__ import annotations

import itertools
import operator
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "Geometry",
    "Tile",
    "TilePlan",
    "as_int",
    "compose",
    "crop",
    "identity",
    "input_extent",
    "input_range",
    "input_slice",
    "merge_branches",
    "outputs_per_tile",
]


def as_int(value: object) -> int | None:
    """
    `value` as an int if it is one (NumPy's included, bool not), else None.
    """
    if isinstance(value, bool):
        return None
    try:
        return operator.index(value)  # ty: ignore[invalid-argument-type]
    except TypeError:
        return None


def _as_tuple(value: int | Sequence[int], ndim: int | None, name: str) -> tuple[int, ...]:
    one = as_int(value)
    if one is not None:
        return (one,) * (1 if ndim is None else ndim)
    if not isinstance(value, Iterable):
        raise TypeError(f"{name} must be an int or a sequence of ints, got {value!r}.")
    entries = tuple(value)
    if ndim is not None and len(entries) != ndim:
        raise ValueError(f"{name} has {len(entries)} dims, expected {ndim}.")
    out = tuple(n for n in map(as_int, entries) if n is not None)
    if len(out) != len(entries):
        raise TypeError(f"{name} must contain ints, got {entries!r}.")
    return out


################################################################################
# Geometry
################################################################################


@dataclass(frozen=True)
class Geometry:
    """
    Receptive field, total stride and total padding of a body, per spatial dim.

    Args:
        receptive_field: Receptive field per spatial dim (an int means 1D).
        stride: Total stride per spatial dim (an int is broadcast).
        padding: Total (left, right) padding per spatial dim, in input elements.
            An int is broadcast to both sides of every dim; a sequence gives one
            int (both sides) or one (left, right) pair per dim.
        min_size: Shortest input per dim that has an output. Defaults to the
            shortest input one layer with this geometry accepts; a chain of
            layers can need more (`Geometry.chain` computes it).
    """

    receptive_field: tuple[int, ...]
    stride: tuple[int, ...]
    padding: tuple[tuple[int, int], ...]
    min_size: tuple[int, ...]

    def __init__(
        self,
        receptive_field: int | Sequence[int],
        stride: int | Sequence[int] = 1,
        padding: int | Sequence[int | tuple[int, int]] = 0,
        min_size: int | Sequence[int] | None = None,
    ) -> None:
        rf = _as_tuple(receptive_field, None, "receptive_field")
        st = _as_tuple(stride, len(rf), "stride")
        if len(rf) == 0:
            raise ValueError("Geometry needs at least one spatial dim.")
        if min(rf) < 1 or min(st) < 1:
            raise ValueError(f"receptive_field and stride must be >= 1, got {rf} and {st}.")
        pad = _as_pairs(padding, len(rf))
        shortest = tuple(max(1, r - a - b) for r, (a, b) in zip(rf, pad, strict=True))
        ms = shortest if min_size is None else _as_tuple(min_size, len(rf), "min_size")
        if any(m < lo for m, lo in zip(ms, shortest, strict=True)):
            raise ValueError(f"min_size must be at least {shortest} for this geometry, got {ms}.")
        object.__setattr__(self, "receptive_field", rf)
        object.__setattr__(self, "stride", st)
        object.__setattr__(self, "padding", pad)
        object.__setattr__(self, "min_size", ms)

    def __repr__(self) -> str:
        parts = [f"receptive_field={self.receptive_field}", f"stride={self.stride}"]
        if self.padded:
            parts.append(f"padding={self.padding}")
        if self.min_size != self.receptive_field:
            parts.append(f"min_size={self.min_size}")
        return f"Geometry({', '.join(parts)})"

    @property
    def ndim(self) -> int:
        return len(self.receptive_field)

    @property
    def padded(self) -> bool:
        return any(a or b for a, b in self.padding)

    @classmethod
    def conv(
        cls,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] = 1,
        dilation: int | Sequence[int] = 1,
        padding: int | Sequence[int | tuple[int, int]] = 0,
        *,
        ceil_mode: bool = False,
        ndim: int | None = None,
    ) -> Geometry:
        """
        Geometry of one conv or local pooling layer, as torch defines it.

        `ceil_mode` (pools) keeps a last window that overhangs the right edge as
        long as it starts inside the input or the left padding. That is the same
        as a different right padding, which is how it is stored.
        """
        k = _as_tuple(kernel_size, ndim, "kernel_size")
        s = _as_tuple(stride, len(k), "stride")
        d = _as_tuple(dilation, len(k), "dilation")
        if min(k) < 1 or min(d) < 1:
            raise ValueError(f"kernel_size and dilation must be >= 1, got {k} and {d}.")
        rf = tuple((ki - 1) * di + 1 for ki, di in zip(k, d, strict=True))
        pad = _as_pairs(padding, len(k))
        if ceil_mode:
            if any(2 * max(a, b) > r for (a, b), r in zip(pad, rf, strict=True)):
                raise ValueError(
                    f"ceil_mode needs padding <= half the kernel (as torch's pools), got {pad}."
                )
            # NOTE: with that bound only the one extra ceil window can start
            # past the input, so torch's single "drop the last window" check
            # and the rule below agree.
            # Kept windows start at t*s - left with t*s <= n + left - 1 (starts
            # inside) and t*s <= n + left + right - r + s - 1 (torch's ceil).
            pad = tuple(
                (a, min(r - 1, b + si - 1)) for (a, b), r, si in zip(pad, rf, s, strict=True)
            )
        return cls(rf, s, pad)

    @classmethod
    def chain(cls, layers: Sequence[Geometry]) -> Geometry:
        """
        Compose layers in order, first layer first.
        """
        if not layers:
            raise ValueError("chain needs at least one layer.")
        out = layers[0]
        for layer in layers[1:]:
            out = compose(out, layer)
        return out

    def num_outputs(self, input_size: int | Sequence[int]) -> tuple[int, ...]:
        """
        Number of output positions per dim for an input of `input_size`.
        """
        n = _as_tuple(input_size, self.ndim, "input_size")
        return tuple(
            (ni + self._shift(d)) // self.stride[d] if ni >= self.min_size[d] else 0
            for d, ni in enumerate(n)
        )

    def input_window(self, output_index: int | Sequence[int]) -> tuple[slice, ...]:
        """
        Input slices read by one output position. The start is clipped at 0
        (the rest of the window is padding); slicing clips the stop.
        """
        p = _as_tuple(output_index, self.ndim, "output_index")
        stop = tuple(pi + 1 for pi in p)
        return tuple(slice(max(0, a), b) for a, b in input_range(self, p, stop))

    def _shift(self, d: int) -> int:
        """
        A in num_outputs = floor((n + A) / stride), for dim d.
        """
        (left, right), r, s = self.padding[d], self.receptive_field[d], self.stride[d]
        return left + right - r + s

    def _slack(self, d: int) -> int:
        """
        How far a slice starts before the first window: the left padding rounded
        up to the stride grid, minus the left padding.
        """
        left, s = self.padding[d][0], self.stride[d]
        return -(-left // s) * s - left


################################################################################
# Internal geometry operations (static analysis, tiling)
################################################################################


def identity(ndim: int) -> Geometry:
    """
    Geometry of a pointwise op.
    """
    return Geometry((1,) * ndim, (1,) * ndim)


def crop(
    left: int | Sequence[int], right: int | Sequence[int], *, ndim: int | None = None
) -> Geometry:
    """
    Geometry of a constant crop x[..., left : N - right], which acts like a
    stride-1 kernel of size left + right + 1.
    """
    a = _as_tuple(left, ndim, "left")
    b = _as_tuple(right, len(a), "right")
    if min(a) < 0 or min(b) < 0:
        raise ValueError(f"Crop amounts must be >= 0, got {a} and {b}.")
    return Geometry(tuple(ai + bi + 1 for ai, bi in zip(a, b, strict=True)), 1)


def compose(first: Geometry, second: Geometry) -> Geometry:
    """
    Geometry of `second` applied after `first`.
    """
    _check_ndim(first, second)
    rf, st, pad, ms = [], [], [], []
    for d in range(first.ndim):
        s1 = first.stride[d]
        rf.append(first.receptive_field[d] + (second.receptive_field[d] - 1) * s1)
        st.append(s1 * second.stride[d])
        (a1, b1), (a2, b2) = first.padding[d], second.padding[d]
        pad.append((a1 + a2 * s1, b1 + b2 * s1))
        # Shortest input whose output reaches second's min_size:
        # floor((n + A) / s1) >= m  <=>  n >= m * s1 - A.
        ms.append(max(first.min_size[d], second.min_size[d] * s1 - first._shift(d)))
    return Geometry(rf, st, pad, ms)


def merge_branches(a: Geometry, b: Geometry) -> Geometry:
    """
    Geometry of two branches merged position by position (add, cat over
    channels).

    Raises:
        ValueError: If the branches have different output grids (stride, or
            number of outputs for some input size).
    """
    _check_ndim(a, b)
    if a.stride != b.stride or any(a._shift(d) != b._shift(d) for d in range(a.ndim)):
        raise ValueError(f"Branches have different output grids: {a} and {b}.")
    # The merged window is the hull of both windows.
    pad = tuple(
        (max(a1, a2), max(b1, b2)) for (a1, b1), (a2, b2) in zip(a.padding, b.padding, strict=True)
    )
    rf = tuple(
        max(r1 - a1, r2 - a2) + left
        for r1, (a1, _), r2, (a2, _), (left, _) in zip(
            a.receptive_field, a.padding, b.receptive_field, b.padding, pad, strict=True
        )
    )
    ms = tuple(max(m1, m2) for m1, m2 in zip(a.min_size, b.min_size, strict=True))
    return Geometry(rf, a.stride, pad, ms)


def input_range(
    geometry: Geometry, out_start: int | Sequence[int], out_stop: int | Sequence[int]
) -> tuple[tuple[int, int], ...]:
    """
    Input (start, stop) per dim read by the outputs [out_start, out_stop),
    not clipped to the input (padding lies outside it).
    Requires 0 <= out_start < out_stop in every dim.
    """
    a = _as_tuple(out_start, geometry.ndim, "out_start")
    b = _as_tuple(out_stop, geometry.ndim, "out_stop")
    out = []
    for ai, bi, r, s, (left, _) in zip(
        a, b, geometry.receptive_field, geometry.stride, geometry.padding, strict=True
    ):
        if ai < 0 or bi <= ai:
            raise ValueError(f"Need 0 <= out_start < out_stop, got [{ai}, {bi}).")
        out.append((s * ai - left, s * (bi - 1) - left + r))
    return tuple(out)


def input_slice(
    geometry: Geometry, out_start: int | Sequence[int], out_stop: int | Sequence[int]
) -> tuple[tuple[int, int], ...]:
    """
    Input (start, stop) per dim to run the body on for the outputs
    [out_start, out_stop): the hull of their windows, with the start moved
    down onto the stride grid and clipped at 0.

    The body's output on such a slice holds global output
    `q + start // stride` at index `q`. Outputs whose windows reach past the
    slice's start (when it is not 0) or stop (when it is not the input's
    end) see padding the full input does not have, so the caller keeps only
    [out_start, out_stop).
    """
    rng = input_range(geometry, out_start, out_stop)
    return tuple((max(0, a - geometry._slack(d)), b) for d, (a, b) in enumerate(rng))


def input_extent(geometry: Geometry, num_outputs: int | Sequence[int]) -> tuple[int, ...]:
    """
    Input size per dim of a slice for `num_outputs` (>= 1) consecutive
    outputs that does not start at 0 (`input_slice`). Every such slice has
    this size, so the body sees one shape. For an unpadded body it is the
    input size that yields exactly `num_outputs`.
    """
    n = _as_tuple(num_outputs, geometry.ndim, "num_outputs")
    if min(n) < 1:
        raise ValueError(f"num_outputs must be >= 1, got {n}.")
    return tuple(
        s * (ni - 1) + r + geometry._slack(d)
        for d, (ni, r, s) in enumerate(
            zip(n, geometry.receptive_field, geometry.stride, strict=True)
        )
    )


def outputs_per_tile(geometry: Geometry, tile_size: int | Sequence[int]) -> tuple[int, ...]:
    """
    Output positions per tile for a tile of `tile_size` input elements per
    dim, rounded down to whole outputs (`input_extent`) but at least one.
    """
    t = _as_tuple(tile_size, geometry.ndim, "tile_size")
    if min(t) < 1:
        raise ValueError(f"tile_size must be >= 1, got {t}.")
    one = input_extent(geometry, (1,) * geometry.ndim)
    return tuple(
        max(1, (ti - e) // s + 1) for ti, e, s in zip(t, one, geometry.stride, strict=True)
    )


def _check_ndim(a: Geometry, b: Geometry) -> None:
    if b.ndim != a.ndim:
        raise ValueError(f"Expected {a.ndim} spatial dims, got {b.ndim}.")


def _as_pairs(
    value: int | Sequence[int | tuple[int, int]], ndim: int
) -> tuple[tuple[int, int], ...]:
    if not isinstance(value, Iterable) or as_int(value) is not None:
        entries = [value] * ndim
    else:
        entries = list(value)
    if len(entries) != ndim:
        raise ValueError(f"padding has {len(entries)} dims, expected {ndim}.")
    pairs = []
    for e in entries:
        both = tuple(e) if isinstance(e, Iterable) and as_int(e) is None else (e, e)
        pair = tuple(n for n in map(as_int, both) if n is not None)
        if len(both) != 2 or len(pair) != 2:
            raise TypeError(f"padding entries must be ints or (left, right) pairs, got {e!r}.")
        if min(pair) < 0:
            raise ValueError(f"padding must be >= 0, got {e!r}.")
        pairs.append(pair)
    return tuple(pairs)


################################################################################
# Tiling
################################################################################


@dataclass(frozen=True)
class Tile:
    """
    A box of output positions and the input slice the body runs on for it.

    `out_start`/`out_stop` are clipped to the output grid. The input slice is
    `input_slice`: its stop can pass the input's end (the windows'
    right padding; an output can even read only padding), so callers cut it
    there.
    `out_offset` is where `out_start` sits in the body's output on the slice.
    `full_outputs` is the plan's constant outputs-per-tile; a clipped tile can
    be padded up to it so the body always sees one shape.
    """

    index: tuple[int, ...]
    out_start: tuple[int, ...]
    out_stop: tuple[int, ...]
    in_start: tuple[int, ...]
    in_stop: tuple[int, ...]
    out_offset: tuple[int, ...]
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
        tile_size: Tile size in input elements per dim.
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
        object.__setattr__(self, "outputs_per_tile", outputs_per_tile(geometry, tile_size))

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
        return input_extent(self.geometry, self.outputs_per_tile)

    def __len__(self) -> int:
        n = 1
        for g in self.grid:
            n *= g
        return n

    def __iter__(self) -> Iterator[Tile]:
        for band in range(self.grid[0]):
            yield from self.band(band)

    def band_start(self, band: int) -> int:
        """
        Input position along the first dim where the tiles of `band` start.
        """
        rest = self.geometry.ndim - 1
        start = band * self.outputs_per_tile[0]
        return input_slice(self.geometry, (start, *[0] * rest), (start + 1, *[1] * rest))[0][0]

    def band(self, band: int) -> Iterator[Tile]:
        """
        The tiles with index `band` along the first dim, in raster order. They
        all read the same input rows.
        """
        num_outputs = self.num_outputs
        per = self.outputs_per_tile
        for index in itertools.product((band,), *(range(g) for g in self.grid[1:])):
            out_start = tuple(i * t for i, t in zip(index, per, strict=True))
            out_stop = tuple(
                min(a + t, n) for a, t, n in zip(out_start, per, num_outputs, strict=True)
            )
            rng = input_slice(self.geometry, out_start, out_stop)
            in_start = tuple(a for a, _ in rng)
            yield Tile(
                index=index,
                out_start=out_start,
                out_stop=out_stop,
                in_start=in_start,
                in_stop=tuple(b for _, b in rng),
                out_offset=tuple(
                    o - a // s
                    for o, a, s in zip(out_start, in_start, self.geometry.stride, strict=True)
                ),
                full_outputs=per,
            )
