"""
Fuzzing of the static analysis with random bodies.

Each body is a random program over the operations the analysis knows (branches,
layout changes, crops, padding, in-place ops) and some it must reject. The
analysis may reject any of them with a ValueError, but a body it accepts must
pool in tiles exactly like the naive reference.
"""

from __future__ import annotations

import itertools
import operator
import re
import warnings
from typing import Any

import pytest
import torch
from hypothesis import given
from hypothesis import note
from hypothesis import settings
from hypothesis import strategies as st
from test_operations import activations
from test_operations import pointwise
from torch import Tensor
from torch import nn
from torch.nn import functional as F

from cmpool import MaxPool
from cmpool import Reduce
from cmpool._analysis import Analysis
from cmpool._analysis import analyze
from cmpool._geometry import Geometry
from cmpool._reference import reference_max_pool
from cmpool._reference import reference_reduce
from cmpool.functional import max_pool
from cmpool.functional import reduce

_F = "F"  # a feature axis; "B" is the batch axis, and an int a spatial axis
_GLOBALS = {"torch": torch, "nn": nn, "F": F, "operator": operator}

# Everything the analysis allows elementwise, from its own tables.
_POINTWISE = [t.replace("{a}", "{h}") for ts in pointwise().values() for t in ts]
_POINTWISE_IN_PLACE = [
    t.replace("{a}", "{h}") for ts in pointwise(in_place=True).values() for t in ts
]
_ACTIVATIONS = activations()

_UNARY = [
    "torch.tanh({h})", "{h}.sigmoid()", "F.gelu({h})", "{h}.abs()", "-{h}", "{h} * 2 - 1",
    "{h}.clamp(-1, 1)", "torch.where({h} > 0, {h}, 0.1 * {h})", "{h}.masked_fill({h} < 0, 0.5)",
    "{h}.clone()", "{h}.double()", "F.leaky_relu({h})", "{h} / {h}.shape[{f}]",
]  # fmt: skip
_IN_PLACE = [
    "{h}.mul_(2)", "{h}.add_(1)", "F.leaky_relu({h}, inplace=True)", "{h}.tanh_()",
    "nn.functional.elu_({h})",
]  # fmt: skip
_ALONG = [
    "{h}.softmax({d})", "torch.log_softmax({h}, dim={d})", "F.normalize({h}, dim={d})",
    "{h}.cumsum({d})", "F.softmin({h}, dim={d})",
]  # fmt: skip
_REDUCE = [
    "{h}.sum({d})", "{h}.mean(dim={d})", "torch.amax({h}, {d})", "{h}.logsumexp({d})",
    "{h}.max({d})[0]", "torch.min({h}, dim={d})[0]", "{h}.median({d})[0]",
    "{h}.prod({d})", "torch.nansum({h}, ({d},))", "{h}.argmax({d}).double()",
]  # fmt: skip
_BINARY = [
    "{a} + {b}", "{a} * {b}", "torch.max({a}, {b})", "torch.maximum({a}, {b})", "{a} - {b}",
    "torch.lerp({a}, {b}, 0.3)", "torch.where({a} > {b}, {a}, {b})",
]  # fmt: skip


class _Program:
    """
    A random body as source code. Every line is run on a small input as it is
    added, and dropped if torch rejects it, so the finished body runs.

    Attributes:
        init: Lines that make the modules and parameters.
        lines: The lines of `forward`.
        axes: The labels of each value's axes, to pick sensible operations.
    """

    def __init__(self, draw: st.DrawFn, ndim: int, padded: bool, wild: bool) -> None:
        self.draw = draw
        self.ndim = ndim
        self.padded = padded
        self.wild = wild
        self.init: list[str] = []
        self.lines: list[str] = []
        self.written: list[set[str]] = []  # per line, the values it changed in place
        self.axes: dict[str, tuple] = {}
        self.root = nn.Module()
        size = (3, 4, *{1: (41,), 2: (23, 21), 3: (15, 14, 13)}[ndim])
        self.env: dict[str, Any] = {**_GLOBALS, "self": self.root, "h0": torch.randn(size).double()}
        self.axes["h0"] = ("B", _F, *range(ndim))

    def number(self, low: int, high: int) -> int:
        return self.draw(st.integers(low, high))

    def pick(self, options: Any) -> Any:
        return self.draw(st.sampled_from(options))

    def odd(self) -> bool:
        """Whether to do something that the analysis should reject."""
        return self.wild and self.number(0, 5) == 0

    def add(self, code: str, axes: tuple, assign: bool = True, init: str | None = None) -> bool:
        """Append `h<i> = code` (or just `code`), if it runs."""
        name = f"h{len(self.axes)}"
        line = f"{name} = {code}" if assign else code
        versions = {n: self.env[n]._version for n in self.axes}
        try:
            with torch.no_grad(), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if init is not None:
                    exec(init, self.env)
                exec(line, self.env)
        except (RuntimeError, IndexError, ValueError, TypeError):
            return False
        if assign:
            value = self.env[name]
            if not isinstance(value, Tensor) or value.dim() != len(axes) or 0 in value.shape:
                return False
            self.axes[name] = axes
        if init is not None:
            self.init.append(init)
        self.lines.append(line)
        self.written.append({n for n, v in versions.items() if self.env[n]._version != v})
        return True

    def dim(self, axes: tuple) -> int:
        """A feature axis (any axis, if odd), counted from either end."""
        features = [i for i, a in enumerate(axes) if a == _F]
        d = self.pick(range(len(axes)) if self.odd() or not features else features)
        return d - len(axes) if self.draw(st.booleans()) else d

    def step(self) -> None:
        # Later values more often, so that programs get deep.
        names = list(self.axes)
        h = self.pick(names[-3:] + names[-1:] * 2) if self.number(0, 4) else self.pick(names)
        axes = self.axes[h]
        if len(axes) < 2:
            return
        shape = tuple(self.env[h].shape)
        first = axes == ("B", _F, *range(self.ndim))
        kinds = ["unary", "in_place", "along", "reduce", "binary", "layout", "parts", "index",
                 "constant", "last", "elementwise", "activation"]  # fmt: skip
        if self.odd():
            kinds = ["state", "reduce_all"]
        if first:
            kinds += ["conv", "conv", "pool", "crop", "merge", "merge", "norm"]
        getattr(self, "_" + self.pick(kinds))(h, axes, shape)

    # -- operations on any layout --------------------------------------------------

    def _unary(self, h: str, axes: tuple, shape: tuple) -> None:
        f = self.dim(axes)
        if self.odd():
            f = 0
        self.add(self.pick(_UNARY).format(h=h, f=f), axes)

    def _in_place(self, h: str, axes: tuple, shape: tuple) -> None:
        others = [n for n, a in self.axes.items() if a == axes and self.env[n].shape == shape]
        code = self.pick([
            *_IN_PLACE, "{h}.add_({b})", "{h}.mul_({b})", "{h} += {b}", "{h} *= 2", "{h} -= {b}",
            "{h} /= 2", "{h} **= 2", "{h} %= 0.7", "{h} //= 0.3",
        ])  # fmt: skip
        assign = "= " not in code and self.draw(st.booleans())
        self.add(code.format(h=h, b=self.pick(others)), axes, assign=assign)

    def _elementwise(self, h: str, axes: tuple, shape: tuple) -> None:
        """Any elementwise operation the analysis allows."""
        others = [n for n, a in self.axes.items() if a == axes and self.env[n].shape == shape]
        code = self.pick(_POINTWISE_IN_PLACE if self.number(0, 3) == 0 else _POINTWISE)
        self.add(code.format(h=h, b=self.pick(others), c=self.pick(others)), axes)

    def _activation(self, h: str, axes: tuple, shape: tuple) -> None:
        i = len(self.init)
        init = f"self.m{i} = {self.pick(_ACTIVATIONS)}"
        self.add(f"self.m{i}({h})", axes, assign=self.number(0, 3) > 0, init=init)

    def _state(self, h: str, axes: tuple, shape: tuple) -> None:
        """Write to a buffer: must be rejected."""
        i = len(self.init)
        init = f"self.register_buffer('b{i}', torch.ones(1, dtype=torch.float64))"
        code = self.pick([".add_(1)", ".mul_(2)", ".data.sub_(3)", "[:1].add_(1)"])
        self.add(f"{h} * self.b{i}{code}", axes, init=init)

    def _reduce_all(self, h: str, axes: tuple, shape: tuple) -> None:
        """Reduce over everything: must be rejected."""
        name = self.pick(["sum", "mean", "amax", "logsumexp"])
        self.add(f"{h} * {h}.{name}({self.pick(['()', '[]'])}, keepdim=True)", axes)

    def _along(self, h: str, axes: tuple, shape: tuple) -> None:
        self.add(self.pick(_ALONG).format(h=h, d=self.dim(axes)), axes)

    def _reduce(self, h: str, axes: tuple, shape: tuple) -> None:
        d = self.dim(axes)
        if self.number(0, 3) == 0:
            name = self.pick(["sum", "mean", "amax", "amin", "logsumexp"])
            self.add(f"{h}.{name}({d}, keepdim=True)", axes)
            return
        kept = tuple(a for i, a in enumerate(axes) if i != d % len(axes))
        self.add(self.pick(_REDUCE).format(h=h, d=d), kept)

    def _binary(self, h: str, axes: tuple, shape: tuple) -> None:
        others = [n for n, a in self.axes.items() if len(a) == len(axes)]
        if not self.odd():
            others = [n for n in others if self.axes[n] == axes]
        other = self.pick(others)
        code = self.pick([*_BINARY, "torch.cat([{a}, {b}], {d})", "torch.stack([{a}, {b}], {d})"])
        d = self.dim(axes)
        out = axes
        if "stack" in code:
            d %= len(axes)
            out = (*axes[:d], _F, *axes[d:])
        self.add(code.format(a=h, b=other, d=d), out)

    def _layout(self, h: str, axes: tuple, shape: tuple) -> None:
        n = len(axes)
        kind = self.pick(["permute", "transpose", "movedim", "mT", "unsqueeze", "squeeze",
                          "flatten", "unflatten", "same"])  # fmt: skip
        a, b = self.number(0, n - 1), self.number(0, n - 1)
        if kind == "permute":
            order = self.draw(st.permutations(range(n)))
            self.add(f"{h}.permute({', '.join(map(str, order))})", tuple(axes[i] for i in order))
        elif kind == "transpose":
            out = list(axes)
            out[a], out[b] = out[b], out[a]
            self.add(f"torch.transpose({h}, {a - n}, {b})", tuple(out))
        elif kind == "movedim":
            out = [x for i, x in enumerate(axes) if i != a]
            out.insert(b, axes[a])
            self.add(f"{h}.movedim({a}, {b - n})", tuple(out))
        elif kind == "same":  # another name or view of the same memory
            self.add(h + self.pick(["", ".data", ".detach()", ".contiguous()", "[...]"]), axes)
        elif kind == "mT":
            self.add(f"{h}.mT", (*axes[:-2], axes[-1], axes[-2]))
        elif kind == "unsqueeze" and n < 6:
            d = self.number(0, n)
            self.add(f"{h}.unsqueeze({self.pick([d, d - n - 1])})", (*axes[:d], _F, *axes[d:]))
        elif kind == "squeeze":
            ones = [i for i, s in enumerate(shape) if s == 1]
            if ones:
                d = self.pick(ones)
                self.add(f"{h}.squeeze({d})", axes[:d] + axes[d + 1 :])
        elif kind == "flatten":
            pairs = [i for i in range(n - 1) if axes[i] == axes[i + 1] == _F]
            if self.odd() and n > 1:
                pairs = list(range(n - 1))
            if pairs:
                d = self.pick(pairs)
                self.add(f"{h}.flatten({d}, {d + 1})", (*axes[:d], _F, *axes[d + 2 :]))
        elif kind == "unflatten" and n < 6:
            d = self.dim(axes)
            i = d % n
            sizes = self.pick(["(2, -1)", "(-1, 2)", "(1, -1)"])
            self.add(f"{h}.unflatten({d}, {sizes})", (*axes[:i], _F, _F, *axes[i + 1 :]))

    def _parts(self, h: str, axes: tuple, shape: tuple) -> None:
        d = self.dim(axes)
        i = d % len(axes)
        code = self.pick([
            "{h}.chunk(2, {d})[0]", "torch.chunk({h}, 2, dim={d})[-1]", "{h}.split(1, {d})[0]",
            "{h}.unbind({d})[0]", "torch.cat({h}.chunk(2, {d}), {d})",
            "torch.cat({h}.chunk(2, {d})[::-1], {d})", "torch.stack({h}.unbind({d}), {d})",
            "torch.cat({h}.split(1, {d})[1:], {d})",
        ])  # fmt: skip
        drops = "unbind" in code and "stack" not in code
        self.add(code.format(h=h, d=d), axes[:i] + axes[i + 1 :] if drops else axes)

    def _index(self, h: str, axes: tuple, shape: tuple) -> None:
        items, out = [], []
        for label in axes:
            item = ":"
            if self.number(0, 2) == 0:
                if self.odd():
                    item = self.pick(["::2", "0", "1:6", "-9:", ":9", "0:1", "-1"])
                elif label == _F:
                    item = self.pick(["0", "-1", "1:", ":1", "::2", "[0]", "[-1, 0]", "None, :"])
                elif label != "B":
                    item = self.pick(["1:", ":-1", "2:-1", "0:-2"])
            items.append(item)
            if item.startswith("None"):
                out.append(_F)
            if item not in ("0", "-1"):
                out.append(label)
        self.add(f"{h}[{', '.join(items)}]", tuple(out))

    def _constant(self, h: str, axes: tuple, shape: tuple) -> None:
        sizes = [1] * len(axes)
        d = self.dim(axes)
        sizes[d] = shape[d]
        drop = self.number(0, d % len(axes))  # leading size-1 dims may be left out
        i = len(self.init)
        kind = self.pick(["parameter", "arange", "size"])
        if kind == "parameter":
            init = f"self.p{i} = nn.Parameter(torch.randn({sizes[drop:]}, dtype=torch.float64))"
            self.add(f"{h} * self.p{i}", axes, init=init)
        elif kind == "arange":
            view = f".view({', '.join(map(str, sizes))})" if not self.odd() else ""
            self.add(f"{h} + torch.arange({h}.shape[{d}]){view}", axes)
        else:
            self.add(f"{h} * {h}.size({d})", axes)

    def _last(self, h: str, axes: tuple, shape: tuple) -> None:
        """Layers over the last axis."""
        if axes[-1] != _F and not self.odd():
            return
        c, i = shape[-1], len(self.init)
        kind = self.pick(["linear", "norm", "norm2", "matmul", "vector", "batched", "bias"])
        if kind == "linear":
            self.add(f"self.m{i}({h})", axes, init=f"self.m{i} = nn.Linear({c}, 4).double()")
        elif kind == "norm":
            self.add(f"self.m{i}({h})", axes, init=f"self.m{i} = nn.LayerNorm({c}).double()")
        elif kind == "bias":
            others = [n for n, a in self.axes.items() if a == axes]
            init = f"self.p{i} = nn.Parameter(torch.randn({(c, c)}, dtype=torch.float64))"
            self.add(f"F.linear({h}, self.p{i}, {self.pick(others)})", axes, init=init)
        elif kind == "norm2":
            self.add(f"F.layer_norm({h}, {shape[-2:]})", axes)
        else:
            size = {"matmul": (c, 4), "vector": (c,), "batched": (shape[-3:-2] or (1,)) + (c, 4)}
            init = f"self.p{i} = nn.Parameter(torch.randn({size[kind]}, dtype=torch.float64))"
            self.add(f"{h} @ self.p{i}", axes[:-1] if kind == "vector" else axes, init=init)

    # -- operations on (B, C, *spatial) --------------------------------------------

    def _conv(self, h: str, axes: tuple, shape: tuple) -> None:
        i, n, c = len(self.init), self.ndim, shape[1]
        k, s, d = self.number(1, 4), self.pick([1, 1, 1, 2, 3]), self.pick([1, 1, 2])
        p = self.pick([0, 1, 2, "'same'"]) if self.padded else 0
        s = 1 if p == "'same'" else s
        if self.draw(st.booleans()):
            c_out, groups = self.pick([(4, 1), (c, c)])
            self.add(
                f"self.m{i}({h})",
                axes,
                init=f"self.m{i} = nn.Conv{n}d({c}, {c_out}, {k}, {s}, {p}, {d}, {groups})"
                ".double()",
            )
        else:
            size = (4, c, *[k] * n)
            init = f"self.p{i} = nn.Parameter(torch.randn({size}, dtype=torch.float64))"
            self.add(f"F.conv{n}d({h}, self.p{i}, None, {s}, {p}, dilation={d})", axes, init=init)

    def _pool(self, h: str, axes: tuple, shape: tuple) -> None:
        n, k, s = self.ndim, self.number(1, 3), self.pick(["None", 1, 2])
        p = self.number(0, k // 2) if self.padded else 0
        ceil = self.padded and self.draw(st.booleans())
        if self.draw(st.booleans()):
            # Not with k = 2 or ceil_mode: a window can then hold only padding, and torch's own
            # backward on the CPU writes out of bounds for it (wrong gradients or a crash).
            d = self.pick([1, 1, 2]) if k == 3 and not ceil else 1
            self.add(f"F.max_pool{n}d({h}, {k}, {s}, {p}, {d}, ceil_mode={ceil})", axes)
        else:
            include = self.draw(st.booleans())
            self.add(f"F.avg_pool{n}d({h}, {k}, {s}, {p}, {ceil}, {include})", axes)

    def _crop(self, h: str, axes: tuple, shape: tuple) -> None:
        if self.padded and self.draw(st.booleans()):
            sides = [self.number(0, 2) for _ in range(2 * self.ndim)]
            self.add(f"F.pad({h}, {tuple(sides)}, value={self.pick([0.0, 0.5])})", axes)
        else:
            self.add(f"{h}[..., {self.number(0, 2)}:-{self.number(1, 2)}]", axes)

    def _norm(self, h: str, axes: tuple, shape: tuple) -> None:
        i, c = len(self.init), shape[1]
        layer = self.pick([f"nn.BatchNorm{self.ndim}d({c})", f"nn.PReLU({c})"])
        if self.odd():
            layer = self.pick([f"nn.GroupNorm(1, {c})", f"nn.Softmax({c})"])
        self.add(f"self.m{i}({h})", axes, init=f"self.m{i} = {layer}.double().eval()")

    def _merge(self, h: str, axes: tuple, shape: tuple) -> None:
        """Join two branches, cropping the larger one to the smaller."""
        others = [n for n, a in self.axes.items() if a == axes and n != h]
        if not others:
            return
        other = self.pick(others)
        crops: dict[str, list[str]] = {h: [], other: []}
        for m, n in zip(shape[2:], self.env[other].shape[2:], strict=True):
            extra = abs(m - n)
            left = self.pick([extra // 2, self.number(0, extra)])
            right = extra - left
            crop = f"{left}:-{right}" if right else f"{left}:"
            crops[h].append(crop if m > n else ":")
            crops[other].append(crop if n > m else ":")
        a, b = (f"{v}[:, :, {', '.join(c)}]" if set(c) != {":"} else v for v, c in crops.items())
        if self.env[other].shape[1] == shape[1] and self.draw(st.booleans()):
            self.add(self.pick(_BINARY).format(a=a, b=b), axes)
        else:
            self.add(f"torch.cat([{a}, {b}], dim=1)", axes)

    # -- result ----------------------------------------------------------------------

    def finish(self) -> nn.Module:
        """The body: returns the last value, moved to (B, C, *spatial) if possible."""
        h = list(self.axes)[-1]
        axes = self.axes[h]
        rank: dict[Any, int] = {"B": -2, _F: -1}
        order = sorted(range(len(axes)), key=lambda i: rank.get(axes[i], axes[i]))
        if order != list(range(len(axes))):
            self.add(f"{h}.permute({order})", tuple(axes[i] for i in order))
        features = axes.count(_F)
        h = list(self.axes)[-1]
        out = ("B", _F, *range(self.ndim))
        if features == 0:
            self.add(f"{h}.unsqueeze(1)", out)
        elif features > 1:
            self.add(f"{h}.flatten(1, {features})", out)
        # Drop unused values: they can need a larger input than the result does. In-place
        # lines stay if they write to memory that is used.
        memory = {n: self.env[n].untyped_storage().data_ptr() for n in self.axes}
        used, kept = {list(self.axes)[-1]}, []
        for line, written in zip(reversed(self.lines), reversed(self.written), strict=True):
            names = re.findall(r"\bh\d+\b", line)
            assigned = line.startswith("h") and " = " in line
            if (assigned and names[0] in used) or {memory[n] for n in written} & {
                memory[n] for n in used
            }:
                used.update(names)
                kept.append(line)
        result = f"return {list(self.axes)[-1]}"
        source = "\n    ".join(["def forward(self, h0):", *reversed(kept), result])
        note("\n".join([*self.init, source]))
        scope: dict[str, Any] = {}
        exec(source, dict(_GLOBALS), scope)
        body = type("Body", (nn.Module,), {"forward": scope["forward"]})()
        for name, value in [
            *self.root.named_children(),
            *self.root.named_parameters(recurse=False),
        ]:
            setattr(body, name, value)
        for name, value in self.root.named_buffers(recurse=False):
            body.register_buffer(name, value)
        return body.eval()


@st.composite
def _programs(draw: st.DrawFn, ndim: int, padded: bool) -> nn.Module:
    torch.manual_seed(draw(st.integers(0, 2**16)))
    program = _Program(draw, ndim, padded, wild=draw(st.booleans()))
    for _ in range(draw(st.integers(1, 10))):
        program.step()
    return program.finish()


def _inputs(data: st.DataObject, g: Geometry) -> tuple[Tensor, Tensor]:
    span = {1: 24, 2: 7, 3: 3}[g.ndim]
    size = [data.draw(st.integers(m, m + span)) for m in g.min_size]
    lengths = [
        [data.draw(st.integers(m, n)) for m, n in zip(g.min_size, size, strict=True)]
        for _ in range(2)
    ]
    return torch.randn(2, 4, *size, dtype=torch.float64), torch.tensor(lengths)


def _tied(body: nn.Module, x: Tensor, lengths: Tensor) -> bool:
    """Whether some winner is not clearly the largest value."""
    for b, length in enumerate(lengths.tolist()):
        y = body(x[(slice(b, b + 1), slice(None), *map(slice, length))].clone())[0].flatten(1)
        if not y.isfinite().all():
            return True
        top = y.topk(min(2, y.shape[1]), dim=1).values
        if ((top[:, :1] - top[:, 1:]) < 1e-7 * (1 + top[:, :1].abs())).any():
            return True
    return False


def _nan_past_the_end(body: nn.Module, x: Tensor, lengths: Tensor, found: Analysis) -> bool:
    """
    Whether the body has infinite derivatives (say, of `sqrt`) at the zeros that fill
    samples past their end. Masking the outputs there does not help: 0 * inf is NaN.
    Padded bodies read such zeros even if all samples have the same size.
    """
    g = found.geometry
    past = [n for r in reversed(g.receptive_field) for n in (0, r if g.padded else 0)]
    filled = F.pad(x, past)
    for b, length in enumerate(lengths.tolist()):
        for d, n in enumerate(length):
            filled[b].narrow(d + 1, n, filled.shape[d + 2] - n).zero_()
    filled.requires_grad_()
    # Padded bodies run as their graph, which also puts zeros past the end of inner values.
    run = found.graph if g.padded else None
    y = body(filled * 1) if run is None else run(filled * 1, lengths, None)
    grads = _grads(body, filled, y)
    return any(g is not None and not g.isfinite().all() for g in grads)


def _ill_conditioned(
    body: nn.Module, x: Tensor, lengths: Tensor, g: Geometry, want: Tensor, grads: list
) -> bool:
    """
    Whether rounding alone changes the result, e.g. `floor` of a value that should
    be an integer, or `1 / (a - a)`. Tiles round differently, so may then disagree.
    """
    for seed in range(3):
        noise = torch.randn(x.shape, dtype=x.dtype, generator=torch.manual_seed(seed))
        near = (x * (1 + 1e-13 * noise)).requires_grad_()
        y = reference_reduce(body, near * 1, op="sum", lengths=lengths, geometry=g)
        for a, b in zip([y, *_grads(body, near, y)], [want, *grads], strict=True):
            if a is None or b is None:
                continue
            if not a.isfinite().all() or not torch.allclose(a, b, rtol=1e-9, atol=1e-9):
                return True
    return False


def _grads(body: nn.Module, x: Tensor, values: Tensor) -> list[Tensor | None]:
    if not values.requires_grad:
        return []
    return list(torch.autograd.grad(values.sum(), [x, *body.parameters()], allow_unused=True))


def _assert_same(got: Tensor | None, want: Tensor | None) -> None:
    if got is None or want is None:  # unused in one graph: must be zero in the other
        other = want if got is None else got
        assert other is None or not other.any()
        return
    torch.testing.assert_close(got, want, rtol=1e-8, atol=1e-8, equal_nan=True)


@pytest.mark.filterwarnings("ignore:Using padding='same' with even kernel")
@settings(max_examples=5 * settings().max_examples)  # small and fast examples
@given(data=st.data(), ndim=st.sampled_from([1, 1, 2]), traced=st.booleans())
def test_random_body_is_rejected_or_matches_reference(
    data: st.DataObject, ndim: int, traced: bool
) -> None:
    body = data.draw(_programs(ndim, padded=traced), label="body")
    try:
        found = analyze(body, ndim=ndim, traced=traced)
    except ValueError:
        return
    g = found.geometry
    note(f"accepted with {g}")
    x, lengths = _inputs(data, g)
    note(f"x {tuple(x.shape)}, lengths {lengths.tolist()}")
    for length in lengths.tolist():
        with torch.no_grad():
            y = body(torch.randn(1, 4, *length, dtype=torch.float64))
        assert tuple(y.shape[2:]) == g.num_outputs(length)
    tile = tuple(data.draw(st.integers(1, 12)) for _ in range(ndim))
    note(f"tile_size {tile}")
    options: dict[str, Any] = {
        "lengths": lengths,
        "tile_size": tile,
        "traced": traced,
        "geometry": g,
    }
    x.requires_grad_()

    try:
        want_sum = reference_reduce(body, x * 1, op="sum", lengths=lengths, geometry=g)
        want_max, _ = reference_max_pool(body, x * 1, lengths=lengths, geometry=g)
        sum_grads, max_grads = _grads(body, x, want_sum), _grads(body, x, want_max)
        tied = _tied(body, x.detach(), lengths)
    except RuntimeError as error:  # torch rejects some in-place ops under autograd
        known = re.search("modified|derivative|with a bool tensor", str(error))
        assert known or isinstance(error, NotImplementedError)
        return
    if not want_sum.isfinite().all():
        return
    if _ill_conditioned(body, x.detach(), lengths, g, want_sum, sum_grads):
        return
    nan = _nan_past_the_end(body, x.detach(), lengths, found)
    try:
        got = reduce(body, x * 1, op="sum", **options)
    except RuntimeError as error:
        # Raised for any overwritten tensor, also if no gradient passes through it, as before
        # an argmax. tests/test_in_place.py checks the ordinary cases.
        assert "modifies in place a tensor" in str(error)
        return
    _assert_same(got, want_sum)
    if not nan:
        for a, b in itertools.zip_longest(_grads(body, x, got), sum_grads):
            _assert_same(a, b)
    chunk = data.draw(st.integers(1, 12))
    note(f"stream chunks of {chunk}")
    for pool, want in (
        (Reduce(body, op="sum", tile_size=tile, traced=traced, geometry=g), want_sum),
        (MaxPool(body, tile_size=tile, traced=traced, geometry=g), want_max),
    ):
        stream = pool.stream(lengths=lengths)
        for rows in x.detach().clone().split(chunk, dim=2):
            stream.update(rows)
        _assert_same(stream.result(), want)
    for algorithm in ("windows", "tiles"):
        got = max_pool(body, x * 1, algorithm=algorithm, **options)
        _assert_same(got, want_max)
        if not tied and not nan:
            for a, b in itertools.zip_longest(_grads(body, x, got), max_grads):
                _assert_same(a, b)
