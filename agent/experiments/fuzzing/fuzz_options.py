"""
Random bodies under every option of the pools, against the naive reference:

    CUDA_VISIBLE_DEVICES= HYPOTHESIS_PROFILE=thorough PYTHONPATH=tests uv run pytest -q \
        -p no:cacheprovider agent/experiments/fuzzing/fuzz_options.py --hypothesis-seed=N

The environment picks a mode, so that one file covers them all:
    FUZZ_DEVICE=cuda       bodies and results on the GPU, input on any device
    FUZZ_COMPILE=eager     compile the bodies with this dynamo backend
    FUZZ_DROPOUT=1         add dropout layers, in train mode (checked by `cmpool.verify`)
    FUZZ_DTYPE=float32     dtype of body and input; looser tolerances
    FUZZ_AUTOCAST=bfloat16 autocast to this dtype around the calls (with float32)
    FUZZ_NDIM=3            only this many spatial dims
    FUZZ_EXAMPLES=2000     cases per seed
    FUZZ_SHRINK=1          minimize failures (slow: only for seeds that failed)
"""

from __future__ import annotations

import contextlib
import os
import re
import warnings
from typing import Any

import conftest  # noqa: F401  (the hypothesis profiles; from tests/)
import torch
from hypothesis import HealthCheck
from hypothesis import Phase
from hypothesis import event
from hypothesis import given
from hypothesis import note
from hypothesis import settings
from hypothesis import strategies as st
from test_random_bodies import _assert_same
from test_random_bodies import _programs
from torch import Tensor
from torch import nn

from cmpool import AttentionPool
from cmpool import MaxPool
from cmpool import Reduce
from cmpool import verify
from cmpool._analysis import analyze
from cmpool._reference import reference_max_pool
from cmpool._reference import reference_reduce

DEVICE = os.environ.get("FUZZ_DEVICE", "cpu")
COMPILE = os.environ.get("FUZZ_COMPILE")
DROPOUT = bool(os.environ.get("FUZZ_DROPOUT"))
DTYPE = getattr(torch, os.environ.get("FUZZ_DTYPE", "float64"))
AUTOCAST = os.environ.get("FUZZ_AUTOCAST")
NDIMS = [int(os.environ["FUZZ_NDIM"])] if "FUZZ_NDIM" in os.environ else [1, 1, 2, 2, 3]
EXACT = torch.float64 == DTYPE and AUTOCAST is None
if DEVICE == "cuda":
    torch.cuda.set_device(0)  # the only one visible


def cast(body: nn.Module) -> nn.Module:
    return body.to(DEVICE) if EXACT else body.to(DEVICE, DTYPE)


def run(f: Any) -> Any:
    """`f()` under the mode's autocast; torch's own errors come back as a RuntimeError."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if AUTOCAST is None:
            return f()
        with torch.autocast(DEVICE, getattr(torch, AUTOCAST)):
            return f()


def layout(data: st.DataObject, x: Tensor, body: nn.Module) -> Tensor:
    """The same values in another memory layout or place."""
    kinds = ["plain", "plain", "steps", "pinned"]
    # NOTE: torch 2.15 gives wrong gradients for a 2D or 3D BatchNorm in eval mode on the CPU, if
    # an axis of size 1 of its input has an unusual stride (torch_batchnorm.py here).
    if not any(isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d)) for m in body.modules()):
        kinds += ["swapped", "channel"]
    kind = data.draw(st.sampled_from(kinds))
    note(f"layout {kind}")
    # A body without tensors runs where the input is, so an AttentionPool must be there too.
    if DEVICE == "cuda" and next(body.parameters(), None) is None:
        return x.to(DEVICE)
    if kind == "steps":  # every second element of a larger tensor
        big = torch.randn(*x.shape[:-1], 2 * x.shape[-1], dtype=x.dtype)
        big[..., ::2] = x
        return big[..., ::2]
    if kind == "swapped":
        return x.transpose(0, -1).contiguous().transpose(0, -1)
    if kind == "channel":  # channels last
        return x.movedim(1, -1).contiguous().movedim(-1, 1)
    if kind == "pinned" and DEVICE == "cuda":
        big = torch.randn(x.shape[0], x.shape[1], *(n + 3 for n in x.shape[2:]), dtype=x.dtype)
        box = (slice(None), slice(None), *(slice(1, n + 1) for n in x.shape[2:]))
        big[box] = x
        return big.pin_memory()[box]
    if DEVICE == "cuda" and data.draw(st.booleans()):
        return x.to(DEVICE)
    return x


def gradients(y: Tensor, inputs: list[Tensor], weights: Tensor) -> list[Tensor | None]:
    if not y.requires_grad:
        return []
    loss = (y * weights.to(y.device, y.dtype)).sum()
    return list(torch.autograd.grad(loss, inputs, allow_unused=True))


def differ(a: Tensor | None, b: Tensor | None, tol: float) -> bool:
    if a is None or b is None:
        other = b if a is None else a
        return other is not None and bool(other.any())
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    if not EXACT and a.isfinite().all() and b.isfinite().all():  # rounding adds up: whole tensors
        return bool((a - b).norm() > tol * (1 + b.norm()))
    return not torch.allclose(a, b, rtol=tol, atol=tol, equal_nan=True)


@settings(
    max_examples=int(os.environ.get("FUZZ_EXAMPLES", settings().max_examples)),
    suppress_health_check=list(HealthCheck),
    print_blob=False,
    phases=[Phase.generate, *([Phase.shrink] if os.environ.get("FUZZ_SHRINK") else [])],
)
@given(data=st.data(), ndim=st.sampled_from(NDIMS), traced=st.booleans())
def test_options(data: st.DataObject, ndim: int, traced: bool) -> None:
    traced = traced or DROPOUT
    body = cast(data.draw(_programs(ndim, padded=traced), label="body"))
    if DROPOUT:
        layers = [nn.Dropout(0.3), nn.Dropout(0.5, inplace=True), nn.AlphaDropout(0.2),
                  {1: nn.Dropout1d, 2: nn.Dropout2d, 3: nn.Dropout3d}[ndim](0.4),
                  nn.FeatureAlphaDropout(0.3), nn.Dropout(1.0)]  # fmt: skip
        first, last = (data.draw(st.sampled_from([None, *layers])) for _ in range(2))
        parts = [m for m in (first, body, last) if m is not None]
        body = nn.Sequential(*parts)
        for m in parts:
            m.train(m is not parts[0] or first is not None)
        for m in body.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        note(f"dropout {first} {last}")
    if data.draw(st.integers(0, 3)) == 0:
        for p in body.parameters():
            p.requires_grad_(data.draw(st.booleans()))
    try:
        g = analyze(body, ndim=ndim, traced=traced).geometry
    except ValueError:
        event("rejected")
        return
    note(f"accepted with {g}")

    # Input, lengths and short samples.
    B = data.draw(st.integers(1, 3))
    span = {1: 24, 2: 7, 3: 3}[ndim]
    size = [data.draw(st.integers(m, m + span)) for m in g.min_size]
    pad = data.draw(st.sampled_from([None, None, 0.0, -1.5]))
    ragged = data.draw(st.booleans())
    low = [1 if pad is not None else m for m in g.min_size]
    lengths = None
    if ragged:
        rows = [[data.draw(st.integers(*r)) for r in zip(low, size, strict=True)] for _ in range(B)]
        lengths = torch.tensor(rows)
    x = torch.randn(B, 4, *size, dtype=DTYPE)
    if ragged and data.draw(st.booleans()):  # junk past the end must not matter
        for b, length in enumerate(lengths.tolist()):
            for d, n in enumerate(length):
                x[b].narrow(d + 1, n, size[d] - n).fill_(float("nan"))
    x = layout(data, x, body).detach()
    needs = data.draw(st.booleans())
    x.requires_grad_(needs)
    extents = [size] * B if lengths is None else lengths.tolist()
    fewest = 1
    for d in range(ndim):
        fewest *= min(
            g.num_outputs([max(n, m) for n, m in zip(e, g.min_size, strict=True)])[d]
            for e in extents
        )
    tile: Any = tuple(data.draw(st.integers(1, 12)) for _ in range(ndim))
    if data.draw(st.integers(0, 4)) == 0:
        tile = None
    kind = data.draw(st.sampled_from(["k", "grid", "max", "mean", "sum", "logsumexp", "attention"]))
    options: dict[str, Any] = {"traced": traced, "tile_size": tile, "pad_value": pad,
                               "geometry": g}  # fmt: skip
    if COMPILE is not None:
        options["compile_options"] = {"backend": COMPILE}
    k = grid = None
    op: Any = kind
    if kind == "k":
        options["k"] = k = data.draw(st.integers(1, min(fewest, 7)))
    elif kind == "grid":
        options["output_size"] = grid = tuple(data.draw(st.integers(1, 4)) for _ in range(ndim))
    note(f"x {tuple(x.shape)}, lengths {extents}, options {options}, kind {kind}")

    with torch.no_grad():
        try:
            sample = run(lambda: body(torch.randn(1, 4, *g.min_size, dtype=DTYPE, device=DEVICE)))
        except RuntimeError:
            return
    channels = sample.shape[1]
    if kind == "attention":
        op = AttentionPool(channels, hidden=data.draw(st.sampled_from([None, 3])),
                           queries=data.draw(st.sampled_from([None, 1, 2])))  # fmt: skip
        op = op.to(DEVICE, DTYPE)
        with torch.no_grad():
            op.query.normal_()
    tol = 1e-8 if EXACT else (2e-3 if AUTOCAST is None else 0.15)

    is_max = kind in ("k", "grid", "max")
    if is_max:
        options["algorithm"] = data.draw(st.sampled_from(["windows", "tiles"]))
        pool: Any = MaxPool(body, **options)
    else:
        pool = Reduce(body, op=op, **options)

    if DROPOUT:
        torch.manual_seed(7)
        try:
            report = verify(pool, x, lengths=lengths, atol=1e-7, rtol=1e-7)
        except RuntimeError as error:
            assert re.search("modif|derivative|leaf Variable|not supported", str(error)), error
            return
        if not report.ok and torch.isfinite(torch.tensor(report.max_value_err)):
            assert report.max_value_err < 1e-6, report
            if report.index_mismatches == 0 and torch.isfinite(torch.tensor(report.max_grad_err)):
                assert report.max_grad_err < 1e-5, report
        event("dropout verified" if report.ok else "dropout not compared")
        torch.manual_seed(7)
        want = pool(x, lengths=lengths)
        torch.manual_seed(7)
        stream = pool.stream(lengths=lengths if lengths is not None else torch.tensor(extents))
        for rows in x.detach().split(5, dim=2):
            stream.update(rows)
        assert not differ(stream.result(), want, 1e-7), "stream"
        return

    def reference(x: Tensor) -> tuple[Tensor, Tensor | None]:
        common: dict[str, Any] = {"lengths": lengths, "pad_value": pad, "geometry": g}
        if is_max:
            return reference_max_pool(body, x, k=k, output_size=grid, **common)
        return reference_reduce(body, x, op=op, **common), None

    inputs = [p for p in pool.parameters() if p.requires_grad] + ([x] if needs else [])
    try:
        want, places = run(lambda: reference(x * 1))
        weights = torch.randn(want.shape, dtype=torch.float64)
        want_grads = gradients(want, inputs, weights)
        # Results that rounding alone changes cannot be compared.
        eps = 1e-13 if EXACT else 1e-6
        near = x.detach() * (1 + eps * torch.randn_like(x))
        near_want, near_places = run(lambda: reference(near.requires_grad_(needs) * 1))
        swapped = [near if t is x else t for t in inputs]
        near_grads = gradients(near_want, swapped, weights)
    except RuntimeError as error:
        assert re.search("modified|derivative|not implemented|not supported", str(error)), error
        return
    if not want.isfinite().all() or differ(near_want, want, tol / 10):
        return
    stable = places is None or bool((places == near_places).all())
    fragile = any(differ(a, b, tol / 10) for a, b in zip(near_grads, want_grads, strict=True))

    try:
        out = run(lambda: pool(x * 1 if needs else x, lengths=lengths,
                               **({"return_indices": True} if is_max else {})))  # fmt: skip
    except RuntimeError as error:
        assert "modifies in place a tensor" in str(error), error
        return
    got, found = out if is_max else (out, None)
    assert got.shape == want.shape
    assert not differ(got, want, tol), "values"
    if is_max:
        assert found.dtype == torch.int64 and found.shape == places.shape
        # The value at the reported position is the reported value.
        if stable and EXACT:
            ties = [t for t in (places != found).any(-1).nonzero().tolist()]
            note(f"different winners {ties[:4]}")
            for t in ties:
                b, c = t[:2]
                e = [max(n, m) for n, m in zip(extents[b], g.min_size, strict=True)]
                full = x.detach()[(slice(b, b + 1), slice(None), *map(slice, extents[b]))]
                more = [
                    v
                    for n, m in reversed(list(zip(extents[b], e, strict=True)))
                    for v in (0, m - n)
                ]
                y = body(nn.functional.pad(full, more, value=pad or 0.0).to(DEVICE).clone())
                at = (0, c, *found[tuple(t)].tolist())
                assert not differ(y[at], got[tuple(t)], tol), "index"
    grads = gradients(got, inputs, weights)
    # Without `traced`, zeros past a sample's end can give NaN gradients (docs/limitations.md).
    checked = want_grads if traced else [*want_grads, *grads]
    finite = all(t is None or bool(t.isfinite().all()) for t in checked)
    same = places is None or bool((places == found).all())
    event(f"values compared, {kind}")
    if stable and same and finite and not fragile:
        event("gradients compared" if grads else "no gradients")
        assert len(grads) == len(want_grads)
        for a, b in zip(grads, want_grads, strict=True):
            assert not differ(a, b, tol), "gradients"

    # Streams, with an early result in the middle.
    declared = lengths if lengths is not None or kind != "grid" else torch.tensor(extents)
    stream = pool.stream(lengths=declared)
    chunk = data.draw(st.integers(1, 9))
    note(f"stream chunks {chunk}")
    for i, rows in enumerate(x.detach().split(chunk, dim=2)):
        run(lambda r=rows: stream.update(r.clone()))
        if i == 1 and declared is None:
            with contextlib.suppress(ValueError):  # too short so far
                run(stream.result)
    if is_max:
        values, at = run(lambda: stream.result(return_indices=True))
        assert EXACT is False or bool((at == found).all()) or not differ(values, got, tol), "at"
    else:
        values = run(stream.result)
    assert not differ(values, got, tol), "stream"
    if EXACT:
        _assert_same(values.cpu(), got.detach().cpu())
