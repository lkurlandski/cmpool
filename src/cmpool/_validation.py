"""
Body validation beyond static analysis: empirical probes
and the end-to-end `verify` check.
"""

from __future__ import annotations

import itertools
import weakref
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor
from torch import nn

from cmpool._analysis import analyze
from cmpool._distributed import resolve_group
from cmpool._dropout import Masks
from cmpool._dropout import draw_seed
from cmpool._dropout import is_active
from cmpool._geometry import Geometry
from cmpool._geometry import input_extent
from cmpool._geometry import input_slice
from cmpool._reference import reference_max_pool
from cmpool._reference import reference_reduce

if TYPE_CHECKING:
    from cmpool._modules import MaxPool
    from cmpool._modules import Reduce

__all__ = [
    "VerifyReport",
    "forget_probes",
    "forward_hooks",
    "probe",
    "verify",
]


################################################################################
# Probes
################################################################################

# Output positions per spatial dim in the crop the probes run on.
_PROBE_OUTPUTS = 6
_PROBE_TRIALS = 3
# Differences up to this fraction of the largest output count as equal (TF32, reordering).
_PROBE_RTOL = 1e-3

# body -> (geometry, input dtype, device, traced, hooks) combinations that passed the probes.
_PROBED: weakref.WeakKeyDictionary[nn.Module, set[tuple]] = weakref.WeakKeyDictionary()


def forward_hooks(module: nn.Module) -> tuple[int, ...]:
    """
    The ids of the module's own forward and forward pre-hooks (torch never reuses one).
    """
    return (*module._forward_hooks, *module._forward_pre_hooks)


def forget_probes(body: nn.Module) -> None:
    """
    Probe `body` again on its next input: it may have changed.
    """
    _PROBED.pop(body, None)


def probe(
    body: nn.Module,
    geometry: Geometry,
    x: Tensor,
    *,
    device: torch.device,
    graph: nn.Module | None = None,
) -> bool:
    """
    Run the empirical probes on crops of `x`.

    Checks, on the first two samples cropped to a few output positions per
    dim: output shapes match `geometry`; repeated calls agree (determinism);
    a sample's outputs don't depend on the other samples (batch
    independence); changing one input position changes only the outputs
    whose window contains it (receptive field); and running a sub-window
    gives the same outputs as the full crop (tiling, shift equivariance).
    Perturbations copy values from other positions, so token inputs stay
    valid. Probes are evidence, not proof: data-dependent behavior can pass
    them. Passing results are cached per (body, geometry, dtype, device, hooks).

    Args:
        body: The body, in the mode it will be pooled in.
        geometry: The geometry to check.
        x: (B, C_in, *N) real input on any device.
        device: Device to run the body on.
        graph: For a pool with traced=True, the traced graph it runs
            (`Analysis.graph`); the probes then run it in place of the body.

    Returns:
        True if the probes ran (or passed before), False if `x` is smaller
        than `geometry.min_size` in some dim or has no samples, so nothing was
        checked.

    Raises:
        ValueError: If a probe fails, naming the probe and what it saw.
    """
    spatial = tuple(x.shape[2:])
    if (
        x.shape[0] == 0
        or len(spatial) != geometry.ndim
        or any(n < m for n, m in zip(spatial, geometry.min_size, strict=True))
    ):
        return False
    hooks = tuple(hook for module in body.modules() for hook in forward_hooks(module))
    key = (geometry, x.dtype, device, graph is not None, hooks)
    passed = _PROBED.setdefault(body, set())
    if key in passed:
        return True
    want = input_extent(geometry, (_PROBE_OUTPUTS,) * geometry.ndim)
    size = tuple(min(w, n) for w, n in zip(want, spatial, strict=True))
    crop = x[(slice(0, 2), slice(None), *(slice(0, n) for n in size))].to(device)
    if crop.shape[0] == 1:
        crop = torch.cat([crop, _shifted(crop)])
    generator = torch.Generator().manual_seed(0)
    seed = torch.zeros(2, dtype=torch.int64, device=device)  # any fixed one, for active dropout

    def run(t: Tensor, start: Sequence[int] = (0,) * geometry.ndim) -> Tensor:
        """The body on `t`, which begins at position `start` of the crop."""
        t = t.clone()  # the body may write to its input, which can be the user's tensor
        if graph is None:
            return body(t)
        rows = torch.arange(t.shape[0], device=device)
        starts = torch.tensor([start], device=device).expand(len(rows), -1)
        ends = torch.tensor([t.shape[2:]], device=device).expand(len(rows), -1)  # all real input
        return graph(t, ends, Masks(seed, rows, starts))

    with torch.no_grad(), torch.autocast(device.type, enabled=False):
        _run_probes(run, geometry, crop, generator)
    passed.add(key)
    return True


def _run_probes(
    body: Callable[..., Tensor], geometry: Geometry, x: Tensor, generator: torch.Generator
) -> None:
    size = tuple(x.shape[2:])
    num_outputs = geometry.num_outputs(size)
    y = body(x)
    if tuple(y.shape[2:]) != num_outputs or y.shape[0] != x.shape[0]:
        raise ValueError(
            f"Probe failed (shape): body mapped {tuple(x.shape)} to {tuple(y.shape)}, but "
            f"{geometry} predicts (B, C_out, *{list(num_outputs)}). Fix the geometry; the body "
            f"must keep the batch dim."
        )
    tolerance = _PROBE_RTOL * float(y.abs().max()) + 1e-12

    def differ(a: Tensor, b: Tensor) -> Tensor:
        return (a.double() - b.double()).abs() > tolerance

    if differ(body(x), y).any():
        raise ValueError(
            "Probe failed (determinism): two calls on the same input disagree. Remove "
            "randomness from the body."
        )
    alone = body(x[:1])
    with_other = body(torch.cat([x[:1], _shifted(x[1:])]))
    if differ(alone, y[:1]).any() or differ(with_other[:1], y[:1]).any():
        raise ValueError(
            "Probe failed (batch independence): a sample's outputs change with the other "
            "samples in the batch. Put BatchNorm in eval mode, or use LayerNorm over channels."
        )

    for _ in range(_PROBE_TRIALS):
        # Receptive field: change one input position (copy values from another).
        position = [_randint(0, n, generator) for n in size]
        source = [_randint(0, n, generator) for n in size]
        perturbed = x.clone()
        perturbed[(..., *position)] = x[(..., *source)]
        changed = differ(body(perturbed), y).flatten(0, 1).any(dim=0)  # (*num_outputs)
        for p in itertools.product(*(range(n) for n in num_outputs)):
            window = geometry.input_window(p)
            inside = all(w.start <= j < w.stop for w, j in zip(window, position, strict=True))
            if bool(changed[p]) and not inside:
                raise ValueError(
                    f"Probe failed (receptive field): output position {list(p)} changed when "
                    f"input position {position} changed, which lies outside its window "
                    f"{[(w.start, w.stop) for w in window]} under {geometry}. The body is not "
                    f"local, or the receptive field or stride is wrong."
                )

        # Tiling: a slice of the input (as the pool cuts tiles, `input_slice`)
        # gives the matching outputs of the full input.
        start = [_randint(0, n, generator) for n in num_outputs]
        stop = [_randint(a + 1, n + 1, generator) for a, n in zip(start, num_outputs, strict=True)]
        # An output reading only padding has an empty hull, maybe past the end:
        # take at least min_size of real input, starting on the stride grid.
        ranges = []
        for (a, b), m, n, s in zip(input_slice(geometry, start, stop), geometry.min_size, size,
                                   geometry.stride, strict=True):  # fmt: skip
            a = min(a, (n - m) // s * s)
            ranges.append((a, min(max(b, a + m), n)))
        tile = body(x[(..., *(slice(a, b) for a, b in ranges))], [a for a, _ in ranges])
        crop = (slice(o - a // s, p - a // s) for o, p, (a, _), s in
                zip(start, stop, ranges, geometry.stride, strict=True))  # fmt: skip
        tile = tile[(..., *crop)]
        expected = y[(..., *(slice(a, b) for a, b in zip(start, stop, strict=True)))]
        if tile.shape != expected.shape or differ(tile, expected).any():
            raise ValueError(
                f"Probe failed (tiling): running the body on input {ranges} does not give "
                f"outputs {list(zip(start, stop, strict=True))} of the full input. The body "
                f"depends on position or on the input size, pads where cmpool cannot see it, "
                f"or the geometry is wrong."
            )


def _randint(low: int, high: int, generator: torch.Generator) -> int:
    return int(torch.randint(low, high, (), generator=generator, device="cpu"))


def _shifted(x: Tensor) -> Tensor:
    """
    A different but valid input: `x` rolled by one position in every spatial dim.
    """
    return x.roll(shifts=(1,) * (x.dim() - 2), dims=tuple(range(2, x.dim())))


################################################################################
# Verify
################################################################################


@dataclass(frozen=True)
class VerifyReport:
    """
    Result of `verify`.

    Attributes:
        ok: Values and gradients are within tolerance and all winners agree.
        max_value_err: Largest absolute difference of the pooled values (inf where
            only one is NaN or infinite).
        index_mismatches: Number of winners (b, c[, j]) whose position differs
            (always 0 for a `Reduce`).
        max_grad_err: Largest absolute difference over all compared gradients.
    """

    ok: bool
    max_value_err: float
    index_mismatches: int
    max_grad_err: float


def verify(
    pool: MaxPool | Reduce,
    x: Tensor,
    *,
    lengths: Tensor | None = None,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> VerifyReport:
    """
    Compare `pool` against the naive reference semantics on `x`.

    Runs the pool and the per-sample reference (which materializes each
    sample's full body output, so keep `x` moderate) and compares values,
    winner indices (for a `MaxPool`) and gradients of a random linear loss
    with respect to the pool's parameters, and to `x` if it requires grad.
    Use it in your test suite; it reports rather than raises. It is the check
    for what the pool cannot detect, but only on
    the inputs it is given, and in the body's current mode. With active dropout,
    the reference uses the masks of the pool's call and runs the traced graph, so
    verify in eval mode too, where it runs the body's own `forward`. Tolerances are
    elementwise, `|a - b| <= atol + rtol * |b|`; equal infinities agree, and so do
    NaNs. With TF32 or reduced
    precision, loosen them and expect a few index mismatches between
    near-equal values. With a `process_group`, every rank must make the call; gradients
    are averaged over the ranks first.

    Args:
        pool: The pool to check, a `MaxPool` or a `Reduce`.
        x: Input of shape (B, C_in, *N).
        lengths: (B,) or (B, ndim) valid extents, as for the pool.
        atol: Absolute tolerance.
        rtol: Relative tolerance.

    Returns:
        A `VerifyReport`. Does not touch any `.grad`.

    Raises:
        ValueError: If `x` has no samples.
    """
    from cmpool._modules import Reduce  # NOTE: local, as modules imports this module.

    if x.shape[0] == 0:
        raise ValueError(f"verify needs at least one sample, got input of shape {tuple(x.shape)}.")
    mismatches = 0
    state = torch.get_rng_state()
    if isinstance(pool, Reduce):
        values = pool(x, lengths=lengths)
        body = _thinned(pool, state, values.device)
        ref_values = reference_reduce(
            body, x, op=pool.op, lengths=lengths, pad_value=pool.pad_value,
            geometry=pool.geometry,
        )  # fmt: skip
    else:
        values, indices = pool(x, lengths=lengths, return_indices=True)
        grid = None if pool.output_size is None else tuple(values.shape[2:])
        body = _thinned(pool, state, values.device)
        ref_values, ref_indices = reference_max_pool(
            body, x, k=pool.k, output_size=grid, lengths=lengths,
            pad_value=pool.pad_value, geometry=pool.geometry,
        )  # fmt: skip
        mismatches = int((indices.cpu() != ref_indices.cpu()).any(dim=-1).sum())

    inputs: list[Tensor] = [p for p in pool.parameters() if p.requires_grad]
    if x.requires_grad:
        inputs.append(x)
    generator = torch.Generator().manual_seed(0)
    weights = torch.randn(values.shape, generator=generator, dtype=torch.float64, device="cpu")
    grads = _grads(values, weights, inputs)
    if resolve_group(pool.process_group) is not None:
        size = dist.get_world_size(pool.process_group)
        grads = [g.to(values.device, copy=True) for g in grads]
        for g in grads:
            dist.all_reduce(g, group=pool.process_group)
            g /= size
    ref_grads = _grads(ref_values, weights, inputs)

    value_ok, max_value_err = _compare(values, ref_values, atol, rtol)
    grad_ok, max_grad_err = True, 0.0
    for g, rg in zip(grads, ref_grads, strict=True):
        close, err = _compare(g, rg, atol, rtol)
        grad_ok = grad_ok and close
        max_grad_err = max(max_grad_err, err)
    return VerifyReport(
        ok=value_ok and grad_ok and mismatches == 0,
        max_value_err=max_value_err,
        index_mismatches=mismatches,
        max_grad_err=max_grad_err,
    )


class _Thinned(nn.Module):
    """
    A traced graph with the dropout masks of a pool's call, for the reference,
    which runs it on one whole sample after the other.
    """

    seed: Tensor

    def __init__(self, graph: nn.Module, seed: Tensor) -> None:
        super().__init__()
        self.graph = graph
        self.register_buffer("seed", seed)  # also tells the reference the device
        self.sample = 0

    def forward(self, x: Tensor) -> Tensor:
        ends = torch.tensor([x.shape[2:]], device=x.device)
        sample = torch.tensor([self.sample], device=x.device)
        self.sample += 1
        return self.graph(x, ends, Masks(self.seed, sample, torch.zeros_like(ends)))


def _thinned(pool: MaxPool | Reduce, state: Tensor, device: torch.device) -> nn.Module:
    """
    What the reference runs: the pool's body or, with active dropout, the body
    with the masks of the pool's call that found the RNG in `state`.
    """
    if not pool.traced:
        return pool.body
    analysis = analyze(pool.body, ndim=pool.geometry.ndim, traced=True)
    if not any(is_active(d.layer) for d in analysis.dropouts):
        return pool.body
    assert analysis.graph is not None
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(state)
        seed = draw_seed(device, resolve_group(pool.process_group))
    return _Thinned(analysis.graph, seed)


def _grads(values: Tensor, weights: Tensor, inputs: list[Tensor]) -> list[Tensor]:
    if not inputs or not values.requires_grad:
        return [torch.zeros_like(t) for t in inputs]
    loss = (values * weights.to(values.device, values.dtype)).sum()
    grads = torch.autograd.grad(loss, inputs, allow_unused=True)
    return [torch.zeros_like(t) if g is None else g for g, t in zip(grads, inputs, strict=True)]


def _compare(a: Tensor, b: Tensor, atol: float, rtol: float) -> tuple[bool, float]:
    a = a.detach().double().cpu()
    b = b.detach().double().cpu()
    same = (a == b) | (a.isnan() & b.isnan())  # inf - inf is NaN
    diff = (a - b).abs().masked_fill(same, 0.0).nan_to_num(nan=torch.inf, posinf=torch.inf)
    # NOTE: not `diff <= atol + rtol * |b|`, which any finite `a` passes where b is infinite.
    ok = bool(torch.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True).all())
    return ok, float(diff.max()) if diff.numel() else 0.0
