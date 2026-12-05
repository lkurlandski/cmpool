"""
Body validation (body-validation.md). For now: the end-to-end `verify` check.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from cmpool._reference import reference_max_pool
from cmpool.modules import MaxPool

__all__ = [
    "VerifyReport",
    "verify",
]


@dataclass(frozen=True)
class VerifyReport:
    """
    Result of `verify`.

    Attributes:
        ok: Values and gradients are within tolerance and all winners agree.
        max_value_err: Largest absolute difference of the pooled values.
        index_mismatches: Number of (b, c) whose winner position differs.
        max_grad_err: Largest absolute difference over all compared gradients.
    """

    ok: bool
    max_value_err: float
    index_mismatches: int
    max_grad_err: float


def verify(
    pool: MaxPool,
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
    winner indices and gradients of a random linear loss with respect to the
    body's parameters, and to `x` if it requires grad. Use it in your test
    suite; it reports rather than raises. Tolerances are elementwise,
    `|a - b| <= atol + rtol * |b|`. With TF32 or reduced precision, loosen them
    and expect a few index mismatches between near-equal values.

    Args:
        pool: The pool to check.
        x: Input of shape (B, C_in, *N).
        lengths: (B,) or (B, ndim) valid extents, as for the pool.
        atol: Absolute tolerance.
        rtol: Relative tolerance.

    Returns:
        A `VerifyReport`. Does not touch any `.grad`.
    """
    values, indices = pool(x, lengths=lengths, return_indices=True)
    ref_values, ref_indices = reference_max_pool(
        pool.body, x, lengths=lengths, pad_value=pool.pad_value, geometry=pool.geometry
    )

    inputs: list[Tensor] = [p for p in pool.body.parameters() if p.requires_grad]
    if x.requires_grad:
        inputs.append(x)
    generator = torch.Generator().manual_seed(0)
    weights = torch.randn(values.shape, generator=generator, dtype=torch.float64)
    grads = _grads(values, weights, inputs)
    ref_grads = _grads(ref_values, weights, inputs)

    value_ok, max_value_err = _compare(values, ref_values, atol, rtol)
    grad_ok, max_grad_err = True, 0.0
    for g, rg in zip(grads, ref_grads, strict=True):
        close, err = _compare(g, rg, atol, rtol)
        grad_ok = grad_ok and close
        max_grad_err = max(max_grad_err, err)
    mismatches = int((indices.cpu() != ref_indices.cpu()).any(dim=-1).sum())
    return VerifyReport(
        ok=value_ok and grad_ok and mismatches == 0,
        max_value_err=max_value_err,
        index_mismatches=mismatches,
        max_grad_err=max_grad_err,
    )


def _grads(values: Tensor, weights: Tensor, inputs: list[Tensor]) -> list[Tensor]:
    if not inputs or not values.requires_grad:
        return [torch.zeros_like(t) for t in inputs]
    loss = (values * weights.to(values.device, values.dtype)).sum()
    grads = torch.autograd.grad(loss, inputs, allow_unused=True)
    return [torch.zeros_like(t) if g is None else g for g, t in zip(grads, inputs, strict=True)]


def _compare(a: Tensor, b: Tensor, atol: float, rtol: float) -> tuple[bool, float]:
    a = a.detach().double().cpu()
    b = b.detach().double().cpu()
    diff = (a - b).abs()
    ok = bool((diff <= atol + rtol * b.abs()).all())
    return ok, float(diff.max()) if diff.numel() else 0.0
