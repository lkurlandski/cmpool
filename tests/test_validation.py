"""Tests for body validation (probes, strict=False, verify)."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import Tensor
from torch import nn

import cmpool
from cmpool import AttentionPool
from cmpool import Geometry
from cmpool import MaxPool
from cmpool import Reduce
from cmpool import verify
from cmpool._reference import reference_max_pool
from cmpool._validation import probe
from cmpool.functional import max_pool

_GEOMETRY = Geometry(9, 2)


def _body() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv1d(2, 4, 5, stride=2), nn.Tanh(), nn.Conv1d(4, 3, 3)).double()


@cmpool.local(receptive_field=9, stride=2)
class _GlobalMean(nn.Module):
    """
    Invalid body, falsely declared local: adds the mean over all positions, so
    tiles see different values.
    """

    def __init__(self) -> None:
        super().__init__()
        self.body = _body()

    def forward(self, x: Tensor) -> Tensor:
        y = self.body(x)
        return y + y.mean(dim=2, keepdim=True)


def test_verify_accepts_valid_pool() -> None:
    pool = MaxPool(_body(), geometry=_GEOMETRY, tile_size=20, pad_value=0.0)
    x = torch.randn(3, 2, 120, dtype=torch.float64, requires_grad=True)
    report = verify(pool, x, lengths=torch.tensor([120, 50, 4]))
    assert report.ok
    assert report.index_mismatches == 0
    assert report.max_value_err < 1e-12 and report.max_grad_err < 1e-12


def test_verify_accepts_grid_pool() -> None:
    pool = MaxPool(_body(), output_size=7, tile_size=20)
    x = torch.randn(3, 2, 120, dtype=torch.float64, requires_grad=True)
    report = verify(pool, x, lengths=torch.tensor([120, 50, 17]))
    assert report.ok
    assert report.index_mismatches == 0
    assert report.max_value_err < 1e-12 and report.max_grad_err < 1e-12


def test_verify_accepts_top_k_pool() -> None:
    pool = MaxPool(_body(), k=4, tile_size=20)
    x = torch.randn(3, 2, 120, dtype=torch.float64, requires_grad=True)
    report = verify(pool, x, lengths=torch.tensor([120, 50, 17]))
    assert report.ok
    assert report.max_value_err < 1e-12 and report.max_grad_err < 1e-12


@pytest.mark.parametrize("op", ["sum", "mean", "logsumexp", "attention", "gated"])
def test_verify_accepts_reduce(op) -> None:
    if op in ("attention", "gated"):
        options: dict[str, Any] = (
            {"hidden": 5, "gated": True, "queries": 3} if op == "gated" else {}
        )
        op = AttentionPool(3, **options).double()
        with torch.no_grad():
            op.query.normal_()
    pool = Reduce(_body(), op=op, tile_size=20, pad_value=0.0)
    x = torch.randn(3, 2, 120, dtype=torch.float64, requires_grad=True)
    report = verify(pool, x, lengths=torch.tensor([120, 50, 4]))
    assert report.ok
    assert report.index_mismatches == 0
    assert report.max_value_err < 1e-12 and report.max_grad_err < 1e-12


def test_verify_reports_non_local_body_in_reduce() -> None:
    # Not "sum": adding the tile mean doubles each tile's sum, as it does the full sum.
    pool = Reduce(_GlobalMean(), op="logsumexp", geometry=_GEOMETRY, tile_size=20)
    report = verify(pool, torch.randn(2, 2, 120, dtype=torch.float64))
    assert not report.ok
    assert report.max_value_err > 1e-3


def test_verify_reports_non_local_body() -> None:
    pool = MaxPool(_GlobalMean(), geometry=_GEOMETRY, tile_size=20)
    report = verify(pool, torch.randn(2, 2, 120, dtype=torch.float64))
    assert not report.ok
    assert report.max_value_err > 1e-3


def test_verify_leaves_grads_untouched() -> None:
    body = _body()
    verify(MaxPool(body, geometry=_GEOMETRY), torch.randn(2, 2, 50, dtype=torch.float64))
    assert all(p.grad is None for p in body.parameters())


################################################################################
# Probes
################################################################################


def _declared(forward, geometry: Geometry = _GEOMETRY) -> nn.Module:
    """
    A body that wraps `_body()` with `forward(self, x)` and is (perhaps
    falsely) declared local with `geometry`.
    """
    cls = type("Declared", (nn.Module,), {"forward": forward})
    cls = cmpool.local(receptive_field=geometry.receptive_field, stride=geometry.stride)(cls)
    module = cls()
    module.body = _body()
    return module


_CPU = torch.device("cpu")


def test_probes_pass_on_valid_body_and_are_cached() -> None:
    body = _body()
    x = torch.randn(2, 2, 200, dtype=torch.float64)
    assert probe(body, _GEOMETRY, x, device=_CPU)
    calls = []
    body.register_forward_hook(lambda *_: calls.append(1))
    assert probe(body, _GEOMETRY, x, device=_CPU)
    assert not calls


def test_probes_skip_input_smaller_than_receptive_field() -> None:
    assert not probe(_body(), _GEOMETRY, torch.randn(1, 2, 8, dtype=torch.float64), device=_CPU)


@pytest.mark.parametrize(
    ("forward", "geometry", "match"),
    [
        (lambda s, x: s.body(x), Geometry(9, 1), r"\(shape\)"),
        (lambda s, x: s.body(x) + 0.1 * torch.randn_like(s.body(x)), _GEOMETRY, "determinism"),
        (lambda s, x: s.body(x) - s.body(x).mean(dim=0), _GEOMETRY, "batch independence"),
        (lambda s, x: s.body(x).cumsum(dim=2), _GEOMETRY, "receptive field|tiling"),
        (lambda s, x: s.body(x) * torch.arange(s.body(x).shape[-1]), _GEOMETRY, "tiling"),
        (
            lambda s, x: s.body(x) + s.body(x).mean(dim=2, keepdim=True),
            _GEOMETRY,
            "receptive field",
        ),
    ],
    ids=["shape", "determinism", "batch", "receptive_field", "positional", "global_mean"],
)
def test_probe_catches_invalid_body(forward, geometry, match) -> None:
    body = _declared(forward, geometry)
    with pytest.raises(ValueError, match=f"Probe failed .*({match})"):
        probe(body, geometry, torch.randn(2, 2, 200, dtype=torch.float64), device=_CPU)


def test_probe_perturbs_token_inputs_with_valid_tokens() -> None:
    class Tokens(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(10, 4)
            self.conv = nn.Conv1d(4, 3, 3)

        def forward(self, x: Tensor) -> Tensor:
            return self.conv(self.embed(x.squeeze(1)).mT)

    x = torch.randint(10, (1, 1, 100))
    assert probe(Tokens(), Geometry(3), x, device=_CPU)


def test_max_pool_module_check_runs_probes() -> None:
    pool = MaxPool(_body())
    pool.check(torch.randn(1, 2, 100, dtype=torch.float64))
    with pytest.raises(ValueError, match="too small to probe"):
        pool.check(torch.randn(1, 2, 5, dtype=torch.float64))
    bad = MaxPool(_GlobalMean())
    with pytest.raises(ValueError, match="Probe failed"):
        bad.check(torch.randn(2, 2, 100, dtype=torch.float64))


################################################################################
# strict=False
################################################################################


class _Flip(nn.Module):
    """
    Valid body with an op static analysis does not know (flip along `dim`).
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.body = _body()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        return torch.flip(self.body(x), dims=[self.dim])


def test_unknown_op_is_rejected_in_strict_mode_with_a_hint() -> None:
    with pytest.raises(ValueError, match=r"not on the static-analysis allowlist.*strict=False"):
        MaxPool(_Flip(1))


def test_non_strict_requires_geometry_for_unproven_body() -> None:
    with pytest.raises(ValueError, match="pass geometry= as well"):
        MaxPool(_Flip(1), strict=False)


def test_non_strict_runs_probes_and_matches_reference() -> None:
    body = _Flip(1)
    x = torch.randn(2, 2, 150, dtype=torch.float64)
    with pytest.warns(UserWarning, match="relies on empirical probes"):
        values = max_pool(body, x, geometry=_GEOMETRY, strict=False, tile_size=30)
    reference, _ = reference_max_pool(body, x, geometry=_GEOMETRY)
    torch.testing.assert_close(values, reference)


def test_non_strict_probes_reject_invalid_unknown_op() -> None:
    with pytest.raises(ValueError, match="Probe failed"), pytest.warns(UserWarning):
        max_pool(_Flip(2), torch.randn(2, 2, 150).double(), geometry=_GEOMETRY, strict=False)


def test_non_strict_still_rejects_known_invalid_ops() -> None:
    body = nn.Sequential(nn.Conv1d(2, 2, 3), nn.GroupNorm(1, 2))
    with pytest.raises(ValueError, match="GroupNorm"):
        MaxPool(body, geometry=Geometry(3), strict=False)


class _SplitChannels(nn.Module):
    """
    Valid body whose reshape passes the spatial size (view over channels only).
    """

    def __init__(self) -> None:
        super().__init__()
        self.body = _body()

    def forward(self, x: Tensor) -> Tensor:
        y = self.body(x)
        return y.view(y.shape[0], 3, 1, y.shape[-1]).sum(dim=2)


def test_non_strict_accepts_reshape_that_uses_the_size() -> None:
    with pytest.raises(ValueError, match="reshapes"):
        MaxPool(_SplitChannels())
    with pytest.warns(UserWarning, match="reshapes") as record:
        MaxPool(_SplitChannels(), geometry=_GEOMETRY, strict=False)
    assert "strict=False and geometry=" not in str(record[0].message)


def test_checks_leave_the_input_alone():
    """Also if the body writes to its input, which the pool itself allows."""
    body = nn.Sequential(nn.ReLU(inplace=True), nn.Conv1d(4, 4, 3, dtype=torch.float64))
    pool = MaxPool(body, tile_size=8)
    x = torch.randn(2, 4, 40, dtype=torch.float64)
    before = x.clone()
    pool.check(x)
    assert verify(pool, x).ok
    assert verify(pool, x.clone().requires_grad_()).ok
    assert torch.equal(x, before)


def test_probe_accepts_a_body_that_scales_its_input_in_place():
    class Body(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv1d(4, 4, 3, dtype=torch.float64)

        def forward(self, x):
            return self.conv(x.mul_(2))

    x = torch.randn(2, 4, 40, dtype=torch.float64)
    MaxPool(Body()).check(x)
