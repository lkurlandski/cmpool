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
from cmpool._validation import _compare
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


class _SizeInGradient(torch.autograd.Function):
    """The identity, with a gradient that depends on the size of the tile."""

    @staticmethod
    def forward(ctx: Any, x: Tensor) -> Tensor:
        ctx.size = x.shape[-1]
        return x.clone()

    @staticmethod
    def backward(ctx: Any, *grads: Tensor) -> Tensor:
        return grads[0] * ctx.size


@cmpool.local(receptive_field=1)
class _WrongGradient(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return _SizeInGradient.apply(x)


@pytest.mark.parametrize("of", ["parameters", "input"])
def test_verify_reports_wrong_gradients(of: str) -> None:
    """The values are right, so only the comparison of gradients can notice."""
    body = _WrongGradient() if of == "input" else nn.Sequential(_body(), _WrongGradient())
    x = torch.randn(2, 2, 50, dtype=torch.float64, requires_grad=of == "input")
    report = verify(MaxPool(body, tile_size=10), x)
    assert not report.ok
    assert report.max_value_err < 1e-12 and report.max_grad_err > 1e-3


def test_verify_leaves_grads_untouched() -> None:
    body = _body()
    verify(MaxPool(body, geometry=_GEOMETRY), torch.randn(2, 2, 50, dtype=torch.float64))
    assert all(p.grad is None for p in body.parameters())


@pytest.mark.parametrize("pool", [MaxPool, Reduce])
def test_geometry_does_not_replace_the_proof(pool: Any) -> None:
    """Without strict=False, giving the geometry must not make an unproven body acceptable."""
    with pytest.raises(ValueError, match="strict=False"):
        pool(_Untraceable(), geometry=_GEOMETRY)


class _Untraceable(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = _body()

    def forward(self, x: Tensor) -> Tensor:
        return self.body(x if x.sum() > 0 else -x)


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
    calls = []
    body.register_forward_hook(lambda *_: calls.append(1))
    assert probe(body, _GEOMETRY, x, device=_CPU)
    assert calls
    calls.clear()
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


def _hooked(hook: Any, pre: bool = False) -> nn.Sequential:
    body = nn.Sequential(nn.Conv1d(4, 4, 3, dtype=torch.float64), nn.Tanh())
    if pre:
        body[0].register_forward_pre_hook(hook)
    else:
        body[0].register_forward_hook(hook)
    return body


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("pre", [False, True])
def test_hooks_that_mix_positions_raise(traced: bool, pre: bool) -> None:
    def centered(t: Tensor) -> Tensor:
        return t - t.mean(2, keepdim=True)

    hook = (lambda m, a: (centered(a[0]),)) if pre else (lambda m, a, y: centered(y))
    x = torch.randn(2, 4, 60, dtype=torch.float64)
    for pool in (
        MaxPool(_hooked(hook, pre), traced=traced),
        Reduce(_hooked(hook, pre), op="sum", traced=traced),
    ):
        with pytest.raises(ValueError, match=r"body\.0 has forward hooks.*Probe failed"):
            pool(x)
        with pytest.raises(ValueError, match="Probe failed"):
            stream = pool.stream()
            stream.update(x)
            stream.result()


@pytest.mark.parametrize("traced", [False, True])
def test_local_hooks_are_allowed_and_later_ones_probed(traced: bool) -> None:
    body = _hooked(lambda m, a, y: 2 * y)
    pool = MaxPool(body, traced=traced)
    x = torch.randn(2, 4, 60, dtype=torch.float64)
    torch.testing.assert_close(pool(x), body(x).amax(2))
    pool.check(x)
    handle = body[1].register_forward_hook(lambda m, a, y: y - y.mean(2, keepdim=True))
    with pytest.raises(ValueError, match="Probe failed"):
        pool(x)
    with pytest.raises(ValueError, match="Probe failed"):  # not cached from the first check
        pool.check(x)
    handle.remove()
    torch.testing.assert_close(pool(x), body(x).amax(2))


def test_replaced_forward_of_a_layer_is_rejected() -> None:
    body = nn.Sequential(nn.Conv1d(4, 4, 3, dtype=torch.float64), nn.Tanh())
    body[1].forward = lambda x: 2 * x
    with pytest.raises(ValueError, match=r"body\.1 \(Tanh\) has its forward replaced"):
        MaxPool(body)
    x = torch.randn(2, 4, 60, dtype=torch.float64)
    with pytest.warns(UserWarning, match="forward replaced"):
        pool = MaxPool(body, geometry=Geometry(3), strict=False)
    torch.testing.assert_close(pool(x), body(x).amax(2))


@pytest.mark.parametrize("old", [False, True])
@pytest.mark.parametrize("traced", [False, True])
def test_spectral_norm_needs_eval_mode(old: bool, traced: bool) -> None:
    make = nn.utils.spectral_norm if old else nn.utils.parametrizations.spectral_norm
    body = nn.Sequential(make(nn.Conv1d(4, 4, 3, dtype=torch.float64)), nn.Tanh())
    pool = Reduce(body, op="sum", tile_size=8, traced=traced)
    x = torch.randn(2, 4, 60, dtype=torch.float64)
    with pytest.raises(ValueError, match=r"body\.0 has spectral_norm in train mode"):
        pool(x)
    body[0].eval()
    assert verify(pool, x).ok


def test_spectral_norm_updated_once_trains_like_torch() -> None:
    """The way out that the error message names."""
    make = nn.utils.parametrizations.spectral_norm
    torch.manual_seed(0)
    layer = make(nn.Conv1d(4, 4, 3, dtype=torch.float64))
    plain = make(nn.Conv1d(4, 4, 3, dtype=torch.float64))
    plain.load_state_dict(layer.state_dict())
    pool = MaxPool(nn.Sequential(layer), tile_size=8)
    x = torch.randn(2, 4, 60, dtype=torch.float64)
    optimizers = [torch.optim.SGD(m.parameters(), 0.5) for m in (layer, plain)]
    for _ in range(4):
        layer.train()
        _ = layer.weight
        layer.eval()
        outputs = pool(x), plain(x).amax(2)
        torch.testing.assert_close(*outputs)
        for y, optimizer in zip(outputs, optimizers, strict=True):
            optimizer.zero_grad()
            y.square().sum().backward()
            optimizer.step()


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_verify_takes_equal_infinities_and_nans_as_equal(value: float) -> None:
    x = torch.randn(2, 3, 30, dtype=torch.float64)
    x[0, 0] = value
    report = verify(MaxPool(nn.MaxPool1d(3, 1), tile_size=8), x)
    assert report.ok and report.max_value_err == 0


def test_compare_finds_infinities_and_nans_on_one_side() -> None:
    inf, nan = float("inf"), float("nan")
    for a, b in [(inf, 1.0), (1.0, inf), (inf, -inf), (nan, 1.0), (1.0, nan), (nan, inf)]:
        assert _compare(torch.tensor([a]), torch.tensor([b]), 1e-5, 1e-4) == (False, inf)
    same = torch.tensor([inf, -inf, nan, 1.0])
    assert _compare(same, same.clone(), 1e-5, 1e-4) == (True, 0.0)


class _Wrong(MaxPool):
    """A pool with a bug in one of its results."""

    def __init__(self, wrong: str) -> None:
        super().__init__(_body(), tile_size=20)
        self.wrong = wrong

    def forward(self, x: Tensor, *, return_indices: bool = False, **options: Any) -> Any:
        values, winners = super().forward(x, return_indices=True, **options)
        if self.wrong == "values":
            values = values + 1e-3
        elif self.wrong == "gradients":
            values = values + (values - values.detach())
        elif self.wrong == "first gradient":
            weight = self.body.get_parameter("0.weight").sum()
            values = values + (weight - weight.detach())
        elif self.wrong == "swapped gradients":  # those of the sum over channels stay right
            swapped = values.flip(1) - values
            values = values + (swapped - swapped.detach())
        elif self.wrong == "indices":
            winners = winners + 1
        return (values, winners) if return_indices else values


@pytest.mark.parametrize(
    "wrong", ["nothing", "values", "gradients", "first gradient", "swapped gradients", "indices"]
)
def test_verify_needs_everything_to_be_right(wrong: str) -> None:
    report = verify(_Wrong(wrong), torch.randn(2, 2, 60, dtype=torch.float64))
    assert report.ok == (wrong == "nothing")
    assert (report.max_value_err > 1e-6) == (wrong == "values")
    assert (report.max_grad_err > 1e-6) == ("gradient" in wrong)
    assert (report.index_mismatches > 0) == (wrong == "indices")


def test_probes_see_a_batch_axis_with_one_sample() -> None:
    """They need a second sample to notice that samples interact, so they make one."""

    @cmpool.local(receptive_field=1)
    class Centered(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return x + x.mean(dim=0, keepdim=True)

    pool = MaxPool(Centered(), geometry=Geometry(1))
    with pytest.raises(ValueError, match=r"batch|sample"):
        pool.check(torch.randn(1, 2, 30, dtype=torch.float64))
