"""
Promises about one call: its input and lengths, modes changed before backward, the pool's own
attributes, dtypes and the state of the process.

    CUDA_VISIBLE_DEVICES= uv run python agent/experiments/promises/calls.py

Compared with plain torch, or, where noted, with the same call without the change.
"""

from __future__ import annotations

import os
import sys
import threading
import warnings
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor
from torch import nn

import cmpool

warnings.simplefilter("ignore")
D = torch.float64
KINDS: dict[str, dict[str, Any]] = {
    "windows": {},
    "tiles": {"algorithm": "tiles"},
    "mean": {"op": "mean"},
    "attention": {"op": "attention"},
}


def make_body(dtype: torch.dtype = D, p: float = 0.0) -> nn.Sequential:
    torch.manual_seed(1)
    drop = [nn.Dropout(p)] if p else []
    return nn.Sequential(nn.Conv1d(4, 6, 3, dtype=dtype), nn.Tanh(), *drop,
                         nn.Conv1d(6, 5, 3, dtype=dtype))  # fmt: skip


def make_pool(body: nn.Module, options: dict[str, Any], **more: Any) -> nn.Module:
    options = {"tile_size": 12, **options, **more}
    if options.get("op") == "attention":
        torch.manual_seed(2)
        options["op"] = cmpool.AttentionPool(5, hidden=3).to(D)
    return (cmpool.Reduce if "op" in options else cmpool.MaxPool)(body, **options)


def make_x(dtype: torch.dtype = D) -> Tensor:
    return torch.randn(2, 4, 60, dtype=D, generator=torch.manual_seed(0)).to(dtype)


def close(a: Tensor, b: Tensor, tolerance: float = 1e-9) -> bool:
    return a.shape == b.shape and bool(((a - b).abs() <= tolerance * (1 + b.abs())).all())


def report(name: str, run: Callable[[dict[str, Any]], str]) -> None:
    cells = []
    for options in KINDS.values():
        try:
            cells.append(run(options))
        except Exception as error:
            cells.append(f"raises {type(error).__name__}: {str(error)[:70]}".replace("\n", " "))
    print(f"| {name} | " + " | ".join(cells) + " |", flush=True)


def before_backward(change: Callable[..., Any], p: float = 0.0, leaf: bool = False) -> Callable:
    """Gradients with `change` between forward and backward against those without it."""

    def run(options: dict[str, Any]) -> str:
        grads = []
        for changed in (False, True):
            body = make_body(p=p)
            pool = make_pool(body, options, traced=bool(p))
            x = make_x().requires_grad_(leaf)
            lengths = torch.tensor([60, 31])
            torch.manual_seed(3)
            out = pool(x, lengths=lengths)
            if changed:
                change(pool, x, lengths)
            grads.append(torch.autograd.grad(out.square().sum(), list(pool.parameters())))
        ok = all(close(a, b) for a, b in zip(*grads, strict=True))
        return "equal" if ok else "SILENT gradients"

    return run


@torch.no_grad()
def fill(t: Tensor) -> None:
    t.fill_(1)


def attribute(name: str, value: Any, **expected: Any) -> Callable:
    """The pool after setting an attribute against a new pool made with that argument."""

    def run(options: dict[str, Any]) -> str:
        if name in ("k", "output_size", "algorithm") and "op" in options:
            return "-"
        body = make_body()
        pool = make_pool(body, options)
        x = make_x()
        pool(x)
        setattr(pool, name, value() if callable(value) else value)
        got = pool(x)
        want = make_pool(pool.body, options, **expected)(x)
        return "equal" if close(got, want) else "SILENT values"

    return run


def plain(options: dict[str, Any], y: Tensor, pool: nn.Module) -> Tensor:
    if options.get("op") == "attention":
        return pool.op(y)
    return y.mean(2) if "op" in options else y.amax(2)


def input_like(convert: Callable[[Tensor], Tensor], body: Callable = make_body) -> Callable:
    def run(options: dict[str, Any]) -> str:
        module = body()
        pool = make_pool(module, options)
        x = convert(make_x())
        try:
            want = plain(options, module(x), pool)
        except Exception as error:
            try:
                pool(x)
            except Exception as ours:
                return f"raises {type(ours).__name__} (torch too)"
            return f"ACCEPTED (torch: {type(error).__name__})"
        got = pool(x)
        ok = close(got.to(want.dtype), want, 1e-9 if want.dtype == D else 1e-2)
        return ("equal" if ok else "SILENT values") + (
            "" if got.dtype == want.dtype else f" {got.dtype}"
        )

    return run


class Returns(nn.Module):
    def __init__(self, wrap: Callable[[Tensor], Any]) -> None:
        super().__init__()
        self.body, self.wrap = make_body(), wrap

    def forward(self, x: Tensor) -> Any:
        return self.wrap(self.body(x))


def under(context: Callable[[], Any], setup: str = "call") -> Callable:
    """A pool made, called or differentiated under a context, against plain torch outside it."""

    def run(options: dict[str, Any]) -> str:
        out = []
        for traced in (False, True):
            body, x = make_body(), make_x()
            if setup == "make":
                with context():
                    pool = make_pool(body, options, traced=traced)
                got = pool(x)
                grads = torch.autograd.grad(got.sum(), list(body.parameters()))
            elif setup == "backward":
                pool = make_pool(body, options, traced=traced)
                got = pool(x)
                with context():
                    grads = torch.autograd.grad(got.sum(), list(body.parameters()))
            else:
                pool = make_pool(body, options, traced=traced)
                with context():
                    got = pool(x)
                    grads = torch.autograd.grad(got.sum(), list(body.parameters()))
            want = plain(options, body(x), pool)
            wants = torch.autograd.grad(want.sum(), list(body.parameters()))
            ok = close(got, want)
            ok_grads = all(close(a, b) for a, b in zip(grads, wants, strict=True))
            out.append(
                "equal" if ok and ok_grads else "SILENT " + ("gradients" if ok else "values")
            )
        return out[0] if out[0] == out[1] else f"{out[0]}, traced: {out[1]}"

    return run


class swap:
    """Set a process-wide setting for a while."""

    def __init__(self, get: Callable[[], Any], put: Callable[[Any], Any], value: Any) -> None:
        self.get, self.put, self.value = get, put, value

    def __enter__(self) -> None:
        self.old = self.get()
        self.put(self.value)

    def __exit__(self, *error: object) -> None:
        self.put(self.old)


def threads(options: dict[str, Any]) -> str:
    """One pool called and differentiated by 8 threads at once."""
    body, x = make_body(), make_x()
    pool = make_pool(body, options, traced=True)
    want = torch.autograd.grad(pool(x).sum(), list(body.parameters()))
    bad: list[Any] = []

    def work() -> None:
        for _ in range(20):
            got = torch.autograd.grad(pool(x).sum(), list(body.parameters()))
            if not all(close(a, b) for a, b in zip(got, want, strict=True)):
                bad.append(1)

    workers = [threading.Thread(target=work) for _ in range(8)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    return "SILENT gradients" if bad else "equal"


def twice(options: dict[str, Any]) -> str:
    body, x = make_body(), make_x()
    out = make_pool(body, options)(x).sum()
    a = torch.autograd.grad(out, list(body.parameters()), retain_graph=True)
    b = torch.autograd.grad(out, list(body.parameters()))
    return "equal" if all(close(u, v) for u, v in zip(a, b, strict=True)) else "SILENT gradients"


def header(title: str) -> None:
    print(
        f"\n## {title}\n\n| Case | " + " | ".join(KINDS) + " |\n" + "|---" * (len(KINDS) + 1) + "|"
    )


def main() -> None:
    header("Changed between forward and backward")
    report("x overwritten", before_backward(lambda pool, x, n: fill(x)))
    report("x overwritten, x through .data", before_backward(lambda pool, x, n: x.data.fill_(1)))
    report("x overwritten, x needs grad", before_backward(lambda pool, x, n: fill(x), leaf=True))
    report("lengths overwritten", before_backward(lambda pool, x, n: n.fill_(20)))
    report("active dropout: pool.eval()", before_backward(lambda pool, x, n: pool.eval(), p=0.5))
    report(
        "active dropout: p changed",
        before_backward(lambda pool, x, n: setattr(pool.body[2], "p", 0.1), p=0.5),
    )
    report(
        "active dropout: seed changed",
        before_backward(lambda pool, x, n: torch.manual_seed(9), p=0.5),
    )
    report(
        "pool.tile_size changed", before_backward(lambda pool, x, n: setattr(pool, "tile_size", 30))
    )
    report("pool.op changed", before_backward(lambda pool, x, n: setattr(pool, "op", "sum")))

    header("An attribute of the pool set after it was made, against a new pool")
    report("k = 3", attribute("k", 3, k=3))
    report("output_size = 2", attribute("output_size", 2, output_size=2))
    report("algorithm = 'tiles'", attribute("algorithm", "tiles", algorithm="tiles"))
    report("tile_size = 20", attribute("tile_size", 20, tile_size=20))
    report("traced = True", attribute("traced", True, traced=True))
    report(
        "body = another, same geometry",
        attribute("body", lambda: make_body().requires_grad_(False)),
    )
    report("body = another, other geometry", attribute("body", lambda: nn.Conv1d(4, 5, 7, dtype=D)))

    header("Input")
    report("float32 x, float64 body", input_like(lambda x: x.float()))
    report("float64 x, float32 body", input_like(lambda x: x, lambda: make_body(torch.float32)))
    report("float16", input_like(lambda x: x.half(), lambda: make_body(torch.float16)))
    report("bfloat16", input_like(lambda x: x.bfloat16(), lambda: make_body(torch.bfloat16)))
    report("complex", input_like(lambda x: x.cfloat(), lambda: make_body(torch.complex64)))
    report("integer x", input_like(lambda x: x.long()))
    report("strided view", input_like(lambda x: x.repeat_interleave(2, 2)[..., ::2]))
    report("transposed", input_like(lambda x: x.mT.contiguous().mT))
    report("expanded batch", input_like(lambda x: x[:1].expand(3, -1, -1)))
    report("negative view", input_like(lambda x: torch._neg_view(x)))
    report("sparse", input_like(lambda x: x.to_sparse()))
    report("wrong channels", input_like(lambda x: x[:, :3]))
    report("no batch dim", input_like(lambda x: x[0]))
    report("no channels", input_like(lambda x: x[:, :0]))

    header("Body output")
    report("tuple", input_like(lambda x: x, lambda: Returns(lambda y: (y, y))))
    report("tuple of one", input_like(lambda x: x, lambda: Returns(lambda y: (y,))))
    report("dict", input_like(lambda x: x, lambda: Returns(lambda y: {"y": y})))
    report("complex", input_like(lambda x: x, lambda: Returns(lambda y: y * 1j)))
    report("bool", input_like(lambda x: x, lambda: Returns(lambda y: y > 0)))
    report("the input itself", input_like(lambda x: x, nn.Identity))

    header("State of the process")
    f32 = swap(torch.get_default_dtype, torch.set_default_dtype, torch.float16)
    det = swap(torch.are_deterministic_algorithms_enabled, torch.use_deterministic_algorithms, True)
    hooks = lambda: torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t)  # noqa: E731
    report("default dtype float16, make", under(lambda: f32, "make"))
    report("default dtype float16, call", under(lambda: f32))
    report("deterministic algorithms", under(lambda: det))
    report("detect_anomaly", under(torch.autograd.detect_anomaly))
    report("saved_tensors_hooks", under(hooks))
    report("save_on_cpu", under(torch.autograd.graph.save_on_cpu))
    report("made under no_grad", under(torch.no_grad, "make"))
    report("made under inference_mode", under(torch.inference_mode, "make"))
    report("made under autocast", under(lambda: torch.autocast("cpu"), "make"))
    report("backward under autocast", under(lambda: torch.autocast("cpu"), "backward"))
    report("backward under no_grad", under(torch.no_grad, "backward"))
    report("8 threads, one pool", threads)
    report("backward twice", twice)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # after errors in backward, torch can abort when Python exits (promises.md)
