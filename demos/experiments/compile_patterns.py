"""
M0 experiment: how should the constant-memory max pool integrate with torch.compile?

Patterns (design.md section 10):
  eager      : no compile (baseline).
  breakpool  : pool loop under torch.compiler.disable, body compiled by the pool, outer model
               compiled with a graph break at the pool.
  outeronly  : same, but only the outer model is compiled (is the body compiled inside the
               disabled region?).
  fulltrace  : outer model compiled, loop traced by dynamo.
  whileloop  : search pass as torch._higher_order_ops.while_loop (loop in-graph).

For each, run several input lengths and report correctness (vs full materialization), the number
of dynamo graphs compiled, and wall time per step.

Run: uv run python demos/experiments/compile_patterns.py [--device cuda]
"""

from __future__ import annotations

import argparse
import math
import time

import torch
from torch import Tensor
from torch import nn
from torch._dynamo.utils import counters
from torch._higher_order_ops import while_loop

R, S = 20, 8  # body below: conv(k8, s4) -> conv(k4, s2)
OUTS_PER_TILE = 64
TILE_IN = S * (OUTS_PER_TILE - 1) + R


def make_body() -> nn.Module:
    return nn.Sequential(
        nn.Conv1d(4, 16, 8, stride=4),
        nn.ReLU(),
        nn.Conv1d(16, 32, 4, stride=2),
    )


# ---------------------------------------------------------------------------------------------
# Prototype pool (1D, no lengths)
# ---------------------------------------------------------------------------------------------


def search_loop(body: nn.Module, x: Tensor, device: torch.device) -> Tensor:
    N = x.shape[-1]
    num_outputs = (N - R) // S + 1
    best_v = best_i = None
    for t in range(math.ceil(num_outputs / OUTS_PER_TILE)):
        p0 = t * OUTS_PER_TILE
        xt = x[..., p0 * S : p0 * S + TILE_IN]
        xt = nn.functional.pad(xt, (0, TILE_IN - xt.shape[-1]))
        y = body(xt.to(device, non_blocking=True))
        pos = p0 + torch.arange(OUTS_PER_TILE, device=device)
        y = y.masked_fill(pos >= num_outputs, -math.inf)
        v, i = y.max(-1)
        i = i + p0
        if best_v is None:
            best_v, best_i = v, i
        else:
            better = v > best_v
            best_v, best_i = torch.where(better, v, best_v), torch.where(better, i, best_i)
    assert best_i is not None
    return best_i


def search_while(body: nn.Module, x: Tensor, device: torch.device) -> Tensor:
    B, N = x.shape[0], x.shape[-1]
    num_outputs = (N - R) // S + 1
    num_tiles = -(-num_outputs // OUTS_PER_TILE)
    padded = S * (num_tiles * OUTS_PER_TILE - 1) + R
    x = nn.functional.pad(x, (0, padded - N))
    C = 32
    offsets = torch.arange(TILE_IN, device=x.device)
    lane = torch.arange(OUTS_PER_TILE, device=device)

    def cond(t, best_v, best_i):
        return t < num_tiles

    def step(t, best_v, best_i):
        p0 = t * OUTS_PER_TILE
        xt = x.index_select(-1, p0.to(x.device) * S + offsets)
        y = body(xt.to(device))
        pos = p0 + lane
        y = y.masked_fill(pos >= num_outputs, -math.inf)
        v, i = y.max(-1)
        i = i + p0
        better = v > best_v
        return t + 1, torch.where(better, v, best_v), torch.where(better, i, best_i)

    init = (
        torch.zeros((), dtype=torch.int64, device=device),
        torch.full((B, C), -math.inf, device=device, dtype=x.dtype),
        torch.zeros((B, C), dtype=torch.int64, device=device),
    )
    with torch.no_grad():
        _, _, best_i = while_loop(cond, step, init)
    return best_i


def recompute(body: nn.Module, x: Tensor, idx: Tensor, device: torch.device) -> Tensor:
    B, C = idx.shape
    idx = idx.to(x.device)
    offsets = idx.unsqueeze(-1) * S + torch.arange(R, device=x.device)  # (B, C, R)
    b = torch.arange(B, device=x.device).view(B, 1, 1)
    windows = x.permute(0, 2, 1)[b, offsets]  # (B, C, R, C_in)
    windows = windows.reshape(B * C, R, -1).permute(0, 2, 1).to(device)
    y = body(windows).view(B, C, C)  # (B, C_winner, C_out)
    return torch.diagonal(y, dim1=1, dim2=2)


class Pool(nn.Module):
    def __init__(self, body: nn.Module, mode: str):
        super().__init__()
        self.body = body
        self.mode = mode
        # Not a submodule: a registered OptimizedModule adds "_orig_mod." keys to state_dict.
        compiled = torch.compile(body) if mode == "breakpool" else body
        object.__setattr__(self, "compiled_body", compiled)
        self.device = torch.device("cpu")

    def forward(self, x: Tensor) -> Tensor:
        if self.mode == "fulltrace":
            return self._pool(x)
        if self.mode == "whileloop":
            return recompute(self.body, x, search_while(self.body, x, self.device), self.device)
        return self._pool_eager(x)

    def _pool(self, x: Tensor) -> Tensor:
        with torch.no_grad():
            idx = search_loop(self.compiled_body, x, self.device)
        return recompute(self.compiled_body, x, idx, self.device)

    @torch.compiler.disable
    def _pool_eager(self, x: Tensor) -> Tensor:
        return self._pool(x)


class Model(nn.Module):
    def __init__(self, mode: str):
        super().__init__()
        self.pool = Pool(make_body(), mode)
        self.head = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.pool(x)).squeeze(-1)


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------


def reference(model: Model, x: Tensor) -> Tensor:
    return model.head(model.pool.body(x).amax(-1)).squeeze(-1)


def run(mode: str, device: str, lengths: list[int], batch: int, host: bool) -> None:
    torch.manual_seed(0)
    torch.compiler.reset()
    counters.clear()
    model = Model(mode).to(device)
    model.pool.device = torch.device(device)
    ref_model = Model("eager").to(device)
    ref_model.load_state_dict(model.state_dict())
    fwd = model if mode == "eager" else torch.compile(model)

    status, times, first, peak = "ok", [], [], 0.0
    for n in lengths:
        x = torch.randn(batch, 4, n, device="cpu" if host else device)
        if host:
            x = x.pin_memory()
        try:
            model.zero_grad()
            t0 = time.perf_counter()
            out = fwd(x)
            out.sum().backward()
            first.append(time.perf_counter() - t0)
            ref_model.zero_grad()
            ref = reference(ref_model, x.to(device))
            ref.sum().backward()
            ok = torch.allclose(out, ref, atol=1e-4) and all(
                torch.allclose(p.grad, q.grad, atol=1e-4)
                for p, q in zip(model.parameters(), ref_model.parameters(), strict=True)
            )
            if not ok:
                status = f"MISMATCH at n={n}"
            del out, ref
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
            t0 = time.perf_counter()
            for _ in range(3):
                fwd(x).sum().backward()
            if device == "cuda":
                torch.cuda.synchronize()
                peak = (torch.cuda.max_memory_allocated() - base) / 2**20
            times.append((time.perf_counter() - t0) / 3 * 1e3)
        except Exception as e:
            status = f"FAIL at n={n}: {type(e).__name__}: {str(e).splitlines()[0][:150]}"
            break
    graphs = counters["stats"]["unique_graphs"]
    calls = counters["stats"]["calls_captured"]
    ms = " ".join(f"{t:.1f}" for t in times)
    print(
        f"{mode:10s} graphs={graphs:3d} ops={calls:5d} first_call_s={sum(first):6.1f} "
        f"peak_MiB(last)={peak:7.1f} ms/step=[{ms}] {status}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--modes", default="eager,breakpool,outeronly,fulltrace,whileloop")
    parser.add_argument("--outs-per-tile", type=int, default=64)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--host", action="store_true", help="keep input in pinned CPU memory")
    parser.add_argument("--lengths", default="5000,7013,9999,20000,33333,50000")
    args = parser.parse_args()
    global OUTS_PER_TILE, TILE_IN
    OUTS_PER_TILE = args.outs_per_tile
    TILE_IN = S * (OUTS_PER_TILE - 1) + R
    lengths = [int(n) for n in args.lengths.split(",")]
    print(
        f"torch {torch.__version__}, device {args.device}, batch {args.batch}, "
        f"outs/tile {OUTS_PER_TILE}, host {args.host}, lengths {lengths}"
    )
    for mode in args.modes.split(","):
        run(mode, args.device, lengths, args.batch, args.host)


if __name__ == "__main__":
    main()
