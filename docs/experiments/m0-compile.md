# M0 experiment: torch.compile integration

Script: `demos/experiments/compile_patterns.py` (self-contained 1D prototype pool; body
conv(k8,s4) -> ReLU -> conv(k4,s2), R=20, S=8, 32 channels; head = 2-layer MLP). torch 2.15.0,
one L40S. Each pattern runs a sequence of input lengths and checks output and all parameter
gradients against full materialization (`body(x).amax(-1)`).

## Patterns

- **eager**: no compile.
- **breakpool**: pool loop under `torch.compiler.disable`; the pool calls a `torch.compile`d body;
  the outer model is compiled and graph-breaks at the pool (design section 10 hypothesis).
- **outeronly**: as breakpool, but only the outer model is compiled.
- **fulltrace**: outer model compiled; dynamo traces the Python tile loop.
- **whileloop**: search pass as `torch._higher_order_ops.while_loop` over tile index (loop
  in-graph), recompute as usual.

## Results

Graphs = dynamo graphs compiled over the whole length sequence. Peak = extra device memory during
a training step at the last length (input excluded).

Small (B=4, 64 outputs/tile, lengths 5k..50k, 6 lengths):

```
mode       graphs  first-call s  ms/step at 50k  correct
eager           0           0.3            12.9  yes
breakpool       3           1.2            20.0  yes
outeronly       1           0.3            15.8  yes
fulltrace       6          43.6             4.6  yes
whileloop       2           1.8            11.1  yes
```

Large (B=16, 2048 outputs/tile, lengths 100k..1M, 5 lengths), input on device / pinned host:

```
mode       graphs  first-call s  peak MiB  ms/step at 1M (dev / host)
eager           0           0.5      16.0          12.3 / 45.0
breakpool       3           4.1      16.0          13.2 / 48.5
outeronly       1           0.2      16.0          10.2 / 82.6
fulltrace       5          62.6      56.3           6.7 / 25.3  (host: MISMATCH at 1M)
whileloop       2           4.8     256.2           9.1 / 101.4 (host peak 8.4)
```

## Findings

1. **breakpool works as hypothesized.** Correct values and gradients; exactly 3 graphs (body at
   tile shape, body at recompute shape, head), no recompiles across lengths, flat memory. This
   confirms the fixed tile shape (last tile padded) and fixed recompute shape `U = B*C_out*k`
   (D31): either one becoming length-dependent would recompile per input.
2. **Compiling the outer model does not compile the body** inside the disabled region
   (outeronly: 1 graph, the head). So the pool itself must call a compiled body.
3. **A compiled body must not be a registered submodule**: `torch.compile(module)` returns an
   `OptimizedModule`, which adds `_orig_mod.` to state_dict keys. Register the plain body; keep
   the compiled callable as a plain attribute.
4. **fulltrace is unusable**: dynamo unrolls the loop, so it recompiles per tile count (one graph
   per length here), first calls take 40-75 s, and memory grows with the unrolled graph. It also
   gave a numerical mismatch with pinned-host input at 1M (not investigated, since the pattern is
   rejected anyway).
5. **while_loop works but does not fit constant memory.** It needs the whole input on device and
   padded to whole tiles (an O(T) copy: 256 MiB at 1M), and with host input it runs the slicing on
   CPU inside the graph (2x slower than eager). It is also a private API
   (`torch._higher_order_ops`). Not worth it now; recheck if it becomes public and supports host
   tensors.
6. Speed: for this tiny body, compile does not speed up the tile loop (per-call guard overhead
   roughly cancels kernel fusion). Real bodies are heavier; benchmark in M8, not a blocker.

## Recommendation

Adopt breakpool: eager tile loop behind `torch.compiler.disable`, compiled body called with one
tile shape and one recompute shape, graph break at the pool. Open question for the maintainer:
how the user asks for a compiled body (see `docs/status.md`).
