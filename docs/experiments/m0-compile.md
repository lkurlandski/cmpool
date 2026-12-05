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

## Follow-up 1: one `torch.compile(model)` call

Users compile the whole model once. Finding 2 means the pool must notice that and compile its
body. Test (scratch script, stem conv -> pool -> head, lengths 5k/10k/30k): the pool's `forward`
passes `torch.compiler.is_compiling()` into the disabled region. Under dynamo it arrives as `True`
(constant-folded at trace time), in eager as `False`. Outputs matched exactly; gradients to ~1e-8
with TF32 off (~1e-4 with cuDNN's default TF32, float noise). Body compiled for two shapes, no
recompiles across lengths, clean state_dict keys.

## Follow-up 2: graph break (B) vs custom op (E)

Script: `demos/experiments/compile_b_vs_e.py`.

- **B**: the pool (search and recompute) runs behind `torch.compiler.disable`; the body is
  compiled internally when the caller is being compiled.
- **E**: the search pass is an opaque `torch.library.custom_op` returning winner indices of fixed
  shape; the recompute is ordinary code traced by the caller's compile.

Lengths 5k/30k/100k; outputs and all parameter gradients against full materialization ("ok" =
max diff ~1e-7). DDP and FSDP2 on 2 GPUs.

```
scenario                                  B                         E
eager, compile, backend=aot_eager         ok                        ok
fullgraph=True                            FAILS                     ok
mode="reduce-overhead" (device/host in)   ok                        ok
compiled autograd                         ok                        ok
DDP eager / compiled                      ok                        ok
FSDP2 root, eager / compiled              ok                        ok
FSDP2 body+root, compiled                 ok, body NOT compiled     ok
checkpoint around pool, compiled          ok, body NOT compiled     ok
autocast active inside search             yes                       NO (fp32 search, bf16 recompute)
search passes per step with checkpoint    2                         2
```

Where they differ:

- E has no graph break: `fullgraph=True` works and CUDA graphs / fusion span the pool. The
  caller's compile options apply to E's recompute; B compiles with its own options.
- B detects compilation only if dynamo traces the pool's `forward`; nested under a checkpoint or an
  FSDP-wrapped body it silently ran the body uncompiled. An explicit `compile_options` dict fixes
  this (always compile).
- E's op boundary drops dispatcher state. Autocast was off inside the op; it would have to be
  recorded and re-entered by hand, and `vmap` would need a rule or an error. B inherits all of it.
- E needs a registry from key to pool (a custom op cannot take a module); in the prototype a
  `deepcopy` keeps the key, so the copy would search with the original's weights (by inspection,
  not run).
- Neither design avoids the second search under activation checkpointing (the checkpoint re-runs
  the forward). Normal training searches once.
- Not verified: the cudagraph skip counter read 0 for both; actual capture was not checked.

## Decision (D42)

B, with a `compile_options` argument (`None`: follow the caller's compile with default options;
dict: always compile with these; `False`: never). B gets autocast (D41) and other ambient state
for free and is much simpler. Its costs (no `fullgraph=True`, CUDA graphs split at the pool,
non-default compile options stated twice) were judged minor. E is the option to revisit if
`fullgraph=True` or CUDA graphs across the pool become requirements; it would need autocast
forwarding, a `deepcopy`-safe registry and a `vmap` error.
