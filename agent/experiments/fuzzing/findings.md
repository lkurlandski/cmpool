# Findings of the fuzzing round of 2026-12-23

`open_findings.py` reproduces the open ones that have a line there (marked *). "Silent" means wrong
results without an error.

## A. Open, for the maintainer, most serious first

| # | What happens | Kind | Recommendation |
|---|---|---|---|
| A4* | `pad_value=0.5` with integer input is truncated to 0 (5.6% off in the example); `pad_value=-1.5` with uint8 raises a raw overflow error. | silent / raw error | Raise a ValueError if the input's dtype can't hold `pad_value`. |
| A5* | If the body itself is one leaf layer or a `@cmpool.local` module, the analysis cache keeps it alive forever. `Sequential` bodies are freed. | memory leak | Fix; the cached graph must not hold the body. No API change, but it touches the cache, so left for review. |
| A6* | Empty batches raise raw errors ("not enough values to unpack", "Dimension out of range"); torch returns `(0, C)`. | raw error | Return `(0, C)`, or a clear ValueError. |
| A7* | A body with integer output crashes in `MaxPool` with a raw overflow error. | raw error | Clear error. |
| A8* | `verify` says `ok=False` when results contain inf or NaN, even if they are equal. | false alarm | Compare with `equal_nan` and equal infinities. |
| A9* | Float `lengths` are truncated silently; bool `lengths`, `tile_size=True` and `Geometry(True)` are accepted. | lax | Reject float and bool. |
| A10* | `tile_size=np.int64(8)` gives "object is not iterable". | unclear error | Accept through `operator.index`. |
| A11 | The slow-copy warning appears at every call and points into `functional.py`. | annoyance | Warn once per pool, with the right `stacklevel`. |
| A12 | A parametrized custom module as body part is taken for a leaf: "Cannot tell how many spatial dims". Old-style `weight_norm` or pruning on a custom module's own parameter is rejected with `traced=True`. | misleading error | Better message. |
| A13 | A body without parameters plus an `AttentionPool` on the GPU, with CPU input: raw device mismatch. | raw error | Take the device from the op, too. |
| A14* | `torch.func.grad` over "tiles" or `Reduce` raises, and so does `set_checkpoint_debug_enabled(True)`. | torch limit | The first is documented now. |

A1-A3 were decided and fixed: B9-B11.

## B. Fixed on `dev`, with tests

1. **Silent.** NaN or huge values past a sample's end changed other results: fast convolution kernels
   mix nearby positions. 39 of 162 small 2D float32 cases on the GPU, 26 of 72 1D bfloat16 cases on
   the CPU; afterwards none. Not seen at 300x300. Such input is now always zeroed (cost: D101).
2. **Silent.** With `traced=True`, `functional_call` baked the swapped parameters into the graph, and
   later calls used them.
3. Making pools in several threads failed and left `nn.Module.__call__` patched.
4. A pool made under `inference_mode`, with constants in `forward`, could not train afterwards.
5. `verify`, `check` and the first `strict=False` call overwrote the user's input if the body works in
   place.
6. `torch.matmul(h, other=w)` raised a KeyError; `F.linear` with a 1-D weight was rejected.
7. `torch.set_default_device("cuda")` made most pools, streams and `verify` raise.
8. Pinned input made with `expand` raised "invalid pitch argument".
9. **Silent** (was A1, D103). A forward hook that mixes positions on a torch layer, or a replaced
   `forward` on one, was accepted.
10. **Silent** (was A2, D104). `spectral_norm` in train mode: 1-38% off after a large weight change.
11. **Silent** (was A3, D105). `functional_call` with "tiles" or `Reduce`: wrong gradients. An optimizer
    step before backward, documented until now, raises too.

## C. Torch's own (D96), nothing to do

- `BatchNorm2d/3d` in eval mode on the CPU: wrong weight gradients if a size-1 axis has an unusual
  stride (`torch_batchnorm.py`).
- `F.hardtanh` on the CPU: the gradient at NaN is 0 or 1 depending on the tensor's size.
- `0 * inf`: which gradients are NaN with infinite input depends on the tiles.
- `IndexError: unordered_map::at` once, from plain autograd in the reference on the GPU (seed 62).

## D. What was fuzzed

Clean at the end, except for the torch issues above:

| Tool | Covers | Amount |
|---|---|---|
| `fuzz_options.py` | random bodies with every option; float64, float32, bf16, f16, 3D, dropout, GPU, compiled | mostly 500-1500 cases per seed, about 35 seeds; inductor only 4 x 15 |
| `fuzz_structure.py` | nested, shared, `@local`, pruned modules, changed between calls | 4 x 300, 4 x 250 |
| `fuzz_calls.py` | every spelling of the allowed calls | 4,781 accepted and equal, 1,441 rejected |
| `fuzz_distributed.py` | `process_group`, 2-4 gloo ranks on the CPU | 977 compared |
| `fuzz_second_order.py` | gradients of gradients | 1,000 |
| `fuzz_ties.py` | exact ties, inf, NaN, streams | 4,887 |
| `fuzz_loose.py` | `strict=False`, interleaved streams | 4,800 calls, 2,400 streams |
| `demos`-like loop | memory over 2,000-4,700 training steps on the GPU | flat |

Earlier bf16 failures (seeds 41 and 43, gradients) no longer occur; the cause was not established, the
zeroing in B1 is likely. Compiled seeds 22 and 23 ran out of time.

Not done: two-GPU tests (need permission), torch 2.14 / Python 3.10, the release guard, ROCm, `fuzz_ties`
and `fuzz_loose` on the GPU.

After the fixes of A1-A3: `fuzz_options` seeds 81-83 and 91-93 (dropout), `fuzz_structure` 84-88,
`fuzz_distributed` 87, `fuzz_second_order` 88 and `fuzz_loose` 89 are clean.
