# Findings of the fuzzing round of 2026-12-23

`open_findings.py` shows what happens now for those that were open at first (A1-A14). "Silent" means
wrong results without an error.

## A. Open

None. A1-A3 are B9-B11, and A4-A13 are B12-B21. A14 (`torch.func.grad` over "tiles" or `Reduce`, and
`set_checkpoint_debug_enabled(True)`) is a limit of torch and only documented.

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

12. **Silent** (was A4, D107). `pad_value=0.5` with integer input was truncated to 0, and 1e10 with
    float16 input became infinite.
13. Memory leak (was A5, D106): single-layer and `@cmpool.local` bodies were never freed.
14. Empty batches raised raw errors (was A6); they give empty results now.
15. Integer body output crashed in `MaxPool` with a raw overflow error (was A7).
16. `verify` said `ok=False` for equal infinities or NaNs (was A8).
17. Float and bool `lengths` and bool sizes were accepted (was A9).
18. NumPy ints as sizes gave an unclear error (was A10).
19. The slow-copy warning came at every call and pointed into cmpool (was A11).
20. Unclear errors for custom modules with a parametrization, old `weight_norm` or pruning (was A12).
21. A body without tensors with an `AttentionPool` on the GPU and CPU input: device mismatch (was A13).
22. **Silent**, found while fixing A12. With `traced=True`, a layer whose `forward` was replaced a second
    time went on running the old one in 180 of 300 tries: they were compared by `id`, which Python
    reuses.
23. The check that `forward` changes no attribute missed some changes, for the same reason.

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

After the fixes of A4-A14: `fuzz_options` 111-114 and 121-122 (dropout), `fuzz_structure` 131-133,
`fuzz_distributed` 141, `fuzz_second_order` 151, `fuzz_loose` and `fuzz_ties` 101-102 are clean.

## E. Round of 2026-12-29, after D112

`test_random_bodies.py` and `fuzz_options.py` no longer excuse NaN gradients with `traced=True`. This
found a second source: tiles whose outputs read only padding were filled with zeros instead of input.

Clean afterwards: random bodies, seeds 411-424 (300 x 5 each); `fuzz_options` 501-509 and 512-516, 521-527
(1,200-2,000 each: float64, float32, bf16, 3D, dropout), 531-535 (dynamo, 40 each), 541-544 (inductor,
15 each); `fuzz_ties` 601-602, `fuzz_loose` 603-604, `fuzz_second_order` 605-606, `fuzz_distributed`
607, `fuzz_structure` 608-609, `fuzz_calls`. Seeds 510-511 (dynamo, 200 each) ran out of time.

On one GPU, `fuzz_options` 601-604 and 612-614 (float64, float32, bf16, f16; 300-1,500 each), 605 and 611
(dropout), 606 and 615-618 (inductor, 8-10 each). Two failures:

- 605: `verify` ran the reference on the CPU and the masks on the GPU. Fixed, with a test.
- 606, torch's own: compiled `Hardsigmoid` on the GPU is 3e-8 off in float64, also without cmpool.

With `on_gpu.py`, which makes the GPU the default device: `fuzz_ties` 701, `fuzz_loose` 702,
`fuzz_second_order` 703, `fuzz_structure` 704, `fuzz_calls`, and the CPU tests; on two GPUs (NCCL)
`fuzz_distributed` 705. Found:

- `MaxPool` with "windows" raised for unsigned input on the GPU. Fixed, with a test.
- `fuzz_ties` 701, torch's own: `torch.sort` on the GPU ranks NaNs with their sign bit set last (seen
  from 216 elements), so the reference was wrong there; so may be `MaxPool(k=2)` and up. Documented.
- With `on_gpu.py`, tests that name the CPU or start threads or processes fail: `test_validation.py`
  (8), `test_modules.py` (2), `test_analysis.py` (1), `test_autocast_bf16_on_cpu`.

Not done: ROCm.

## F. Round of 2026-12-29, after D113

Clean: `fuzz_options` 801-804 (700 each), 805-806 (3D), 807-808 (float32), 809-810 (dropout), 811-812 (dynamo, 12
each), 841-842 (bf16 autocast); on one GPU 813, 831 (dropout), 832 (inductor, 4), 844-845 (f16 autocast);
random bodies 822-825 (10,000 each); `fuzz_ties` 824, `fuzz_loose` 825, `fuzz_second_order` 826, `fuzz_structure` 827,
`fuzz_calls`, `fuzz_distributed` 846. Found, all the same before D113:

- Random bodies 826: NaN gradients with `traced=True`; see `../nan-gradients/nan-gradients.md`. Fixed (D114).
- Random bodies 821: `h + torch.arange(h.shape[1])` is accepted, though the constant varies along the last,
  spatial axis. A constant of a fixed size there is rejected. Fixed (D115).
- `fuzz_options` 843 (bf16 autocast on the CPU): torch segfaults in the reference's plain forward.
- `FUZZ_DTYPE=bfloat16` or `float16` without autocast (828-830) exceeds the fuzzer's tolerance of 0.002.

After the fixes (D114, D115), clean: random bodies 821, 826 and 851-856 (10,000 each); `fuzz_options` 861-862,
863 (3D), 864 (dropout), 865 (dynamo, 8); on one GPU 866 and 867 (inductor, 4).

After D116, clean: random bodies 821, 826 and 871-876 (10,000 each); `fuzz_options` 881-882, 883 (3D), 884
(dropout), 885 (dynamo, 8); `fuzz_second_order` 886; `fuzz_distributed` 887; on one GPU 888, 889 (inductor, 4) and
901-905 (f16 autocast). Seed 890 (f16 autocast on the GPU) failed once with `IndexError: unordered_map::at` from
torch's autograd, in the reference and without `traced=True`; not again in 5 runs. Not explained.
