# Limits and rough edges

Everything cmpool does not support, cannot detect, or does at a cost you might not expect, in one
list. Each item also appears in the docstring of the argument or function it concerns. Keep the
two in sync.

There are three kinds:

- **Rejected**: cmpool raises an error that names the problem and a fix. Safe, but you have to
  change something.
- **Not detected**: cmpool cannot tell, and the result can be silently wrong. Each item says
  how to catch it. `cmpool.verify(pool, x)` compares the pool against running the body naively on
  `x`, so it catches items 2.1-2.6 *on the inputs you give it*. Put it in your test suite.
- **Costs**: correct results, but slower or larger than you might expect.

## 1. Not supported (rejected)

1. **Non-local layers** in the body: `GroupNorm`, `InstanceNorm`, attention, RNNs,
   `Adaptive*Pool`, reductions or softmax along a spatial axis, anything that uses the input's
   spatial size or a constant that varies along a spatial axis (positional embeddings). These
   break the body contract (`body-validation.md` section 1); they belong after the pool.
2. **Resampling**: `ConvTranspose*`, `Upsample`, `F.interpolate`.
3. **Padding kinds**: reflect and replicate padding (local, but not built), circular padding
   and size-dependent ("SAME") padding (not local), negative `F.pad`. Zero padding, constant
   pads and `ceil_mode` pools are supported with `traced=True`.
4. **Padding inside opaque parts**: in `@cmpool.local` modules or `strict=False` bodies
   (cmpool must see every padded op to pad at each sample's real end).
5. **Randomness**: train-mode `Dropout` and `BatchNorm` (checked on every forward, so `.train()`
   after construction is caught), functional `F.dropout` / `F.batch_norm`, random ops. Eval-mode
   `BatchNorm` and `Dropout` are fine, so a frozen-BatchNorm body can be trained.
6. **Ops static analysis cannot follow**: `view` / `reshape`, untraceable control flow, ops not
   on the allowlist. Rejected with `strict=True` (the default); with `strict=False` and
   `geometry=` they are allowed and checked by probes (see 2.4).
7. **Plain functions as bodies**: wrap them in an `nn.Module`.
8. **Top-k per grid bin**: `k` and `output_size` together.
9. **Streams**: 1D only, inference only (no gradients), no `lengths` (one length per stream),
   no `output_size` (grid bins depend on the total length).
10. **`traced=True` with `strict=False`**.
11. **`traced=True` with hooks on the body module itself** or global module hooks (they would
    not run). Hooks on submodules are fine.
12. **Too-short samples** (shorter than `geometry.min_size`) raise unless `pad_value` is given;
    top-k raises when a sample has fewer than `k` output positions, as `torch.topk` does.
13. **One huge input across several GPUs** (tile parallelism). Data parallelism (DDP) works.

## 2. Not detected

1. **Changing the body after the pool is made.** Static analysis runs once per body and is
   cached. Replacing a layer, or flipping a Python attribute that `forward` branches on, is not
   re-checked: a swapped-in `GroupNorm`, or a layer with the same output size but a different
   receptive field, gives wrong results. (A changed output size is caught by a shape check.)
   With `traced=True`, replaced submodules, parameters and buffers are noticed and re-analyzed,
   but Python attributes are not (item 6). Fix: make a new pool after changing the body.
2. **Branches on `self.training` with `traced=False`.** The analysis sees the branch taken in
   the mode the body is in at construction; the other branch runs unchecked after `.train()` or
   `.eval()`. (With `traced=True` such branches are rejected at construction.) Fix: keep the
   body mode-independent apart from `Dropout` and `BatchNorm` modules, or verify the pool in
   both modes.
3. **Wrong `@cmpool.local` declarations.** The analysis trusts the declared receptive field and
   stride and does not look inside. Fix: `pool.check(x)` runs the probes, which test the
   declaration.
4. **`strict=False` bodies are checked by probes, not proved.** Probes run once, on crops of the
   first input that is large enough, and are cached. Behavior that depends on the data (control
   flow on tensor values) can pass them and fail on later inputs.
5. **Random tensors made from constants only** (e.g. `torch.randn(4, 1)` in `forward`, with no
   argument taken from the input) run once while tracing and look like constants, so a
   `strict=True` body that uses them is accepted. Random ops with an input-derived argument are
   rejected. Fix: `pool.check(x)` (determinism probe).
6. **`traced=True` runs a snapshot of `forward`** (as `torch.jit.trace` does):
   - A Python setting `forward` branches on (`self.use_x = False`), changed after the pool was
     made, is ignored: the traced branch keeps running.
   - Python side effects in `forward` (`print`, logging, counters) run only while tracing.
7. **The body runs many times per call** (`traced=False`, and submodules with `traced=True`):
   once per tile in the search, once on the winner windows in the recompute, and again per tile
   in the backward of tile checkpointing (dense reductions, and max pooling with
   `algorithm="tiles"`). Forward hooks and side effects see tiles and windows, not
   the whole input, and run more than once.
8. **Changing parameters between the forward and backward of tile checkpointing** (dense
   reductions, max pooling with `algorithm="tiles"`; e.g. an optimizer step in between): the
   backward recomputes each tile with the new weights, as with any activation checkpointing, so
   the gradients are wrong. Max pooling's window recompute keeps its activations and raises as
   plain autograd does. `algorithm="auto"` can pick either (guide section 1).

## 3. Numerics

1. **Ties.** The earliest position in raster order wins, as in the reference. But max pools,
   avg pools and constant pads inside the body can make outputs tie exactly, and running a tile
   instead of the whole input can change earlier layers by float noise (different kernels for
   different shapes). The pool can then return a different winner of equal value than a naive
   run.
2. **Reduced precision** (bf16, fp16, TF32): the same float noise can reorder near-equal values,
   so a few winner indices may differ from a naive run. The returned value is always the
   recompute's, consistent with its gradient. Loosen `verify`'s tolerances accordingly.
   With `algorithm="tiles"`, the backward runs each tile again and picks its winners again: a
   non-deterministic kernel (e.g. cuDNN autotuning) can move a near-tie, so the gradient may
   reach a position whose value differs from the returned one by float noise.
3. **Padded max pools** inside the body: a window that holds only padding (possible with
   dilation) gives `-inf`, as in torch.
4. **Dense reductions** return float32 (float64 for a float64 body), whatever the autocast
   dtype, since summing millions of positions in bf16 loses too much.

## 4. Compile and autograd

1. **The pool is a graph break.** It runs as eager code; a compiled caller breaks at it and
   compiles the body separately (`compile_options`). `fullgraph=True` across the pool is not
   supported, and CUDA graphs (`mode="reduce-overhead"`) are split at it.
2. **Each batch size is a separate compiled graph** (input size is not). Keep batches the same
   size and run a ragged last batch uncompiled, e.g. under
   `torch.compiler.set_stance("force_eager")`. Each body has its own budget of
   `torch._dynamo.config.recompile_limit` graphs.
3. **Tile checkpointing with a compiled body** whose dynamo guards change between forward and
   backward (e.g. it mutates Python state) raise a checkpoint metadata mismatch in backward.
4. **Do not wrap the pool in activation checkpointing**: it already keeps no tile activations,
   and checkpointing re-runs the whole pool in backward (correct, more cost).
5. Not covered by the tests: `torch.func` transforms (`vmap`, `grad`), forward-mode AD, double
   backward, ONNX export.

## 5. Costs

1. **Memory is flat in input size, not small.** Device memory is one tile's activations, plus
   with max pooling's window recompute the body's activations on one receptive-field window,
   times `B * C_out * k` windows (`k = prod(output_size)` for a grid), the default
   `algorithm="windows"`; `algorithm="tiles"` avoids that term (guide section 1). Tile
   checkpointing also keeps `B * C_out * k` values per tile, which only matters
   for fine grids over many tiles. The default tile (2^20 input elements per sample in 1D,
   2048^2 in 2D, 384^3 in 3D) was chosen on the benchmark bodies; a wide body may need a smaller
   `tile_size`. Memory grows with the batch size. Measured on real pretrained bodies (bf16, the
   real-data demos in `demos/`):
   - Max pooling over an ImageNet ResNet-18 through `layer4` (`C_out` 512, receptive field 435)
     with `algorithm="windows"` runs out of memory on a 45 GiB GPU at batch 2 on 12-megapixel
     images, where a naive run needs 5.4 GiB: the recompute is 512 windows of 435^2 pixels per
     sample, more than the image. `algorithm="tiles"` fits: 0.70 GiB, 0.64 s per step at
     1024^2 tiles, as for mean pooling.
   - The default tile can be nearly as large as the input: a 250 x 512 x 512 CT volume is
     barely larger than a 384^3 tile, so attention pooling over r3d_18 through `layer2` took
     23 GiB (naive: 27).
     A tile of a few times the receptive field fixes this: 128^3 took 1.2 GiB at 2-4x naive's
     time; 1024^2 for the ResNet-18 above took 0.7 GiB (naive: 5.4) at about the same speed.
     Much smaller tiles are slow, since each tile reads a halo of the receptive field around it
     (512^2 for the same ResNet: about 30x slower).
2. **Constant memory needs the input on the host** (CPU, pinned or memory-mapped). An input
   already on the GPU costs its own size.
3. **Overlapping winner windows are recomputed separately** (window recompute). When the
   receptive field is much larger than the stride (deep 2D bodies), neighboring winners share
   most of their window, and the recompute repeats that work.
4. **Time depends on the body** (`demos/benchmarks/README.md`; measured with the window
   recompute). Max and top-k pooling with the window recompute skip the full backward, so they
   beat naive only when the body's backward is costly next to cmpool's overhead (host-to-device
   copies per tile, per-tile work): about 0.6x naive's time for the 2D benchmark body, about
   0.9-1.0x in 3D, but 1.2x for a single cheap 1D conv on its largest inputs. On small inputs
   cmpool is always slower. The gain is memory, on inputs that don't fit or barely fit.
5. **Tile checkpointing runs each tile's forward twice** (dense reductions, and max pooling
   with `algorithm="tiles"`): 1.8x naive's time in 2D, 2.5x in 3D, 3-3.5x for a cheap 1D body
   (measured on dense reductions). Max pooling with `"tiles"` is thus slower than the window
   recompute wherever the windows fit (3D example in guide section 1).
6. **No automatic choice of max pooling's algorithm.** Pick `"tiles"` yourself when the
   windows run out of memory (D78).
7. **The default tile trades a little speed for memory.** It is the smallest tile within 1.2x
   of the fastest on the benchmark bodies, so a larger `tile_size` can be up to about 20% faster
   on those bodies, and more on bodies that differ from them. Try a few sizes for your body.

## 6. Versions

Supported: Python >= 3.10, the two most recent torch minor releases (2.14 and newer when
written). Torch 2.13 is known to work. Older versions have known failures:

- 2.11-2.12: inductor's on-disk cache ignores the autocast dtype, so a body compiled under fp16
  also runs in fp16 under bf16 (a torch bug).
- 2.10 and older: also no body gradients under autocast; 2.8 and older also fx tracing
  differences; 2.3 and older fail at import.
