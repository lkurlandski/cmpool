# Limitations

`cmpool` usually raises an error for things it can't handle. There are, however, some rough edges.

## Warning Zone

These warning zones encompass behavior that might be somewhat unexpected or unintuitive.

- Hooks and side effects in the body run several times per call. If the body has forward hooks,
  `cmpool` also tests it on a small part of the first input, and again when hooks are added, so hooks
  that record activations see these extra calls. With `traced=True`, Python side
  effects, e.g., printing, run only during tracing.
- When two values are nearly equal, rounding can make a different position win than in naive
  pooling, especially in lower precision.
- If the body outputs NaN on the GPU, `cmpool.MaxPool` with `k` above 1 can miss it, because
  `torch.sort` on the GPU ranks some NaNs below all numbers.
- `cmpool.Reduce` returns float32 even if the body outputs lower precision. This is intentional to
  avoid losing precision when combining tiles.
- Forward hooks on the `tanh` and `gate` layers inside `cmpool.AttentionPool` don't run.
- Wrapping a pooling layer in activation checkpointing gives correct results, but doubles the cost.
  Checkpointing in this way isn't conceptually beneficial and is not how `cmpool` should be used.
- `torch.func.functional_call` raises an error in the backward pass of `cmpool.Reduce` and
  `algorithm="tiles"`, because it has put the original parameters back by then. The default
  `algorithm="windows"` works.
- `torch.func.grad` and similar transforms raise an error for `cmpool.Reduce` and
  `algorithm="tiles"`, because PyTorch doesn't support them with activation checkpointing. So does
  `torch.utils.checkpoint.set_checkpoint_debug_enabled(True)`.
- Dropout in training mode costs more than torch's: about twice as much per layer on an L40S. It
  made training a tiny 2D body with two dropout layers about 1.4 times slower, and matters less for
  larger ones. Compiling the body removes most of the difference.
- With the same seed, dropout drops different elements than the body alone would.
- Host input that isn't pinned is gathered on the CPU one piece at a time, which is slower and
  warns. So does any host input when `cmpool` can't load the CUDA runtime library, e.g., on ROCm.
  Copies from pinned 2D input with rows longer than 32 KiB, e.g., wider than 16384 pixels in
  float16, ran at about half speed in our benchmarks.
- A padded max pool with a kernel size of 2 and a dilation above 1 can produce NaN gradients when
  the samples in a batch have different sizes, because some of its windows hold only padding.
- With samples of different sizes, the body also runs on zeros past a sample's end. If it has an
  infinite derivative there, e.g., `h.sqrt()` or `1 / h` after layers without a bias, the gradients
  can be NaN. Pass `traced=True`, which avoids this except inside `@cmpool.local` modules, or keep
  such values away from zero, e.g., `(h + 1e-6).sqrt()`.
- With `traced=True`, a padded body with such an operation can still get NaN gradients where the
  body alone would not, if the input is zero in all channels right at the edge of a tile: next to
  the edge, layers without a bias then see only zeros. Keeping the values away from zero avoids it.
- With a `process_group`, a process that crashes, runs out of memory, or skips the forward or
  backward pass leaves the others waiting until the group's timeout. A pool with a `process_group`
  can't be copied with `copy.deepcopy` or pickled whole, but its `state_dict` can.

## Danger Zone

These danger zones encompass behavior that can produce incorrect results.

- Changing the body after making the pooling layer, e.g., changing a layer's dilation or a flag that
  `forward` branches on. Make a new pooling layer instead. `cmpool` analyzes the body again when a
  layer or its `forward` is replaced, except inside `@cmpool.local` modules or with `strict=False`.
- Using `@cmpool.local` with the wrong geometry, which `cmpool` trusts, or `strict=False`, which
  only tests the body on the first input.
- Creating random tensors from constants alone in `forward`, e.g., `torch.randn(4, 1)`. They look
  like constants to `cmpool`, but `check` catches them.
- Changing something the body uses between the forward and backward passes when using
  `cmpool.Reduce` or `algorithm="tiles"`, e.g., a buffer in place, a parameter through `.data`, a
  layer's setting such as the `p` of `nn.Dropout`, or its hooks. The same goes for overwriting the
  input's memory where PyTorch can't see it, e.g., through the NumPy array it was made from. The
  backward pass reruns the body, so the gradients will be wrong. Other changes of parameters and
  of the input raise an error, e.g., an optimizer step.
- Global module hooks that change a layer's output. `cmpool` tests hooks on the body's own layers, but only on the first input.
- Passing different inputs of the same shape, or using different parameters, on the processes of a
  `process_group`. `cmpool` compares shapes and settings, but not values.
- Using a `process_group` without averaging the gradients over its processes, which
  `DistributedDataParallel` does for parameters, but not for the input.

## Unsupported Bodies

`cmpool` raises an error for bodies that contain any of these.

- Layers that aren't local: normalization over space (`nn.GroupNorm`, `nn.InstanceNorm*d`),
  attention, recurrent layers, adaptive and global pools, and positional embeddings.
- Layers that resample their input, e.g., transposed convolutions and `nn.Upsample`.
- Circular, reflect, and replicate padding, and negative padding in `F.pad`.
- Batch normalization in training mode, functional dropout and batch normalization, and random
  operations on the input, e.g., `torch.randn_like(x)`.
- `spectral_norm` in training mode: it updates its estimate at every call of the layer, so each tile
  would see different weights. With `torch.nn.utils.parametrizations.spectral_norm`, read
  `layer.weight` once per step in training mode, which updates the estimate, then call
  `layer.eval()`. The layer still trains.
- Your own modules with a parametrization from `torch.nn.utils.parametrize`, which `torch.fx` doesn't
  look into, or, with `traced=True`, with the older `torch.nn.utils.weight_norm` or pruning. On
  PyTorch's layers, all of these work.
- Bodies with integer output, for `cmpool.MaxPool`.
- PyTorch layers with a replaced `forward`, and forward hooks that mix positions, e.g., subtract the
  mean over space.
- Dropout in training mode without `traced=True`, inside a `@cmpool.local` module, or with hooks on
  the dropout layer itself. `nn.Dropout1d`, `nn.Dropout2d`, and `nn.Dropout3d` also need a
  channels-first input with that many spatial dimensions.
- The input's size or batch size used as a number.
- A tensor modified in place while another view of its memory is used later, and `out=` arguments.
- Writing to a buffer or parameter in `forward`, e.g., `self.count.add_(1)`, except inside
  PyTorch's own layers and other parametrizations, which `cmpool` doesn't look into.
- Reductions with an empty `dim`, e.g., `h.sum(())`, which PyTorch applies to every dimension.
- Layers with `inplace=True` that overwrite a tensor needed to compute gradients, e.g.,
  `nn.Hardswish(inplace=True)` after `nn.Sigmoid()`. PyTorch raises an error for these, too, but
  only if a gradient passes through the overwritten tensor.
- `view` and `reshape`, control flow that `torch.fx` can't follow, and operations that `cmpool`
  doesn't know. If they are local, declare them with [`@cmpool.local`](guide.md#opaque-layers) or
  pass `strict=False`.

With a `process_group`, bodies wrapped in `FullyShardedDataParallel` aren't supported. Neither are
second-order gradients, except for `cmpool.MaxPool` with `algorithm="windows"`.

## Supported Versions

We tested `cmpool` with each of these combinations.

| PyTorch | Python |
|---|---|
| 2.15, 2.16 | 3.11, 3.12, 3.13, 3.14, 3.15 |
| 2.11, 2.12, 2.13, 2.14 | 3.10, 3.11, 3.12, 3.13, 3.14 |

We ran the CPU tests with every combination, and the GPU tests with one Python version for each
PyTorch version.

Older versions of PyTorch have bugs that also occur without `cmpool`:

- **2.11 and 2.12:** if you use `torch.compile` under autocast with both `float16` and `bfloat16`,
  the code compiled for one can be used for the other, even in a later process. The result then has
  the wrong precision, or an error is raised. To avoid this, set the environment variable
  `TORCHINDUCTOR_FX_GRAPH_CACHE=0`.
- **2.11, 2.12 and 2.13:** processes that use `DistributedDataParallel` with the `gloo` (CPU)
  backend sometimes hang when they end.

PyTorch 2.10 and older aren't supported: under autocast, the body can silently get no gradients.

## Streaming

- Chunks are pieces of the first spatial dimension, e.g., rows of an image. Streaming along another
  dimension, or tiles in any order, isn't supported.
- The memory of a stream grows with the other dimensions, e.g., the width of an image. Use fewer tile
  rows, e.g., `tile_size=(256, 2048)`, to reduce it. The limit is about the receptive field.
- Batches of samples of different sizes and pools with an `output_size` need every sample's full size
  up front, as `pool.stream(lengths=...)`.
- Without `lengths`, `cmpool` can't tell whether the input is complete, so `result` pools whatever has
  arrived.
- A pool with a `process_group` can't stream.
