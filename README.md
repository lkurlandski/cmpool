# cmpool

Constant-memory pooling for PyTorch: train a CNN, or any network that slides over its input,
on inputs too large to fit on the GPU.

Whole genomes, gigapixel images and full-resolution CT volumes are too big to run through a conv
net in one piece. cmpool pools a conv network over the input tile by tile, so **device memory
stays flat as the input grows**, and the result is **exact**: the same values, winner positions
and gradients as running the network on the whole input.

cmpool 0.1.0 is alpha; the API may change before 1.0. BSD-3-Clause.

## Install

Python 3.10 or later and PyTorch 2.14 or later. From a clone:

```
pip install .
```

## Quickstart

Split your model in two: a convolutional **body** that cmpool runs over the input, and a **head**
that sees only the pooled features.

```python
import torch
from torch import nn

import cmpool

body = nn.Sequential(
    nn.Conv1d(4, 64, kernel_size=32, stride=16),
    nn.ReLU(),
    nn.Conv1d(64, 64, kernel_size=3),
)
model = nn.Sequential(cmpool.MaxPool(body), nn.Linear(64, 1))

x = torch.randn(4, 4, 100_000)  # (batch, channels, length); may stay on the CPU
model(x).sum().backward()
```

Inputs are channels-first, `(batch, channels, *spatial)`, with one, two or three spatial dims.
Large inputs can stay on the host (CPU, pinned or memory-mapped): cmpool copies one tile at a time
to the body's device.

## Bodies

cmpool needs a **local** body: each output position must depend only on a bounded window of the
input (the receptive field). Convs, local pools, pointwise layers, and residual or gated blocks
built from them are local. Normalization over space, attention, RNNs and global pools are not;
put them in the head.

cmpool reads the body's code (with `torch.fx`), infers its receptive field and stride, and
rejects anything it cannot prove local, naming the layer and a fix:

```
>>> cmpool.MaxPool(nn.Sequential(nn.Conv1d(1, 8, 3), nn.GroupNorm(1, 8)))
ValueError: body.1 (GroupNorm) normalizes across spatial positions, so outputs depend on the
whole input. Use LayerNorm over channels, or declare the block with @cmpool.local if you know
it's local.
```

Bodies that pad (`padding=`, constant `F.pad`, `ceil_mode=True`) need `traced=True`, so each
sample is padded at its own edges rather than at every tile's. The full list of what is rejected
is under [Limitations](#limitations).

## Choosing a pool

| Pool | Output | Gradients reach | Cost |
|---|---|---|---|
| `MaxPool(body)` | `(B, C)` | each channel's winning window | ~1 forward |
| `MaxPool(body, k=4)` | `(B, C, 4)` | the top 4 windows | ~1 forward |
| `MaxPool(body, output_size=2)` | `(B, C, 2, 2)` | one window per bin | ~1 forward |
| `Reduce(body, op="mean")` | `(B, C)` | every position | ~2 forwards |
| `Reduce(body, op=cmpool.AttentionPool(C))` | `(B, C)` | every position | ~2 forwards |

`Reduce` also takes `op="sum"` and `op="logsumexp"`, and returns float32 under autocast. Shapes
above are for 2D input; `output_size` makes a grid in every spatial dim.

```python
body2d = nn.Sequential(
    nn.Conv2d(3, 16, kernel_size=4, stride=4),
    nn.GELU(),
    nn.Conv2d(16, 64, kernel_size=3, stride=2),
)
images = torch.randn(2, 3, 256, 256)

pools = [
    cmpool.MaxPool(body2d, k=4),
    cmpool.MaxPool(body2d, output_size=2),
    cmpool.Reduce(body2d, op="mean"),
    cmpool.Reduce(body2d, op=cmpool.AttentionPool(64)),
]
for p in pools:
    print(p(images).shape)  # (2, 64, 4), (2, 64, 2, 2), (2, 64), (2, 64)
```

## Recipes

### Variable lengths

Pad samples to a common size and pass their true sizes. Padding never wins a max or enters a
mean. Use shape `(B,)` in 1D and `(B, ndim)` in 2D and 3D.

```python
pool = cmpool.MaxPool(body)
x = torch.randn(3, 4, 50_000)
lengths = torch.tensor([50_000, 20_000, 64])
features = pool(x, lengths=lengths)  # (3, 64)
```

Samples shorter than the receptive field (`pool.geometry`) are rejected; pass `pad_value=` to
pad them instead.

### Padded bodies

```python
padded_body = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
padded_pool = cmpool.MaxPool(padded_body, traced=True)
features = padded_pool(images)  # (2, 16)
```

### Token inputs

For bytes or nucleotides, pass integers of shape `(B, 1, N)` and embed them inside the body.

```python
class TokenBody(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(256, 8)
        self.conv = nn.Conv1d(8, 64, kernel_size=16, stride=8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.conv(self.embed(x.squeeze(1)).mT))


tokens = torch.randint(0, 256, (2, 1, 10_000))
features = cmpool.MaxPool(TokenBody())(tokens)  # (2, 64)
```

### Where the winners are

`return_indices=True` also returns each winner's position in the body's output;
`geometry.input_window` maps a position back to the input region that produced it.

```python
features, indices = pool(x, lengths=lengths, return_indices=True)  # indices: (3, 64, 1)
window = pool.geometry.input_window(indices[0, 0].tolist())  # (slice(start, stop),)
```

### Layers the analysis can't read

Declare the receptive field and stride of an opaque block with `@cmpool.local`, then check the
declaration on real input.

```python
@cmpool.local(receptive_field=5, stride=1)
class Smooth(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.avg_pool1d(x, 5, stride=1)


smooth_pool = cmpool.MaxPool(nn.Sequential(nn.Conv1d(1, 8, 3), Smooth()))
smooth_pool.check(torch.randn(2, 1, 100))  # raises if the declaration is wrong
```

### Streaming inference

For 1D input that arrives in chunks, such as a file read from disk.

```python
stream = pool.stream()
for chunk in torch.randn(2, 4, 20_000).split(3000, dim=-1):
    stream.update(chunk)
features = stream.result()  # (2, 64)
```

### Testing your model

`cmpool.verify` compares a pool against a naive run of the body on the whole input. Use float64
so that float noise can't flip a winner.

```python
report = cmpool.verify(cmpool.MaxPool(body.double()), torch.randn(2, 4, 3000).double())
assert report.ok, report
```

### Training

The pool is an ordinary `nn.Module`; optimizers, autocast, `torch.compile` and DDP work as usual.

- Put BatchNorm and Dropout in the body in eval mode; in train mode they are rejected.
- Keep large inputs on the host, ideally pinned.
- Under `torch.compile`, the body compiles once per batch size, not once per input size.

## API

| Name | Purpose |
|---|---|
| `cmpool.MaxPool` | Max, top-k and grid max pooling |
| `cmpool.Reduce` | Mean, sum, logsumexp and attention pooling |
| `cmpool.AttentionPool` | Learned-query attention, passed as `Reduce(body, op=...)` |
| `cmpool.functional` | `max_pool` and `reduce`, the same without a module |
| `cmpool.Stream` | Streaming inference, from `pool.stream()` |
| `cmpool.local` | Declare the geometry of a block the analysis can't read |
| `cmpool.Geometry` | Receptive field and stride; maps outputs to input windows |
| `cmpool.verify` | Compare a pool with a naive run; returns a `cmpool.VerifyReport` |

| Option | Default | Purpose |
|---|---|---|
| `lengths=` | full | True size of each sample (per call) |
| `traced=` | `False` | Required for bodies that pad |
| `tile_size=` | per ndim | Larger is faster, smaller uses less memory |
| `pad_value=` | `None` | Pad samples shorter than the receptive field instead of rejecting |
| `strict=` | `True` | `False` allows ops the analysis can't follow, checked by probes |
| `algorithm=` | `"windows"` | `"tiles"` for bodies whose winner windows don't fit (max only) |
| `compile_options=` | `None` | Options for compiling the body, or `False` |

Everything else is in the docstrings.

## How it works

A local body's output at one position depends only on a bounded input window. cmpool runs the
body over the input in tiles and reduces each tile before starting the next, so it never holds
the whole input's activations. Gradients come one of two ways:

- **Window recompute** (max pooling, `algorithm="windows"`, the default), from Raff et al., AAAI
  2021. Find each channel's winners tile by tile without gradients, then rerun the body with
  gradients on just the winners' input windows.
- **Tile checkpointing** (dense pooling, and max pooling with `algorithm="tiles"`). Run each
  tile under activation checkpointing and keep only a small partial result. Backward reruns one
  tile at a time.

Window recompute holds `B * C * k` winner windows at once, one receptive field each. For wide,
deep bodies (e.g. ResNet-18 up to `layer4`) that is too many; use `algorithm="tiles"`.

## Performance

One training step on an NVIDIA L40S (45 GiB), batch 4, bf16, synthetic conv bodies. Details,
figures and the 1D case: [demos/benchmarks](demos/benchmarks/README.md).

| | 2D | 3D |
|---|---|---|
| cmpool peak memory, any size | 0.4-0.6 GiB | 1.8-2.7 GiB |
| Naive run out of memory at | 32768^2 | 1536^3 |
| Max pooling time vs naive | 0.6x | 0.9x |
| Mean pooling time vs naive | 1.8x | 2.6x |

On inputs that fit comfortably, cmpool is slower than a naive run. Use it when inputs don't fit,
or barely fit.

## Limitations

Each item is also documented in the docstring it concerns.

<details>
<summary><b>Rejected</b> with an error naming the layer and a fix</summary>

1. Non-local layers: `GroupNorm`, `InstanceNorm`, attention, RNNs, `Adaptive*Pool`, reductions
   along a spatial axis, positional embeddings. Put them after the pool.
2. Resampling: `ConvTranspose*`, `Upsample`, `F.interpolate`.
3. Reflect, replicate, circular and "same" padding; negative `F.pad`.
4. Padding without `traced=True`, or inside `@cmpool.local` blocks or `strict=False` bodies.
5. Train-mode `BatchNorm` and `Dropout`; functional `F.dropout` and `F.batch_norm`; random ops.
6. `view` and `reshape`, untraceable control flow, unknown ops (allowed with `strict=False`).
7. Plain functions as bodies: wrap them in an `nn.Module`.
8. `k` and `output_size` together.
9. Streams in 2D or 3D, with gradients, with `lengths` or with `output_size`.
10. `traced=True` with `strict=False`, or with hooks on the body module itself.
11. Samples shorter than the receptive field (unless `pad_value=` is set); top-k with fewer than
    `k` positions.
12. One input split across several GPUs (DDP works).

</details>

<details>
<summary><b>Not detected</b>: may give wrong results</summary>

`cmpool.verify` catches them on the inputs it is given.

1. Changing the body after making the pool (a replaced layer, a Python flag `forward` branches
   on). Make a new pool.
2. A branch on `self.training` with `traced=False`: only the mode at construction is checked.
3. Wrong `@cmpool.local` declarations. Run `pool.check(x)`.
4. `strict=False` bodies are probed on the first input, not proven.
5. Random tensors built from constants only (`torch.randn(4, 1)` in `forward`). Run
   `pool.check(x)`.
6. With `traced=True`, Python side effects in `forward` run only once, while tracing.
7. Hooks and side effects run per tile and per winner window, several times per call.
8. Parameters changed between forward and backward under tile checkpointing give wrong
   gradients.

</details>

<details>
<summary><b>Numerics</b></summary>

1. Ties go to the earliest position, but float noise between tile and whole-input kernels can
   pick a different winner of equal or near-equal value, especially in bf16 or fp16.
2. With `algorithm="tiles"`, a non-deterministic kernel can move a near-tie in backward.
3. Dense pooling returns float32 (float64 for a float64 body), whatever the autocast dtype.

</details>

<details>
<summary><b>torch.compile</b></summary>

1. The pool is a graph break: no `fullgraph=True`, and CUDA graphs are split at it.
2. Each batch size compiles separately.
3. Don't wrap the pool in activation checkpointing: it is correct, but costs twice as much.

</details>

<details>
<summary><b>Costs</b></summary>

1. Memory is flat, not small: one tile, plus the winner windows by default.
2. An input already on the GPU costs its own size.
3. Overlapping winner windows are recomputed separately.
4. The default tile favors memory; a larger `tile_size` can be ~20% faster.

</details>

## Development

```
uv sync
scripts/check.sh          # lint, format, types, CPU tests
scripts/check.sh --gpu    # ... plus GPU tests
scripts/check.sh --all    # ... plus slow tests
```

Benchmarks: [demos/benchmarks](demos/benchmarks/README.md). Real-data demos in 1D, 2D and 3D:
[demos](demos/README.md).

## Citing

If you use cmpool in research, please cite it with GitHub's "Cite this repository" button (from
[CITATION.cff](CITATION.cff)) and cite Raff et al., "Classifying Sequences of Extreme Length with
Constant Memory Applied to Malware Detection" (AAAI 2021), whose algorithm cmpool's max pooling
generalizes.
