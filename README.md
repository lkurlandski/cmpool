# cmpool

Constant-memory pooling over convolutional feature extractors, for PyTorch.

Pool a conv body over inputs too large to run it on whole: long sequences, gigapixel images,
large volumes. Device memory stays flat as the input grows, and values, winner positions and
gradients equal those of running the body on the whole input.

Status: 0.1.0, alpha. The API may change before 1.0.

## Features

- **Max pooling**: global, top-k (`k=`) and adaptive grids (`output_size=`).
- **Dense pooling**: mean, sum, logsumexp and learned attention.
- **1D, 2D and 3D** inputs, channels first: `(B, C, *spatial)`.
- **Exact**: same values, winners and gradients as a naive run (up to float noise).
- **Any local body**: convs, local pools, pointwise layers, residual and gated blocks. cmpool
  reads the body's code, infers its receptive field and stride, and rejects what it can't prove
  valid.
- **Padded bodies** (`padding=`, `ceil_mode`, constant pads) with `traced=True`.
- **Variable lengths** per sample (`lengths=`).
- **Host input**: CPU, pinned or memory-mapped tensors stay on the host; tiles are copied.
- **Streaming inference** for 1D inputs that arrive in chunks.
- **`torch.compile`, autocast and DDP** work.

## Install

From a clone (Python >= 3.10, PyTorch >= 2.14):

```
pip install .
```

## Quickstart

```python
import torch
from torch import nn

import cmpool

body = nn.Sequential(
    nn.Conv1d(4, 64, 32, stride=16),
    nn.ReLU(),
    nn.Conv1d(64, 64, 3),
)
pool = cmpool.MaxPool(body)  # receptive field and stride read from the code
head = nn.Linear(64, 1)

x = torch.randn(4, 4, 100_000)  # (batch, channels, length); may stay on the host
lengths = torch.tensor([100_000, 70_000, 5_000, 64])  # true lengths; the rest is padding
logits = head(pool(x, lengths=lengths))  # (4, 1)
logits.sum().backward()
```

## Public API

| Name | What it does |
|---|---|
| `cmpool.MaxPool(body, k=None, output_size=None, ...)` | Max pooling module |
| `cmpool.Reduce(body, op="mean", ...)` | Mean, sum, logsumexp or attention pooling module |
| `cmpool.AttentionPool(C_out)` | Learned-query attention, passed as `Reduce(body, op=...)` |
| `cmpool.functional.max_pool`, `.reduce` | The same, without a module |
| `cmpool.Stream` | Streaming inference, from `pool.stream()` |
| `cmpool.local(receptive_field, stride)` | Declare the geometry of a block the analysis can't read |
| `cmpool.Geometry` | Receptive field and stride; maps output positions to input windows |
| `cmpool.verify(pool, x)`, `cmpool.VerifyReport` | Compare a pool with a naive run, in your tests |

Common options: `lengths=` (per call), `traced=True` (padded bodies), `tile_size=` (memory vs
speed), `pad_value=` (pad too-short samples), `strict=False` (allow ops the analysis can't
follow), `compile_options=`. Details are in the docstrings.

## Usage

**Choosing a pool**

| Pool | Output | Gradients reach | Cost |
|---|---|---|---|
| `MaxPool(body)` | `(B, C_out)` | each winner's input window | one forward + a small recompute |
| `MaxPool(body, k=4)` | `(B, C_out, 4)` | the top 4 windows | as above |
| `MaxPool(body, output_size=2)` | `(B, C_out, 2, 2)` | one window per bin | as above |
| `Reduce(body, op="mean")` (`"sum"`, `"logsumexp"`) | `(B, C_out)`, float32 | every position | about 2 forwards |
| `Reduce(body, op=cmpool.AttentionPool(C_out))` | `(B, C_out)`, float32 | every position | about 2 forwards |

```python
images = torch.randn(2, 3, 256, 256)
body2d = nn.Sequential(nn.Conv2d(3, 16, 4, stride=4), nn.GELU(), nn.Conv2d(16, 64, 3, stride=2))

top4 = cmpool.MaxPool(body2d, k=4)(images)  # (2, 64, 4)
grid = cmpool.MaxPool(body2d, output_size=2)(images)  # (2, 64, 2, 2)
mean = cmpool.Reduce(body2d, op="mean")(images)  # (2, 64)
attention = cmpool.Reduce(body2d, op=cmpool.AttentionPool(64))(images)  # (2, 64)
```

**Padded bodies** need `traced=True`, so padding happens at each sample's real edges:

```python
padded = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
padded_pool = cmpool.MaxPool(padded, traced=True)
```

**Invalid bodies** are rejected with the layer and a fix:

```python
try:
    cmpool.MaxPool(nn.Sequential(nn.Conv1d(1, 8, 3), nn.GroupNorm(1, 8)))
except ValueError as error:
    print(error)  # body.1 (GroupNorm) normalizes across spatial positions, ...
```

**Token inputs** (bytes, nucleotides): pass `(B, 1, N)` integers and embed inside the body.

```python
class TokenBody(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(256, 8)
        self.conv = nn.Conv1d(8, 64, 16, stride=8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.conv(self.embed(x.squeeze(1)).mT))


tokens = torch.randint(0, 256, (2, 1, 10_000))
values = cmpool.MaxPool(TokenBody())(tokens)  # (2, 64)
```

**Winner positions** are in output space; `geometry.input_window` maps them to the input:

```python
values, indices = pool(x, lengths=lengths, return_indices=True)  # indices: (4, 64, 1)
window = pool.geometry.input_window(indices[0, 0].tolist())  # (slice(start, stop),)
```

**Opaque blocks** the analysis can't read: declare their geometry, then probe it.

```python
@cmpool.local(receptive_field=5, stride=1)
class Smooth(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.avg_pool1d(x, 5, stride=1)


smooth_pool = cmpool.MaxPool(nn.Sequential(nn.Conv1d(1, 8, 3), Smooth()))
smooth_pool.check(torch.randn(2, 1, 100))  # raises if the declaration is wrong
```

**Streaming** (1D, inference only):

```python
stream = pool.stream()
for chunk in torch.randn(2, 4, 20_000).split(3000, dim=-1):
    stream.update(chunk)
values, indices = stream.result(return_indices=True)
```

**Testing**: compare against a naive run, in float64.

```python
report = cmpool.verify(cmpool.MaxPool(body.double()), torch.randn(2, 4, 3000).double())
assert report.ok, report
```

**Training**: the pool is an ordinary module. Keep BatchNorm and Dropout in eval mode. Under
`torch.compile` the body compiles once per batch size, not per input size. Keep large inputs on
the host, ideally pinned: cmpool copies one tile at a time.

## How it works

A local body's output at one position depends only on a bounded input window. cmpool runs the
body over the input in **tiles** and reduces each tile before the next, so it never holds the
whole input's activations. There are two ways to get gradients:

- **Window recompute** (max pooling, default `algorithm="windows"`), from Raff et al. (AAAI
  2021). Find each channel's winner tile by tile without gradients, then rerun the body with
  gradients on just the winners' input windows. Cost: one forward plus a small recompute.
- **Tile checkpointing** (dense pooling, and max pooling with `algorithm="tiles"`). Run each
  tile under activation checkpointing and keep only a small partial (a sum, a softmax state,
  the tile's best values). Backward reruns one tile at a time. Cost: about two forwards.

Use `algorithm="tiles"` when the winner windows don't fit in memory. There are `B * C_out * k`
of them, one receptive field each: large for wide, deep bodies (e.g. ResNet-18 to `layer4`).

**Measured cost** (one L40S, bf16, synthetic bodies; [benchmarks](demos/benchmarks/README.md)):

- Memory stays flat: ~0.1 GiB in 1D, ~0.6 GiB in 2D, ~2.7 GiB in 3D. A naive run runs out of
  45 GiB at 2G positions, 32768^2 and 1536^3.
- Max pooling: 0.6x a naive run's time in 2D, about equal in 3D, 1.2x for a cheap 1D body.
- Dense pooling: 1.8-3.5x a naive run's time.
- On small inputs cmpool is slower. Use it when inputs don't fit, or barely fit.

## Limitations

Each item is also documented in the docstring it concerns.

**Rejected** (with an error naming the layer and a fix):

1. Non-local layers: `GroupNorm`, `InstanceNorm`, attention, RNNs, `Adaptive*Pool`, reductions
   along a spatial axis, positional embeddings. Put them after the pool.
2. Resampling: `ConvTranspose*`, `Upsample`, `F.interpolate`.
3. Reflect, replicate, circular and "SAME" padding; negative `F.pad`.
4. Padding without `traced=True`, or inside `@cmpool.local` blocks or `strict=False` bodies.
5. Train-mode `BatchNorm` / `Dropout`, functional `F.dropout` / `F.batch_norm`, random ops.
6. `view` / `reshape`, untraceable control flow, unknown ops (allowed with `strict=False`).
7. Plain functions as bodies: wrap them in an `nn.Module`.
8. `k` and `output_size` together.
9. Streams in 2D or 3D, with gradients, with `lengths` or with `output_size`.
10. `traced=True` with `strict=False`, or with hooks on the body module itself.
11. Samples shorter than the body's minimum input (unless `pad_value=`); top-k with fewer than
    `k` positions.
12. One input split across several GPUs (DDP works).

**Not detected** (can give wrong results; `cmpool.verify` catches them on its inputs):

1. Changing the body after making the pool (a replaced layer, a Python flag `forward` branches
   on). Make a new pool.
2. A branch on `self.training` with `traced=False`: only the mode at construction is checked.
3. Wrong `@cmpool.local` declarations. Run `pool.check(x)`.
4. `strict=False` bodies are probed on the first input, not proven.
5. Random tensors built from constants only (`torch.randn(4, 1)` in `forward`). Run
   `pool.check(x)`.
6. With `traced=True`, Python side effects in `forward` run only once, while tracing.
7. Hooks and side effects run per tile and per winner window, several times per call.
8. Parameters changed between forward and backward under tile checkpointing: wrong gradients.

**Numerics**

1. Ties go to the earliest position, but float noise between tile and whole-input kernels can
   pick a different winner of equal or near-equal value, especially in bf16 or fp16.
2. With `algorithm="tiles"`, a non-deterministic kernel can move a near-tie in backward.
3. Dense pooling returns float32 (float64 for a float64 body), whatever the autocast dtype.

**Compile**

1. The pool is a graph break: no `fullgraph=True`, and CUDA graphs are split at it.
2. Each batch size compiles separately.
3. Don't wrap the pool in activation checkpointing: correct, but twice the cost.

**Costs**

1. Memory is flat, not small: one tile, plus the winner windows by default.
2. An input already on the GPU costs its own size.
3. Overlapping winner windows are recomputed separately.
4. The default tile favors memory; a larger `tile_size` can be ~20% faster.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md). Real-data demos and benchmarks: [demos/](demos/README.md).

## Citing

See [CITATION.cff](CITATION.cff). License: BSD-3-Clause.
