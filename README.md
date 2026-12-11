# cmpool

Constant-memory pooling for PyTorch.

Standard convolutional networks are limited to processing inputs that fit in device memory.
`cmpool` runs the network over one small tile of the input at a time and pools as it goes, so memory
doesn't grow with the size of the input. The values and gradients are the same as standard
pooling's.

The correct pronounciation for `cmpool` is "come-pool". Anyone who pronounces `cmpool` incorrectly
will be banished.

## Features

*Pooling Algorithms:* Exact max, top-k, grid max, mean, sum, logsumexp, and attention pooling modules.

*Inputs Shapes:* 1D, 2D, and 3D variable-length inputs.

*Larger-than-Device Learning:* Train and evaluate seemlessly on inputs that don't fit in device memory.

*Larger-than-Host Inference:*  Run inference over even larger inputs that don't fit in host memory.

*Extensive Interoperability:* Use automatic-mixed-precision, just-in-time compilation, and distributed training like normal.

## Install

`cmpool` requires Python 3.10 or later and PyTorch 2.14 or later. Install it from a clone of this
repository:

```
pip install .
```

## Quick Start

`cmpool` distinguishes between everything in the network that runs before pooling and everything
that runs after it. Define your model in terms of a convolutional `body` that `cmpool` runs over
the input and a `head` that sees only the pooled features. Pass the `body` to the pooling layer
of your choice, and use the model like you would any other network.

```python
import torch
from torch import nn

import cmpool

body = nn.Conv1d(4, 64, 8)
head = nn.Linear(64, 1)
model = nn.Sequential(cmpool.MaxPool(body), head)

x = torch.randn(4, 4, 100_000)
model(x).sum().backward()
```

## Bodies

`cmpool` requires a local body: each output position must depend only on a bounded window of the
input, which we call the receptive field. Convolutions, local pools, pointwise layers, and residual
or gated blocks built from them are local. Normalization over space, attention, recurrent layers
and global pools are not. Batch normalization and dropout layers are allowed, but only in eval mode.

`cmpool` reads the body's code with `torch.fx`, infers its receptive field and stride, and rejects
anything it cannot prove local. This means you can pass pretty much anything as the `body`,
including `nn.Sequential`, `nn.ModuleList`, or custom classes subclassing `nn.Module`. If we can't
process it, you'll get an error, naming the problematic layer and a fix.

```pycon
>>> cmpool.MaxPool(nn.Sequential(nn.Conv1d(1, 8, 3), nn.GroupNorm(1, 8)))
ValueError: body.1 (GroupNorm) normalizes across spatial positions, so outputs depend on the
whole input. Use LayerNorm over channels, or declare the block with @cmpool.local if you know
it's local.
```

There are a few kinds of invalid bodies that `cmpool` can't detect, which are listed under the
[Limitations](#limitations). To make sure that yours isn't one of them, use `cmpool.verify` to
compare your pooling layer with a naive one that runs the body on the whole input at once. We
recommend using double precision, because rounding errors can change which position wins.

```python
import copy

pool = cmpool.MaxPool(copy.deepcopy(body).double())
report = cmpool.verify(pool, torch.randn(2, 4, 3000).double())
assert report.ok, report
```

## Pools and Reductions

`cmpool` provides two core pooling layers. `cmpool.MaxPool` keeps the largest values in each
channel, so gradients only flow through the parts of the input that produced them. `cmpool.Reduce`
combines the values at every position, e.g., by taking their mean, so gradients flow through the
entire input. This makes `cmpool.Reduce` slower to train, because the body has to run over every
tile a second time during the backward pass.

Both layers take inputs of shape `(B, channels, *spatial)`, with one, two, or three spatial
dimensions. The output shapes below are for 2D inputs, where `B` is the batch size and `C` is the
number of channels the body produces.

| Layer | Output Shape | Purpose |
|---|---|---|
| `MaxPool(body)` | `(B, C)` | Largest value in each channel |
| `MaxPool(body, k=4)` | `(B, C, 4)` | Four largest values in each channel |
| `MaxPool(body, output_size=2)` | `(B, C, 2, 2)` | Largest value in each cell of a 2x2 grid |
| `Reduce(body, op="mean")` | `(B, C)` | Mean over every position |
| `Reduce(body, op="sum")` | `(B, C)` | Sum over every position |
| `Reduce(body, op="logsumexp")` | `(B, C)` | Logsumexp over every position, a smooth maximum |
| `Reduce(body, op=cmpool.AttentionPool(C))` | `(B, C)` | Average weighted by learned attention |

By default, `cmpool.MaxPool` can use a lot of memory if the body has many channels and a large
receptive field. If so, pass `algorithm="tiles"` to train it the way `cmpool.Reduce` does.

## Geometry

Every pooling layer has a `geometry` attribute, which describes how positions in the body's output
map to positions in its input. `cmpool` infers it from the body, so you can use it to look up your
body's receptive field or to find out how large your inputs need to be.

```pycon
>>> body = nn.Sequential(nn.Conv1d(4, 64, 8, stride=4), nn.Conv1d(64, 64, 3))
>>> geometry = cmpool.MaxPool(body).geometry
>>> geometry.receptive_field
(16,)
>>> geometry.num_outputs(100_000)
(24997,)
>>> geometry.input_window(10)
(slice(40, 56, None),)
```

The `Geometry` class provides several useful features,
all of which have one entry per spatial dimension.

| Name | Purpose |
|---|---|
| `receptive_field` | Number of input positions that each output position depends on |
| `stride` | Number of input positions between neighboring output positions |
| `padding` | Amount of padding on each side of the input |
| `min_size` | Size of the smallest input that produces an output |
| `num_outputs(size)` | Number of output positions for an input of a given size |
| `input_window(position)` | Region of the input that an output position depends on |

## Common Recipes

### Padding

`body`'s that pad internally, e.g., PyTorch convolutions with a nonzero `padding` argument, are a
little tricky to handle properly because `cmpool` looks at small pieces of the input in isolation,
which makes it impossible to tell where individual inputs in a batch "really" end. Most use-cases
can be handled correctly by determining which positions in an input need padding up-front, which is
enabled by passing `traced=True` to the pooling operator.

```python
padded_body = nn.Conv1d(4, 64, 5, padding=2)
head = nn.Linear(64, 1)
model = nn.Sequential(cmpool.MaxPool(padded_body, traced=True), head)
```

Zero and constant padding are supported, but circular, reflect, and replicate padding are not. Using
an unsupported type of padding, or any padding without `traced=True`, will raise an exception when
you create the pooling layer.

### Variable Length Inputs

The samples in a batch often have different sizes, but have to be padded to a common size to fit in
one tensor. Pass the true size of each sample as `lengths`, and `cmpool` will ignore everything past
the end of it. `lengths` has shape `(B,)` for 1D inputs and `(B, *ndim)` for 2D and 3D inputs.

```python
pool = cmpool.MaxPool(body, pad_value=None)
x = torch.randn(3, 4, 50_000)
lengths = torch.tensor([50_000, 20_000, 64])
features = pool(x, lengths=lengths)
```

Samples shorter than the body's receptive field, which you can find in `pool.geometry`, will raise
an exception. To pad them up to the receptive field instead, pass `pad_value=` to the pooling layer.

### Opaque Layers

Some layers are local, but `cmpool` has no way of knowing it, e.g., custom operations or layers with
control flow that `torch.fx` can't follow. You can use them anyway by declaring their receptive
field and stride yourself with `@cmpool.local`.

```python
@cmpool.local(receptive_field=5, stride=1)
class Smooth(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.avg_pool1d(x, 5, stride=1)


smooth_pool = cmpool.MaxPool(nn.Sequential(nn.Conv1d(1, 8, 3), Smooth()))
```

`cmpool` trusts your declaration, so a wrong one may silently produce incorrect results. To test it,
call `check` with some real input. It runs the body on small pieces of that input and raises an
exception if an output depends on anything outside its declared receptive field.

For example, this layer isn't local, because it subtracts the mean of the whole input.

```pycon
>>> @cmpool.local(receptive_field=1, stride=1)
... class Center(nn.Module):
...     def forward(self, x):
...         return x - x.mean(dim=-1, keepdim=True)
>>> cmpool.MaxPool(Center()).check(torch.randn(2, 1, 100))
ValueError: Probe failed (receptive field): output position [0] changed when input position [2]
changed, which lies outside its window [(0, 1)] under Geometry(receptive_field=(1,), stride=(1,)).
The body is not local, or the receptive field or stride is wrong.
```

### Winning Positions

Max pooling can tell you which part of the input each feature came from. Pass `return_indices=True`
to get the position of each winner in the body's output, then use `geometry.input_window` to map a
position back to the region of the input that produced it.

```python
features, indices = pool(x, lengths=lengths, return_indices=True)
window = pool.geometry.input_window(indices[0, 0].tolist())
```

### Large Inputs

Inputs that don't fit in device memory should stay in host memory. Move the model to the device, but
not the input, and `cmpool` will copy only the pieces it needs to the body's device.

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
pool = cmpool.MaxPool(body).to(device)
features = pool(torch.randn(2, 4, 1_000_000))
```

### Streaming Inference

Some inputs are too large even for host memory or arrive a piece at a time, e.g., a file read from
disk. For 1D inputs, `pool.stream()` takes chunks of any size and produces the same result as
pooling the whole input. Streaming is for inference only, so it does not compute gradients.

```python
stream = pool.stream()
for chunk in torch.randn(2, 4, 20_000).split(3000, dim=-1):
    stream.update(chunk)
features = stream.result()
```

### Compiling

Use `torch.compile` on your model as usual, and `cmpool` will compile the body too. To compile the
body with specific options, pass them to the pooling layer as `compile_options`.

```python
model = torch.compile(model)
```

The body is recompiled when the batch size changes, but not when the input size changes, so keep the
batch size fixed, e.g., with `drop_last=True` in your data loader. `fullgraph=True` is not
supported.

## Core API

| Name | Purpose |
|---|---|
| `cmpool.MaxPool` | Max, top-k and grid max pooling |
| `cmpool.Reduce` | Mean, sum, logsumexp and attention pooling |
| `cmpool.AttentionPool` | Learned-query attention pooling implementation |
| `cmpool.functional` | functional interface to pooling operators |
| `cmpool.Stream` | Streaming inference for massive inputs |
| `cmpool.local` | Declare the geometry of a block the analysis can't read |
| `cmpool.Geometry` | Receptive field and stride; mapping outputs to input windows |
| `cmpool.verify` | Compare a `cmpool` operator with a naive one |

| Options | Default | Purpose |
|---|---|---|
| `lengths=` | full | True size of each sample in a batch |
| `traced=` | `False` | Required for bodies that pad |
| `tile_size=` | [Varies] | Larger is faster, smaller uses less memory |
| `pad_value=` | `None` | Pad samples shorter than the receptive field instead of rejecting |
| `strict=` | `True` | `False` allows ops the analysis can't follow, checked by probes |
| `algorithm=` | `"windows"` | `"tiles"` for bodies whose winner windows don't fit (max only) |
| `compile_options=` | `None` | Options for compiling the body, or `False` |

## How It Works

Standard pooling runs the body over the whole input before reducing its output, so every
intermediate activation has to fit in device memory. `cmpool` runs the body on one tile at a time
and reduces each tile's output before starting the next. The body is local, so this produces the
same result. Computing gradients without storing every tile's activations is a little trickier, and
`cmpool` has two algorithms for it.

### Window Recompute

Only the winning positions of a max pool receive gradients. `cmpool` first finds the winners tile by
tile without gradients, then reruns the body with gradients on just the input windows that produced
them. This is the default for `cmpool.MaxPool` and generalizes the algorithm from Raff et al.
([Citing](#citing)).

The winning windows all have to fit in device memory at once. There are `B * C * k` of them, each
the size of the receptive field, which is too many for some wide, deep bodies, e.g., ResNet-18 up to
`layer4`. In that case, use tile checkpointing instead.

### Tile Checkpointing

Every position in a mean, sum, logsumexp, or attention pool receives gradients, so there are no
winners to rerun. Instead, `cmpool` runs each tile under activation checkpointing, which keeps only
a small partial result, and reruns the tiles one at a time during the backward pass. This is the
only algorithm for `cmpool.Reduce`, and `cmpool.MaxPool` will use it if you pass
`algorithm="tiles"`.

## Performance

We compared `cmpool` with naive pooling, which runs the body on the whole input at once. We measured
one training step on an NVIDIA L40S (45 GiB) with synthetic convolutional bodies, a batch size of 4,
and bf16 precision. Times are relative to naive pooling on the largest input it can fit. See the
[benchmarks](demos/benchmarks/README.md) for more details, including 1D results.

| | 2D | 3D |
|---|---|---|
| `cmpool` peak memory, any size | 0.4-0.6 GiB | 1.8-2.7 GiB |
| Naive pooling runs out of memory at | 32768^2 | 1536^3 |
| `cmpool.MaxPool` time | 0.6x | 0.9x |
| `cmpool.Reduce` time (mean) | 1.8x | 2.6x |

If your inputs comfortably fit in device memory, naive pooling is usually faster. Use `cmpool` when
they don't fit or barely fit.

## Limitations

`cmpool` rejects anything it knows it can't handle correctly, but there are some problems it can't
detect. Each limitation is also documented in the relevant docstring.

<details>
<summary>Rejected with an error</summary>

1. Non-local layers: `GroupNorm`, `InstanceNorm`, attention, recurrent layers, `Adaptive*Pool`,
   reductions along a spatial axis, and positional embeddings. Put them after the pooling layer.
2. Resampling layers: `ConvTranspose*`, `Upsample`, and `F.interpolate`.
3. Reflect, replicate, and circular padding, as well as negative `F.pad`.
4. Padding without `traced=True`, inside `@cmpool.local` blocks, or with `strict=False`.
5. `BatchNorm` and `Dropout` in train mode, functional `F.dropout` and `F.batch_norm`, and random
   operations.
6. `view` and `reshape`, control flow that can't be traced, and unknown operations. Pass
   `strict=False` to allow them.
7. Plain functions as bodies. Wrap them in an `nn.Module`.
8. Using `k` and `output_size` together.
9. Streaming in 2D or 3D, with gradients, with `lengths`, or with `output_size`.
10. Using `traced=True` with `strict=False`, or with hooks on the body itself.
11. Samples shorter than the receptive field, unless `pad_value=` is set, and top-k pooling with
    fewer than `k` positions.
12. Splitting one input across several GPUs. DDP works.

</details>

<details>
<summary>Not detected and may give wrong results</summary>

`cmpool.verify` catches these, but only on the inputs you give it.

1. Changing the body after making the pooling layer, e.g., replacing a layer or changing a Python
   flag that `forward` branches on. Make a new pooling layer instead.
2. Branching on `self.training` with `traced=False`. Only the mode at construction is checked.
3. Wrong `@cmpool.local` declarations. Run `pool.check(x)` to check them.
4. Invalid bodies with `strict=False`. They are tested on the first input, but not proven valid.
5. Random tensors built only from constants, e.g., `torch.randn(4, 1)` in `forward`. Run
   `pool.check(x)` to check for them.
6. Python side effects in `forward` with `traced=True`. They run only once, during tracing.
7. Hooks and side effects in general. They run on every tile and every batch of winning windows, so
   several times per call.
8. Changing parameters between the forward and backward passes under tile checkpointing. The
   gradients will be wrong.

</details>

<details>
<summary>Numerics</summary>

1. Ties go to the earliest position, but rounding differences between running the body on a tile and
   on the whole input can change which of two nearly equal values wins, especially in bf16 or fp16.
2. With `algorithm="tiles"`, a non-deterministic kernel can change the winner of a near-tie during
   the backward pass.
3. `cmpool.Reduce` returns float32, or float64 for a float64 body, regardless of the autocast dtype.

</details>

<details>
<summary><code>torch.compile</code></summary>

1. The pooling layer is a graph break, so `fullgraph=True` does not work and CUDA graphs are split
   at it.
2. Each batch size is compiled separately.
3. Wrapping the pooling layer in activation checkpointing is correct, but costs twice as much.

</details>

<details>
<summary>Costs</summary>

1. Memory is constant, but not necessarily small: one tile, plus the winning windows by default.
2. An input that is already on the GPU still takes up its own size in memory.
3. Winning windows that overlap are recomputed separately.
4. The default tile size favors memory over speed. A larger `tile_size` can be about 20% faster.

</details>

## Development

We use `uv` to manage the development environment. The check script runs the linter, formatter, type
checker, and tests.

```
uv sync
scripts/check.sh          # CPU tests
scripts/check.sh --gpu    # ... plus GPU tests
scripts/check.sh --all    # ... plus slow tests
```

The [benchmarks](demos/benchmarks/README.md) measure `cmpool` on synthetic data, and the
[demos](demos/README.md) use it on real data in 1D, 2D, and 3D.

## Citing

If you use `cmpool` in your research, please cite it with GitHub's "Cite this repository" button,
which reads from [CITATION.cff](CITATION.cff). Please also cite Raff et al., "Classifying Sequences
of Extreme Length with Constant Memory Applied to Malware Detection" (AAAI 2021), which introduced
the algorithm that `cmpool`'s max pooling generalizes.
