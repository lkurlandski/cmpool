# Guide

This guide shows how to build a model with `cmpool`, choose a pooling layer, and handle common
situations, e.g., padding, samples of different sizes, and inputs that don't fit in memory. The
[API reference](api.md) describes every argument in detail.

## A First Model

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
and global pools are not. Batch normalization layers are allowed, but only in eval mode.
[Dropout layers](#dropout) work in both modes.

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

There are a few kinds of invalid bodies that `cmpool` can't detect, which are listed under
[Limitations](limitations.md). To make sure that yours isn't one of them, use `cmpool.verify` to
compare your pooling layer with a naive one that runs the body on the whole input at once. We
recommend using double precision, because rounding errors can change which position wins.

```python
import copy

pool = cmpool.MaxPool(copy.deepcopy(body).double())
report = cmpool.verify(pool, torch.randn(2, 4, 3000).double())
assert report.ok, report
```

Two more things make a body invalid even though every layer in it is local. It can't use the batch
size as a number, e.g., `x / x.shape[0]`, because `cmpool` runs it on batches of other sizes. It also
can't modify a tensor in place and then use another view of the same memory. Ordinary in-place
layers, e.g., `nn.ReLU(inplace=True)` or `out += identity`, are fine.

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
| `Reduce(body, op=cmpool.AttentionPool(C, queries=4))` | `(B, C, 4)` | Four such averages |

By default, `cmpool.MaxPool` can use a lot of memory if the body has many channels and a large
receptive field. If so, pass `algorithm="tiles"` to train it the way `cmpool.Reduce` does.

### Attention Pooling

`cmpool.AttentionPool` scores every position, turns the scores into weights with a softmax, and
averages the body's outputs with those weights. By default, the score is a dot product with one
learned query. Two options make it more expressive, and they can be combined:

- `hidden=128` computes the scores with a small network, a tanh layer 128 wide. Add `gated=True` to
  multiply that layer by a sigmoid gate. These are the attention and gated attention of
  [Ilse et al.](https://arxiv.org/abs/1802.04712), often used in multiple instance learning.
- `queries=4` learns four sets of weights and returns one average for each.

```python
attention = cmpool.AttentionPool(64, hidden=128, gated=True, queries=4)
pool = cmpool.Reduce(body, op=attention)  # (B, 64, 4)
model = nn.Sequential(pool, nn.Flatten(), nn.Linear(64 * 4, 2))
```

## Options

Both layers take these options. `lengths` is passed when you call the layer, and the others when you
create it.

| Options | Default | Purpose |
|---|---|---|
| `lengths=` | full | True size of each sample in a batch |
| `traced=` | `False` | Required for bodies that pad and for dropout in train mode |
| `tile_size=` | varies | Larger is faster, smaller uses less memory |
| `pad_value=` | `None` | Pad samples shorter than the receptive field instead of rejecting |
| `strict=` | `True` | `False` allows ops the analysis can't follow, checked by probes |
| `algorithm=` | `"windows"` | `"tiles"` for bodies whose winner windows don't fit (max only) |
| `compile_options=` | `None` | Options for compiling the body, or `False` |
| `process_group=` | `None` | Split the tiles of each input over several GPUs |

The default tile size is 2^20 input elements in 1D, 2048^2 in 2D, and 384^3 in 3D. The
[benchmarks](benchmarks.md#tile-size) show how other sizes compare.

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

The `Geometry` class provides several useful features, all of which have one entry per spatial
dimension.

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

Bodies that pad internally, e.g., PyTorch convolutions with a nonzero `padding` argument, are a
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

### Dropout

Bodies with dropout layers need `traced=True` for training. `cmpool` runs parts of the body several
times on the same input, and this lets it [drop the same elements](how-it-works.md#dropout) every
time. Without it, dropout layers in train mode raise an exception when you call the pooling layer.

```python
dropout_body = nn.Sequential(nn.Conv1d(4, 64, 8), nn.ReLU(), nn.Dropout(0.2))
head = nn.Linear(64, 1)
model = nn.Sequential(cmpool.MaxPool(dropout_body, traced=True), head)
```

All of torch's dropout layers are supported: `nn.Dropout`, `nn.Dropout1d`, `nn.Dropout2d`,
`nn.Dropout3d`, `nn.AlphaDropout`, and `nn.FeatureAlphaDropout`. Functional dropout, e.g.,
`F.dropout`, is not.

Every call drops different elements, and `model.eval()` turns dropout off, as usual. You can change a
layer's `p` between training steps, but not between the forward and backward passes. Use
`torch.manual_seed` for reproducible results, which don't depend on the tile size or the device. They
do differ from those of `body(x)` with the same seed.

### Variable Length Inputs

The samples in a batch often have different sizes, but have to be padded to a common size to fit in
one tensor. Pass the true size of each sample as `lengths`, and `cmpool` will ignore everything past
the end of it. `lengths` has shape `(B,)` for 1D inputs, `(B, 2)` for 2D inputs, and `(B, 3)` for
3D inputs.

```python
pool = cmpool.MaxPool(body)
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
x = torch.randn(2, 4, 1_000_000)
if device == "cuda":
    x = x.pin_memory()
features = pool(x)
```

Pin the input (or use a `DataLoader` with `pin_memory=True`) so that `cmpool` can copy each piece
straight from it. Otherwise, `cmpool` gathers each piece on the CPU first, which is slower, and warns
you once. Set `CMPOOL_NO_SLOW_COPY_WARNING=1` to silence the warning, e.g., for memory-mapped inputs.

### Several GPUs for One Input

`DistributedDataParallel` speeds up training by giving each GPU different samples, which doesn't
help if you only have one huge sample. Pass a `process_group` to split the tiles of each input over
its GPUs instead. As usual with `torch.distributed`, run one process per GPU, e.g., with `torchrun`.

```py
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

dist.init_process_group("nccl")
device = dist.get_rank() % torch.cuda.device_count()
torch.cuda.set_device(device)

pool = cmpool.MaxPool(body, process_group=dist.group.WORLD)
model = DistributedDataParallel(nn.Sequential(pool, head).to(device))
loss = loss_fn(model(x), y)
loss.backward()
```

Every process must pass the same whole input. Each runs only its share of the tiles, but they all
get the full result, so the head and the loss need no changes. This saves time rather than memory.

Gradients are correct once averaged over the processes. `DistributedDataParallel` does so for
parameters. Without it, or if you need the gradient of the input itself, average them yourself.

Each process that pins the input holds its own copy of it in host memory. To share one copy, load it
from a memory-mapped file, e.g., with `torch.from_file(..., shared=True)`. This is slower, because
memory-mapped inputs aren't pinned. `torchrun` also limits each process to one CPU thread, so
set `OMP_NUM_THREADS` to a larger number.

To also split batches over GPUs, make a group for each set of GPUs that shares a sample with
`dist.new_group`, and let `DistributedDataParallel` use all of them.

### Streaming Inference

Some inputs are too large even for host memory or arrive a piece at a time, e.g., a file read from
disk. `pool.stream()` takes chunks of any size and produces the same result as pooling the whole
input. Streaming is for inference only, so it does not compute gradients.

```python
stream = pool.stream()
for chunk in torch.randn(2, 4, 20_000).split(3000, dim=-1):
    stream.update(chunk)
features = stream.result()
```

For images and volumes, the chunks are pieces of the first spatial dimension, i.e., rows of an image
or slices of a volume, and have to be whole in the other dimensions.

```python
image_pool = cmpool.MaxPool(torch.nn.Conv2d(3, 8, 5), tile_size=(256, 2048))
stream = image_pool.stream()
for rows in torch.randn(1, 3, 1000, 600).split(100, dim=2):  # (B, channels, rows, width)
    stream.update(rows)
features = stream.result()
```

As with whole inputs, pinned chunks are faster. You can reuse a chunk's memory once `update`
returns.

The stream keeps the input for one row of tiles on the compute device. This doesn't grow with the
number of rows, but it does grow with their width. For example, the default 2048 tile rows of a
float32 RGB image that is 100,000 pixels wide take 2.5 GB, and 256 rows take 0.3 GB. A smaller first
entry in `tile_size` therefore saves memory, but the closer it gets to the receptive field, the more
input the body has to process twice.

If the samples in a batch have different sizes, or the pool has an `output_size`, pass the full size
of each sample as `lengths` when you create the stream. `stream.result()` then raises an error until
the longest sample has arrived in full. Without `lengths`, you can call it at any time to pool the
input so far.

```python
grid_pool = cmpool.MaxPool(torch.nn.Conv2d(3, 8, 5), output_size=2)
stream = grid_pool.stream(lengths=torch.tensor([[1000, 600], [700, 500]]))
for rows in torch.randn(2, 3, 1000, 600).split(100, dim=2):
    stream.update(rows)
features = stream.result()  # (2, 8, 2, 2)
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
