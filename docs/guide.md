# User guide

cmpool pools a convolutional feature extractor (the **body**) over inputs too large to run it on
whole: long sequences, gigapixel images, large volumes. Device memory stays flat as the input
grows, and the results (values, winner positions and gradients) equal running the body on the
whole input. The design docs (`design.md`, `body-validation.md`) explain how; this guide shows
how to use it. Everything cmpool rejects or cannot detect is in `limits.md`.

Contents: 1. How the pools save memory; 2. Bodies; 3. Choosing a pool; 4. Variable lengths;
5. Winner positions; 6. Devices and host input; 7. Training (autocast, compile, DDP); 8.
Streaming inference; 9. Testing a pool.

## 1. How the pools save memory

A body is local: each output position depends only on a bounded window of the input (its
receptive field). cmpool runs the body over the input in **tiles**, never all at once, and
reduces each tile's output before the next. What costs memory in training is the activations
autograd keeps for backward; cmpool has two ways to avoid keeping them for the whole input.

- **Tile checkpointing** (every pool). Each tile runs under activation checkpointing and is
  reduced to a small partial: a sum, a logsumexp, attention's weighted sum, or for max the
  tile's best values and their positions. Autograd keeps only the partials. Backward runs each
  tile again, now keeping its activations, and frees them before the next tile. Memory: one
  tile's activations. Time: two forwards and one backward of the whole input.
- **Window recompute** (max pooling only). Max pooling's gradient reaches only the winners, so
  there is a shortcut: a search pass runs every tile without gradients and keeps the winning
  position per channel; then the body runs again, with gradients, on just each winner's input
  window (its receptive field). Memory and time: one forward of the whole input, plus a forward
  and backward of `B * C_out * K` windows (`K` = 1, `k` or the number of grid bins).

The window recompute is much faster when the windows are few and small: a body with few
channels or a small receptive field. It costs more than tile checkpointing when they are many
and large: 512 channels with a 435 x 435 receptive field (ResNet-18 to `layer4`) are 512
windows of 189,000 pixels per image, 23 times the default 2048^2 tile. `MaxPool(..., algorithm=...)`
chooses:

- `"windows"` (default): the window recompute. Fastest wherever its memory fits: on a 3D CT
  body (128 channels, 25 x 51 x 51 windows) it took 10.8 GiB where tiles take about 1.2 GiB,
  but ran about 3x faster.
- `"tiles"`: tile checkpointing. Use it when the windows run out of memory (wide bodies with
  large receptive fields): over ResNet-18 to `layer4` (2 images of 12 Mpx, bf16) it costs what
  mean pooling costs, 0.7 GiB, where the windows did not fit in 45 GiB. Peak memory is then
  about one tile's activations, set by `tile_size`.

Rule of thumb: the windows hold `C_out * K` receptive fields of input per sample; if that is
much more than one tile, try `"tiles"`. cmpool does not choose for you, since memory alone does
not tell which is faster. Without gradients, `"tiles"` is the search pass alone.

Both give the same winners and, up to float noise, the same values and gradients.

The input can stay on the host (CPU, pinned or memory-mapped); only tiles and winner windows
are copied to the GPU.

## 2. Bodies

A body is an `nn.Module` mapping `(B, C_in, *spatial)` to `(B, C_out, *spatial_out)`, channels
first, in 1, 2 or 3 spatial dims. It may use convs, local pools, pointwise ops (activations,
`Linear` / `LayerNorm` over channels, eval-mode `BatchNorm`), residual and gated merges.
cmpool reads the body's code when the pool is made (static analysis with `torch.fx`), proves it
local and infers its receptive field and stride:

```python
import torch
from torch import nn

import cmpool

body = nn.Sequential(
    nn.Conv2d(3, 16, 4, stride=4),
    nn.GELU(),
    nn.Conv2d(16, 32, 3, stride=2),
    nn.GELU(),
    nn.Conv2d(32, 64, 3),
)
pool = cmpool.MaxPool(body)
print(pool.geometry)  # receptive field (28, 28), stride (8, 8)
```

A body it cannot prove valid is rejected with an error naming the layer and a fix:

```python
bad = nn.Sequential(nn.Conv1d(1, 8, 3), nn.GroupNorm(1, 8))
try:
    cmpool.MaxPool(bad)
except ValueError as error:
    print(error)  # body.1 (GroupNorm) normalizes across spatial positions, ...
```

Layers that look at the whole input (`GroupNorm`, attention, `Adaptive*Pool`, positional
embeddings) belong after the pool, in the head.

**Token inputs** (bytes, characters, nucleotides) are `(B, 1, N)` integer tensors; the body
embeds them itself, so the embedding's large output never needs gradients outside the winners'
windows:

```python
class TokenBody(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(256, 8)
        self.conv = nn.Conv1d(8, 64, 16, stride=8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x.squeeze(1)).mT  # (B, 8, N)
        return torch.relu(self.conv(h))


tokens = torch.randint(0, 256, (2, 1, 10_000))
values = cmpool.MaxPool(TokenBody())(tokens)  # (2, 64)
```

**Padded bodies** (conv `padding`, `ceil_mode` pools, constant pads) need `traced=True`. The
pool then runs the body's traced graph, which pads at each sample's real edges, so results match
running the body on each sample alone. The graph is a snapshot, like `torch.jit.trace`: make a
new pool after changing the body (`limits.md` section 2).

```python
padded = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
pool = cmpool.MaxPool(padded, traced=True)
```

Reflect, replicate, circular and size-dependent ("SAME") padding are not supported.

**Opaque blocks.** If the analysis cannot follow a block you know is local and unpadded (a
custom op, Python control flow), declare its geometry. cmpool trusts the declaration, so check
it with `pool.check(x)` (section 9):

```python
@cmpool.local(receptive_field=5, stride=1)
class Smooth(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.avg_pool1d(x, 5, stride=1)


pool = cmpool.MaxPool(nn.Sequential(nn.Conv1d(1, 8, 3), Smooth()))
pool.check(torch.randn(2, 1, 100))  # probes: raises if the declaration is wrong
```

As a last resort, `strict=False` with an explicit `geometry=` accepts ops the analysis cannot
follow (with a warning) and checks the body with empirical probes on the first input instead.

## 3. Choosing a pool

| Pool | Output | Gradients reach | Cost vs one forward |
|---|---|---|---|
| `MaxPool(body)` | `(B, C_out)` | the winner's window per channel | one forward plus a small recompute, or about twice the forward (section 1) |
| `MaxPool(body, k=4)` | `(B, C_out, 4)`, sorted descending | the k winners' windows | as above, k times the recompute |
| `MaxPool(body, output_size=(2, 2))` | `(B, C_out, 2, 2)`, as `AdaptiveMaxPool2d` | one winner per bin | as above, one recompute per bin |
| `Reduce(body, op="mean")` (or `"sum"`, `"logsumexp"`) | `(B, C_out)`, float32 | every position | about twice the forward |
| `Reduce(body, op=cmpool.AttentionPool(C_out))` | `(B, C_out)`, float32 | every position, and the query | about twice the forward |

Max pooling suits sparse evidence (a motif, a lesion) and, with the window recompute, is the
cheapest. Mean and attention use every position, at the price of a second forward per tile.

```python
x = torch.randn(2, 3, 256, 256)
top4 = cmpool.MaxPool(body, k=4)(x)  # (2, 64, 4)
grid = cmpool.MaxPool(body, output_size=2)(x)  # (2, 64, 2, 2)
mean = cmpool.Reduce(body, op="mean")(x)  # (2, 64)
attention = cmpool.Reduce(body, op=cmpool.AttentionPool(64))(x)  # (2, 64)
```

`cmpool.functional.max_pool(body, x, ...)` and `cmpool.functional.reduce(body, x, ...)` do the
same without a module (the analysis is cached per body).

## 4. Variable lengths

Pad a batch to its largest sample and pass each sample's true extent as `lengths`: `(B,)` in
1D, `(B, ndim)` in 2D and 3D. Each sample is pooled over its own valid outputs only, and what
lies past its end (even NaN) changes neither values nor gradients.

```python
seq_body = nn.Sequential(nn.Conv1d(1, 32, 9, stride=4), nn.ReLU())
x = torch.randn(3, 1, 5000)
lengths = torch.tensor([5000, 1200, 40])
values = cmpool.MaxPool(seq_body)(x, lengths=lengths)
```

A sample shorter than the body's minimum input (`geometry.min_size`, the receptive field for an
unpadded body) has no output and raises; `pad_value=0.0` pads it up to that size instead.

## 5. Winner positions

`return_indices=True` also returns the winners' positions in the body's output, int64 with a
trailing axis of one coordinate per spatial dim (also in 1D). `geometry.input_window` maps a
position to the input window it was computed from:

```python
pool = cmpool.MaxPool(seq_body)
values, indices = pool(x, lengths=lengths, return_indices=True)  # indices: (3, 32, 1)
window = pool.geometry.input_window(indices[0, 0].tolist())  # (slice(start, stop),)
```

## 6. Devices and host input

The pool computes on the device of the body's first parameter or buffer (else on the input's).
Keep a large input on the host, ideally pinned; cmpool copies one tile at a time, overlapped
with compute where it can:

```python
x = torch.randn(4, 1, 100_000)  # on the host; .pin_memory() on a CUDA machine
if torch.cuda.is_available():
    seq_body = seq_body.cuda()
values = cmpool.MaxPool(seq_body)(x)  # on the body's device
```

Memory-mapped tensors (e.g. `torch.from_file`, or `torch.from_numpy` on a `numpy.memmap`) work
the same way: only the parts each tile needs are read. `tile_size=` (input elements per spatial
dim) trades memory for speed. The default is the smallest tile that came within 1.2x of the
fastest on the benchmark bodies, where memory stays low (about 110-130 MiB in 1D, 0.4-0.6 GiB
in 2D, 1.8-2.7 GiB in 3D) at most of the speed. A wide body may need smaller tiles to fit
(`limits.md` section 5).

## 7. Training

The pool is an ordinary module: put it in a model, call `backward`, step an optimizer. Put
BatchNorm in eval mode (train-mode BatchNorm and Dropout are rejected, because they make
outputs depend on the batch or on chance).

- **Autocast**: the body runs under the caller's autocast. `Reduce` returns float32.
- **`torch.compile`**: compiling a model that contains the pool compiles the body, once per
  batch size and not per input size. The pool itself is a graph break (no `fullgraph=True`).
  Keep batches the same size, or run a ragged last batch uncompiled
  (`torch.compiler.set_stance("force_eager")`). `compile_options=` overrides this.
- **DDP**: works as for any module.
- Do not wrap the pool in activation checkpointing: it already keeps no tile activations.

## 8. Streaming inference

For a 1D input that arrives in pieces (a socket, a file read in chunks), a stream gives the
same result as the pool on the whole input, with device memory of about one tile:

```python
pool = cmpool.MaxPool(seq_body)
stream = pool.stream()
for chunk in torch.randn(2, 1, 20_000).split(3000, dim=-1):
    stream.update(chunk)
values, indices = stream.result(return_indices=True)
```

`Reduce.stream()` works the same way. Streams run without gradients, in 1D only, with one
length per stream; a `MaxPool` with `output_size=` cannot stream, since its bins depend on
the total length.

## 9. Testing a pool

`cmpool.verify` runs the pool and a naive reference (the body run on each sample's whole
extent) on an input and compares values, winner positions and gradients. It is the check for
the cases cmpool cannot detect by itself (`limits.md` section 2), so put it in your test suite,
on inputs small enough for the naive run:

```python
pool = cmpool.MaxPool(seq_body.double().cpu(), k=2)
report = cmpool.verify(pool, torch.randn(2, 1, 3000, dtype=torch.float64))
assert report.ok, report
```

`pool.check(x)` runs the empirical probes instead (locality, batch independence, determinism,
tiling) on crops of `x`; use it for `@cmpool.local` declarations.

Under reduced precision, loosen `verify`'s `atol` and `rtol`, and expect a few winner
mismatches between near-equal values.
