# cmpool

Constant-memory pooling over convolutional feature extractors, for PyTorch.

cmpool pools a local feature extractor (the **body**: convs, local pools, pointwise layers,
residual and gated blocks) over inputs too large to run it on whole: long sequences, gigapixel
images, large volumes. Device memory stays flat as the input grows, and the results (values,
winner positions and gradients) are those of running the body on the whole input.

Max pooling follows Raff et al., "Classifying Sequences of Extreme Length with Constant Memory
Applied to Malware Detection" (AAAI 2021): run the body over the input in tiles without
gradients to find each channel's winner, then run it again, with gradients, only on the
winners' input windows. cmpool turns that into a library: any local body (checked from its
code), 1D to 3D, top-k and adaptive grids, mean, logsumexp and attention pooling, variable
lengths, padded bodies, streaming inference, `torch.compile` and autocast.

Status: first release (0.1.0), alpha. The API may still change before 1.0.

## Install

From a clone of this repository (Python >= 3.10, PyTorch >= 2.14):

```
pip install .
```

## Quickstart

1D: pool a gated conv over long sequences of varying length, kept on the host.

```python
import torch
from torch import nn

import cmpool


class GatedConv(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(4, 2 * 64, 32, stride=16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.conv(x).chunk(2, dim=1)
        return a * torch.sigmoid(b)


pool = cmpool.MaxPool(GatedConv())  # receptive field 32, stride 16, read from the code
head = nn.Linear(64, 1)
x = torch.randn(4, 4, 100_000)  # (batch, channels, length); may stay on the host
lengths = torch.tensor([100_000, 70_000, 5_000, 64])  # true lengths; the rest is padding
logits = head(pool(x, lengths=lengths))  # (4, 1)
logits.sum().backward()
```

2D: the same for images, with top-k pooling. Padded convs need `traced=True`.

```python
body = nn.Sequential(
    nn.Conv2d(3, 32, 7, stride=4, padding=3),
    nn.ReLU(),
    nn.Conv2d(32, 64, 3, stride=2, padding=1),
)
pool = cmpool.MaxPool(body, k=4, traced=True)
images = torch.randn(2, 3, 512, 512)
values, indices = pool(images, return_indices=True)  # (2, 64, 4), (2, 64, 4, 2)
```

Check a pool against a naive run of the body in your tests:

```python
pool = pool.double()  # float64, so the comparison can be tight
report = cmpool.verify(pool, images.double())
assert report.ok
```

The [user guide](docs/guide.md) covers bodies, choosing a pool, lengths, winner positions,
devices, training with autocast and `torch.compile`, and streaming inference.

## Choosing a pool

- `cmpool.MaxPool(body)`: global max per channel. Cheapest: by default backward touches only
  the winners' input windows. `k=` keeps the top k, `output_size=` gives an adaptive max grid.
  For wide bodies with large receptive fields, whose windows don't fit, `algorithm="tiles"`
  checkpoints each tile instead ([guide](docs/guide.md), section 1).
- `cmpool.Reduce(body, op=...)`: `"mean"`, `"sum"`, `"logsumexp"` or
  `cmpool.AttentionPool(C_out)` (a learned query). Every position gets a gradient, so each tile
  runs forward twice.

## What it costs

Measured on one L40S, batch 4, bf16, synthetic conv bodies, input in pinned host memory,
against running the body on the whole input ([benchmarks](demos/benchmarks/README.md)):

- **Memory is flat** in input size: about 110-130 MiB in 1D, 0.4-0.6 GiB in 2D and 1.8-2.7 GiB
  in 3D (set by the tile size), where the naive forward grows with the input and runs out of
  memory (45 GiB) at 2G positions (1D), 32768^2 (2D) and 1536^3 (3D).
- **Time depends on the body.** Max and top-k pooling (window recompute) skip the full backward
  pass, so they are faster than naive when the body's backward is costly: under 0.6x naive's
  time in 2D at 16384^2, about equal in 3D at 1024^3. With a single cheap conv (1D) cmpool's
  overhead dominates on the largest inputs, where it is 1.2x slower. On small inputs it is
  always slower.
- **Mean and attention pooling** (and max with `algorithm="tiles"`) run each tile's forward
  twice: 1.8x naive's time in 2D, 2.5x
  in 3D, 3-3.5x for the cheap 1D body.

Per-layer gradient checkpointing does not help with such inputs: each layer still holds its
whole input and output. cmpool is for inputs that do not fit, or barely fit: it trades time for
memory.

## Limits

Everything cmpool rejects, cannot detect, or does at a cost is in [docs/limits.md](docs/limits.md).
In short: the body must be local (no `GroupNorm`, attention or positional embeddings before the
pool), deterministic (eval-mode BatchNorm and Dropout only), and unchanged after the pool is
made; `cmpool.verify` catches what static analysis cannot.

## Documentation

- [User guide](docs/guide.md) and [limits](docs/limits.md).
- Design: [algorithm and API](docs/design.md), [what makes a valid body](docs/body-validation.md).
- [Prior work](docs/prior-work.md): what cmpool takes from where.
- [Benchmarks](demos/benchmarks/README.md) and demos in `demos/`.

## Development

```
uv sync                   # install
scripts/check.sh          # lint, types, CPU tests
scripts/check.sh --gpu    # ... plus GPU tests
```

License: BSD-3-Clause.
