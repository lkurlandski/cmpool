# cmpool

Constant-memory pooling for PyTorch.

Standard convolutional networks are limited to processing inputs that fit in device memory.
`cmpool` runs the network over one small tile of the input at a time and pools as it goes, so memory
doesn't grow with the size of the input. The values and gradients are the same as standard
pooling's.

## Features

*Pooling Algorithms:* Exact max, top-k, grid max, mean, sum, logsumexp, and attention pooling
modules.

*Input Shapes:* 1D, 2D, and 3D variable-length inputs.

*Larger-than-Device Learning:* Train and evaluate seamlessly on inputs that don't fit in device
memory.

*Larger-than-Host Inference:* Run inference over even larger inputs that don't fit in host memory.

*Extensive Interoperability:* Use automatic-mixed-precision, just-in-time compilation, and
distributed training.

## Performance

We compared `cmpool` with naive pooling, which runs the body on the whole input at once. We measured
one training step (forward and backward) on an NVIDIA L40S (45 GiB) with synthetic convolutional
bodies, a batch size of 4, bf16 precision, and the input in pinned host memory.

![Bar charts of peak GPU memory and training step time, cmpool against naive pooling.][performance]

[performance]: https://raw.githubusercontent.com/lkurlandski/cmpool/main/demos/benchmarks/results/summary.png

The bars show the largest inputs we tested that naive pooling can fit: 2^30 in 1D, 16384^2 in 2D,
and 1024^3 in 3D. At the next size, naive pooling runs out of memory, while `cmpool` needs about the
same memory as shown here. `Reduce` takes the mean, and times are relative to naive pooling. See the
[benchmarks](https://lukekurlandski.com/cmpool/benchmarks.html) for inference, the bodies, and every
size.

If your inputs comfortably fit in device memory, naive pooling is usually faster, especially for
`cmpool.Reduce`. Use `cmpool` when they don't fit or barely fit. On large inputs, training with
`cmpool.MaxPool` is often about as fast as naive pooling, or faster.

The [demos](https://github.com/lkurlandski/cmpool/blob/main/demos/README.md) train published
architectures on real datasets. There, we show how `cmpool` compares against alternative approaches
on real 1D, 2D, and 3D processing tasks.

## Install

`cmpool` works with PyTorch 2.11 or later and Python 3.10 or later
([tested versions](https://lukekurlandski.com/cmpool/limitations.html#supported-versions)).

```
pip install cmpool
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

Some bodies need more care:

- Bodies must be local: each output may depend only on a bounded window of the input. `cmpool`
  checks this and raises an error if it can't prove it, e.g., for normalization over space or
  attention.
- Bodies that pad, e.g., with `padding=1`, and bodies with active dropout need `traced=True`.
- `cmpool` trusts what you declare with `@cmpool.local`, so a wrong declaration can silently
  produce wrong results.

<!-- links -->
## Documentation

- [Guide](https://lukekurlandski.com/cmpool/guide.html)
- [How it works](https://lukekurlandski.com/cmpool/how-it-works.html)
- [Limitations](https://lukekurlandski.com/cmpool/limitations.html)
- [Benchmarks](https://lukekurlandski.com/cmpool/benchmarks.html)
- [API reference](https://lukekurlandski.com/cmpool/api.html)
- [Demos](https://github.com/lkurlandski/cmpool/blob/main/demos/README.md)

<!-- end of links -->
## Development

We use `uv` to manage the development environment. The check script runs the linter, formatter, type
checker, and tests.

```
uv sync
scripts/check.sh          # CPU tests
scripts/check.sh --gpu    # ... plus GPU tests
scripts/check.sh --all    # ... plus slow tests
```

## Generative AI Usage Statement

Generative AI was extensively used to develop this project.

## Citing

If you use `cmpool` in your research, please cite it with GitHub's "Cite this repository" button,
which reads from [CITATION.cff](https://github.com/lkurlandski/cmpool/blob/main/CITATION.cff).

`cmpool` builds on these methods for pooling in constant memory. If your work relies on one of
them, please cite it too.

- Window recompute: Raff et al., [Classifying Sequences of Extreme Length with Constant Memory
  Applied to Malware Detection](https://doi.org/10.1609/aaai.v35i11.17131), AAAI 2021.
- Tile checkpointing: Pinckaers et al., [Streaming Convolutional Neural Networks for End-to-End
  Learning with Multi-Megapixel Images](https://doi.org/10.1109/TPAMI.2020.3019563), TPAMI 2022.
- Attention pooling across tiles: Rabe and Staats, [Self-attention Does Not Need O(n^2)
  Memory](https://arxiv.org/abs/2112.05682), 2021.
