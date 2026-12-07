# cmpool

Constant-memory pooling over convolutional feature extractors for PyTorch.

Status: early development. See `docs/` for the design.

Generalizes the fixed-memory temporal max pooling of Raff et al., "Classifying Sequences of Extreme
Length with Constant Memory Applied to Malware Detection" (AAAI 2021): a local body is run over a
huge input in tiles without gradients to find max-pooling winners, then re-run with gradients only
on the winners' input windows, so peak memory does not depend on input size.

## What it costs

Measured on one L40S, batch 4, bf16, against running the body on the whole input
(`demos/benchmarks/README.md`):

- **Memory** is flat in input size (hundreds of MiB to about 2 GiB, set by the tile size), where
  the naive forward grows with the input and runs out of memory (45 GiB) at 256M bytes (1D),
  32768^2 (2D) and 1536^3 (3D).
- **Max and top-k pooling** are faster than naive on large inputs: 8x faster in 1D at 64M bytes,
  2.3-2.6x in 2D at 16384^2, and 1.2-1.4x in 3D at 1024^3. On small 2D and 3D inputs they are
  slower than naive.
- **Mean and attention pooling** take each tile's forward twice (per-tile checkpointing): about
  half naive's time in 1D, but about 1.6x slower in 2D and 2.6x slower in 3D.

## Development

```
uv sync                   # install
scripts/check.sh          # lint, types, CPU tests
scripts/check.sh --gpu    # ... plus GPU tests
```

License: BSD-3-Clause.
