# cmpool

Constant-memory pooling over convolutional feature extractors for PyTorch.

Status: early development. See `docs/` for the design.

Generalizes the fixed-memory temporal max pooling of Raff et al., "Classifying Sequences of Extreme
Length with Constant Memory Applied to Malware Detection" (AAAI 2021): a local body is run over a
huge input in tiles without gradients to find max-pooling winners, then re-run with gradients only
on the winners' input windows, so peak memory does not depend on input size.

## Development

```
uv sync                   # install
scripts/check.sh          # lint, types, CPU tests
scripts/check.sh --gpu    # ... plus GPU tests
```

License: BSD-3-Clause.
