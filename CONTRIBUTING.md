# Contributing

Bug reports and pull requests are welcome. For a larger change, open an issue first to agree on
the approach.

## Setup and checks

```
uv sync                   # install, with the development tools
scripts/check.sh          # ruff lint + format check, ty, CPU tests
scripts/check.sh --gpu    # ... plus GPU tests
scripts/check.sh --all    # ... plus slow tests and the thorough hypothesis profile
```

A pull request should pass `scripts/check.sh` (and `--gpu` if it touches device code).

## Principles

- **Correctness first.** Every pooling op is tested against a naive reference that runs the body
  on each sample's whole extent: values, winner indices and gradients.
- **Reject rather than guess.** If cmpool cannot establish that a body is valid, it raises an
  error naming the layer and a fix. It never returns silently wrong results. Anything it cannot
  detect goes into `docs/limits.md` and the docstring it concerns.
- **Constant memory is a tested property**: peak device memory stays flat as the input grows.
- **N-d everywhere.** Geometry, tiling and indices are tuples over spatial dims; no 1D-only
  shortcuts. `src/cmpool/_geometry.py` does not import torch.
- **Plain autograd.** No custom `autograd.Function`, so autocast, `torch.compile` and DDP keep
  working. No data-dependent shapes or `.item()` in hot paths.
- Channels-first tensors `(B, C, *spatial)`. Python >= 3.10; the two most recent torch minor
  releases.

## Code style

- Few, loosely coupled modules, each useful by itself. Implementation modules are private;
  users import top-level names and `cmpool.functional`.
- Functions a reader can follow top to bottom; medium-sized functions are fine, swarms of tiny
  helpers are not. Plain functions and small classes, no inheritance hierarchies.
- Options are keyword-only. Validate at public entry points, then trust internally.
- One name per concept (body, tile, window, winner, geometry, receptive field, stride,
  lengths); no synonyms.
- Docstrings open on their own line; public functions document Args, Returns and Raises, with
  shapes, dtypes and devices. Comment only what is complex or surprising (`NOTE:` for
  rationale). Shape comments at non-obvious tensor steps: `x = x.mT  # (B, T, C)`.
- Standard exceptions; messages say what is wrong and how to fix it.
- `ruff` (line length 100) and `ty`; full type hints, `X | None`. ASCII only.

## Tests

- One test file per module, one behavior per test, names that say what they check.
- Hypothesis for properties, the naive reference for numerics, real objects rather than mocks.
- Double precision for gradient checks; continuous random inputs in equivalence tests, to avoid
  ties.
- Tests run on the CPU and fast by default; mark GPU tests `@pytest.mark.gpu` and slow ones
  `@pytest.mark.slow`.

## Demos and benchmarks

`demos/` holds the real-data demos and the benchmarks; they are not part of the package. Data
preparation is scripted (`demos/<demo>/prepare.sh`).
