# Contributing

## Setup

```
uv sync
```

## Tests, lint and types

```
scripts/check.sh          # ruff lint + format check, ty, CPU tests
scripts/check.sh --gpu    # ... plus GPU tests
scripts/check.sh --all    # ... plus slow tests and the thorough hypothesis profile
```

Mark tests that need a GPU `@pytest.mark.gpu` and long ones `@pytest.mark.slow`.

## Benchmarks

Memory and time per training step vs input size, cmpool against a naive run and per-layer
checkpointing, on one free GPU:

```
uv run python demos/benchmarks/bench.py --case conv2d --op max --out results/conv2d-max.json
uv run --with matplotlib python demos/benchmarks/plot.py results
```

Cases, options and the current results: [demos/benchmarks/README.md](demos/benchmarks/README.md).

## Demos

Real-data demos in 1D, 2D and 3D: [demos/README.md](demos/README.md).

## Branches and releases

`main` always works. Build each feature on its own branch and merge it into `main` once
`scripts/check.sh` passes:

```
git switch -c my-feature main
# ... commits ...
git switch main
git merge my-feature
git push origin main
git branch -d my-feature
```

To release, update the version in `pyproject.toml`, `CITATION.cff` and `CHANGELOG.md` on `main`,
commit, then tag and push:

```
git tag vX.Y.Z
git push origin main vX.Y.Z
```
