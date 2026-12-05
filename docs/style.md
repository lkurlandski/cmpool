# Code style

Line-by-line reference: `../SSViT/exeformer/exeformer.py` (but not its module layout; that file
should be three or four modules).

## Modules

- Small modules with a clear scope, but few of them and loosely coupled. Internal dependencies stay
  shallow (no long import chains).
- Sniff test: "is this module useful by itself?" If the answer is "no" for many files, the split is
  wrong.

## Functions and classes

- Favor locality. A reader should be able to follow a function top to bottom without jumping around.
  Don't split a function just because it is long; split only when the piece is reused or is a
  meaningful concept on its own.
- Avoid swarms of tiny helpers. Medium-sized functions are fine.
- Plain functions and small classes; no inheritance hierarchies or speculative abstractions.
- Options are keyword-only. Validate at public entry points, then trust internally (`assert` for
  type narrowing is fine).

## Naming

- One name per concept across the whole project: body, tile, window, winner, geometry, receptive
  field, stride, lengths. Don't introduce synonyms.
- Descriptive names. Conventional short names are fine locally: tensor dims (`B`, `C`, `T`, `N`),
  loop indices, and conv params (`k`, `s`, `d`) next to the formula that uses them.
- No math symbols as identifiers for now; we may adopt a small set later.

## Comments and docstrings

- Code should be self-explanatory. Most functions need only a docstring.
- Comment only what is genuinely complex or surprising. Use `NOTE:` for rationale a reader would
  otherwise question.
- Shape comments at non-obvious tensor steps: `x = x.mT  # (B, T, C)`. To align a block of them,
  wrap it in `# fmt: off` / `# fmt: on` (ruff format would collapse the alignment).
- Docstrings open on their own line. Public functions document Args, Returns and, where relevant,
  Raises, with shapes, dtypes and device behavior.
- ASCII only (write `*`, `-`, `>=`, `<-`, not math symbols).

## Errors

- Raise standard exceptions (`ValueError`, `TypeError`, `RuntimeError`). Custom exceptions only when
  users truly need to catch them separately.
- Messages say what is wrong and how to fix it.

## Layout within a file

- Group related code (a public API and its private helpers) under banners:

```python
################################################################################
# Tiling
################################################################################
```

- One import per line (`from typing import Any` on its own line); ruff enforces the order.

## Tooling

- `ruff` (lint + format, line length 100) and `ty` (type checking).
- Full type hints; `X | None` rather than `Optional[X]`.

## Tests

- One test file per module; one behavior per test; test names say what they check.
- Hypothesis for mathematical properties; the naive reference for numerics.
- Real objects, not mocks. Double precision for gradient checks.
