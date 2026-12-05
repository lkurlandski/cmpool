# Status

Updated at the end of every work chunk. Keep it short.

## Current milestone: M0 (scaffolding)

Done:
- Repo, `pyproject.toml` (torch >= 2.14, Python >= 3.10, BSD-3), `scripts/check.sh` (ruff, ty,
  pytest), hypothesis profiles (`HYPOTHESIS_PROFILE=thorough`).
- `src/cmpool/_geometry.py`: `Geometry` (conv/crop/chain, num_outputs, input_range/window/extent,
  outputs_per_tile), `Tile`, `TilePlan`. Property-tested against a brute-force dependency
  simulation.
- `src/cmpool/_reference.py`: naive per-sample reference (`reference_max_pool`, `normalize_lengths`)
  with sanity tests against plain torch.
- Process docs: `docs/style.md`, `docs/workflow.md`, decisions D32-D38.
- torch.compile experiment: `docs/experiments/m0-compile.md`, D39 (Proposed). The design.md
  hypothesis holds (eager loop, compiled body at fixed shapes, graph break at the pool).

Next:
1. Maintainer approval of D39 and the compiled-body API question below.
2. Then M1 (see `docs/scope-and-roadmap.md`).

## Open questions for the maintainer

- How does a user get a compiled body? `torch.compile(model)` does not reach the body inside the
  pool. Recommendation: the user passes `torch.compile(body)`; the pool registers the unwrapped
  module (`_orig_mod`) as its submodule and calls the compiled one. One way, no new kwarg.
  Alternative: a `compile=` kwarg on the pool.

- `ruff format` normalizes inline comments to two spaces, so aligned shape comments (as in the
  exeformer reference) are not possible while the formatter is on. Keep the formatter, or drop it
  and format by hand?

## Known issues

- None.
