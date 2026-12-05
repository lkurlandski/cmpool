# Status

Updated at the end of every work chunk. Keep it short.

## Current milestone: M1 (1D global max pool)

M0 (scaffolding) done and approved by the maintainer.

M0 delivered:

- Repo, `pyproject.toml` (torch >= 2.14, Python >= 3.10, BSD-3), `scripts/check.sh` (ruff, ty,
  pytest), hypothesis profiles (`HYPOTHESIS_PROFILE=thorough`).
- `src/cmpool/_geometry.py`: `Geometry` (conv/crop/chain, num_outputs, input_range/window/extent,
  outputs_per_tile), `Tile`, `TilePlan`. Property-tested against a brute-force dependency
  simulation.
- `src/cmpool/_reference.py`: naive per-sample reference (`reference_max_pool`, `normalize_lengths`)
  with sanity tests against plain torch.
- Process docs: `docs/style.md`, `docs/workflow.md`, decisions D32-D38.
- torch.compile experiment: `docs/experiments/m0-compile.md`. Decided: graph break at the pool,
  body compiled internally, `compile_options` (D42); autocast is a core requirement (D41); keep
  ruff format (D40).

Next (M1, see `docs/scope-and-roadmap.md`; compile/autocast design in design.md section 10, D42):
1. Functional `max_pool` + `MaxPool` (1D, explicit geometry) with the equivalence tests.
2. Carry-over from M0: compile tests must check that CUDA graphs are actually captured under
   `mode="reduce-overhead"` (not verified in the experiment).

## Open questions for the maintainer

- None.

## Known issues

- None.
