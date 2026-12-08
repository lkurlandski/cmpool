# Scope and roadmap

Status: draft. Scope decisions are logged in `decisions.md`.

## In scope (core package)

- Constant-memory max pooling over a validated body: global, top-k, adaptive grid.
- Dense reductions (mean, sum, logsumexp, attention pooling) via per-tile checkpointing.
- Body validation: static analysis, empirical probes, public `verify`.
- Accepting off-device inputs (CPU / pinned / memory-mapped) and moving tiles to the device.
- `return_indices` (winner positions) and `Geometry` helpers to map them to input windows.
- Streaming inference (1D).
- Multi-GPU: DDP compatibility; tile-parallel search for single huge inputs.
- `torch.compile` compatibility (first-class, tested from M1).
- Exact support for internally padded bodies (D28), built in M9 with `traced=True` (D59-D62).

## In the repo, not in the package (`demos/`)

- A 1D example (a MalConv-style byte model) and a 2D example (gigapixel-style image classification),
  both on synthetic data (D29).
- Benchmarks (D52): memory and time vs input size, against a naive forward and plain gradient
  checkpointing, for max, mean and attention pooling in 1D, 2D and 3D, so users can tell
  whether they need the library.

## Out of scope

- Global Channel Gating and other architecture components.
- Data loading (datasets, samplers, collate, file readers).
- Interpretability / diagnostics tooling.
- Other frameworks (JAX, TF). The torch-free `_geometry.py` keeps a future port cheap.
- Export (ONNX etc.), deferred. A docs page can show exporting the body and looping over chunks in
  the target runtime.

## Milestones

Each milestone ends with tests passing and docs updated. Order after M5 set by D50.

- **M0: Scaffolding.** `git init`, `pyproject.toml` (uv, src layout, BSD-3), ruff, ty (D36),
  pytest markers + hypothesis profiles, one local check script (D32). `_geometry.py` with property
  tests. `src/cmpool/_reference.py`: the naive per-sample reference every equivalence test
  compares against.
  **torch.compile experiment** to settle the integration pattern (design section 10).
- **M1: 1D global max pool.** Functional + `MaxPool` with explicit geometry, lengths, `pad_value`,
  `return_indices`, off-device input (CPU, memmap), fixed-shape recompute, train/eval check,
  `verify`. Tests: equivalence (values, indices, grads for params and `x`), tiling invariance, ties,
  lengths, GPU memory, 2-process gloo DDP, **compile** (correctness + bounded recompiles,
  `compile_options`), **autocast** (fp16/bf16, eager and compiled), plus a 2D smoke test of the
  N-d internals. Start the 1D demo.
- **M2: Validation.** Static analysis with geometry inference (incl. crops and branch merges),
  `@cmpool.local`, probes, strict mode, error messages.
- **M3: Top-k + N-d.** Top-k merging with explicit tie-breaking, 2D/3D tiling with halos, 2D demo.
- **M4: Dense reductions.** Per-tile checkpointing; mean/sum/logsumexp/attention pooling.
- **M5: Streaming inference.**
- **M7: Adaptive grid pooling.** Done before M8 because it changes the search and recompute.
- **M8a: Performance, part 1.** Benchmarks in `demos/` (D52: memory and time vs input size,
  against a naive forward and plain gradient checkpointing; max, mean and attention in 1D, 2D
  and 3D), prefetch with pinned memory and CUDA streams, default tile size.
- **M9: Padded bodies** (D28). Built: zero/constant padding, `ceil_mode`, all avg pool divisors,
  with `traced=True` (D59-D62, `docs/experiments/m9-padded-bodies.md`).
- **M8b: Performance, part 2.** Only what M8a's profiles justify: winner deduplication (D31),
  merging overlapping winner windows, an opt-in native `topk` (D46).
- **Reassess before release** (D50): scope, deferred items, open Proposed decisions.
- **Release**: see "Release work" below.
- **Release work**, then the first release (D63). After that, possibly items from "Ideas" below,
  one release at a time.

## Release work

Agreed at the reassessment (2026-12-07). Done before the first public release; the order and
progress are in `status.md`.

- ~~**Name**~~: `cmpool` (D66).
- **Paper**: the maintainer is considering a paper (e.g. MLSys or JOSS). Decide the venue
  before the public release, since it constrains the release: MLSys reviews double-blind
  (arXiv allowed per the 2026 call; the repo would need an anonymized copy for review); JOSS
  needs a public repo with an OSI licence and, per its 2026 scope update, real public
  development history and use, and it asks whether the work goes beyond AI-generated code.
  Either way, keep the git history (no squash when dev material moves) and design the
  benchmarks and real-world demos as the paper's evaluation (baselines: naive, checkpointing,
  Streaming CNN, IPS where comparable).
- ~~**Supported versions**~~: the full suite passes on torch 2.14 / Python 3.10 (see
  `status.md`).
- ~~**`-inf` winners**~~: fixed exactly (see `status.md`).
- ~~**Prior work**~~: `docs/prior-work.md`. `CITATION.cff` comes with packaging.
- **Test analysis**: check the tests cover edge cases exhaustively; list and fill the holes.
- **Simplify**: review code and tests for what can be simplified or removed.
- **Organization**: review the package layout and module names for clarity and extensibility.
- **API and docstrings**: public names, signatures and defaults consistent across `MaxPool`,
  `Reduce`, the functionals and `Stream`.
- **Rough edges**: one clear list of unsupported cases, rough edges and footguns, in the docs
  and in the docstrings they concern.
- **Real-world demos**: a few limited demonstrations/benchmarks on real ML tasks and datasets
  (still in `demos/`, D8, D29). Implemented (D73-D75); the maintainer runs them.
- **Max pooling by per-tile checkpointing** (D76): a second algorithm for max pooling, the
  dense reductions' one (a no-grad running max per tile, then each tile's forward and backward
  again), whose memory is one tile's activations whatever `C_out` and the receptive field. The
  winner recompute costs `B * C_out` receptive-field windows and runs out of memory for wide
  bodies with large receptive fields (ResNet-18 `layer4` in the 2D demo). Consider exposing the
  algorithm as a user option (and a default rule), and explain in the user docs how and why
  each algorithm saves memory and when to pick which (`docs/experiments/demos.md`, finding 2).
  Merging overlapping winner windows stays an alternative idea.
- **User docs**: README (install, quickstarts, choosing a pool, costs, limits) and a user
  guide, separate from the design docs; cleaned up and tightened for the public. Docs site or
  not: to decide.
- **Dev material**: move development and AI docs (`CLAUDE.md`, `docs/status.md`,
  `docs/decisions.md`, `docs/workflow.md`, experiments) out of the public tree, e.g. to a `dev`
  branch.
- **Packaging**: metadata, version, CHANGELOG, wheel built and installed in a clean venv.
- **Hosting and CI**: no remote yet; the maintainer sets up hosting and publishing. Hosted CPU CI
  (would supersede D32): to decide.

## Ideas (not commitments)

Possible directions after the first release (D63). None is in scope until the maintainer picks
it; the real-world demos in the release work should show which ones matter. Roughly by expected
value:

1. **Select positions by a score**: the body emits a score channel plus features; return the
   top-k positions by score with their full feature vectors, with gradients through the
   recompute (multiple-instance learning pipelines pick patches this way). Reuses the max-pool
   machinery.
2. **Several pools sharing one body pass** (e.g. max plus mean over the same features), instead
   of one full body pass per pool.
3. **Richer attention pooling**: several queries or heads, gated attention (Ilse et al. 2018),
   through `AttentionPool`.
4. **Tile-parallel multi-GPU** (formerly M6): one huge input's tiles split across devices; also
   splits host-to-device copies. API open (design section 8).
5. **Dropout in max-pool bodies** with a mask seeded per position, so search and recompute
   agree (D16, design open question 3).

On request only:

6. Streaming in 2D/3D (e.g. images read row by row).
7. Reflect and replicate padding (none of the 1436 surveyed models use them; D61).
8. A fused Triton conv + running-max kernel.
