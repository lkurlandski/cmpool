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
- **Release**: docs site, examples, PyPI.
- **After release** (D50): **M6, tile-parallel multi-GPU** (one huge input across devices), if
  M8a's benchmarks show one GPU is compute-bound rather than transfer-bound, or users ask for it;
  an optional fused Triton conv + running-max kernel.
