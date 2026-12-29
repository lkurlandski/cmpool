# Decision log

Append new entries; to reverse a decision, add a new entry that supersedes the old one rather than
editing it.

**Accepted**: agreed by the maintainer. **Proposed**: introduced while drafting the spec; needs
review.

- **D1** (Accepted): PyTorch only. *Why:* Value comes from tight autograd/compile/DDP integration; a
  JAX port would need a different design.
- **D2** (Accepted): Keep geometry/tiling math torch-free (`_geometry.py`). *Why:* Near-zero cost;
  eases any future port.
- **D3** (Accepted): GCG and other architecture components are out of scope. *Why:* Library is about
  pooling, not models.
- **D4** (Accepted): Pooling variants in scope: global, top-k, adaptive max; dense reductions via
  chunked recompute. *Why:* Same machinery; avoids locking users into max.
- **D5** (Accepted): Data loading out of scope, but core ops accept off-device inputs. *Why:*
  Holding the full input on device would break the constant-memory promise.
- **D6** (Accepted): Interpretability tooling out; `return_indices` stays. *Why:* Cheap, and enough
  for users to build their own.
- **D7** (Accepted): Streaming inference and multi-GPU in scope. *Why:* Natural extensions of the
  tiled search pass.
- **D8** (Accepted): Reference models and benchmarks in `demos/`, not the package. *Why:* Keeps the
  package small.
- **D9** (Accepted): Export deferred; prioritize `torch.compile`. *Why:* Not crucial; chunk loops
  export poorly.
- **D10** (Accepted): Three-layer body validation (static, probes, `verify`); reject rather than
  guess. *Why:* Users need to know their body is valid.
- **D11** (Accepted): N-d internals from day one; ship 1D first. *Why:* Avoids a rewrite for 2D/3D.
- **D12** (Accepted): Max recompute uses plain autograd (no custom Function). *Why:* Keeps
  AMP/compile/DDP working.
- **D13** (Accepted (see D28)): v1 bodies must be unpadded (`padding=0`). *Why:* Internal padding
  breaks exact border semantics under tiling.
- **D14** (Accepted): Reference semantics = per-sample unbatched naive forward on each sample's true
  extent. *Why:* Clear target for equivalence tests and length masking.
- **D15** (Accepted): Ties: earliest position (raster order) wins. *Why:* Deterministic and
  tile-size invariant.
- **D16** (Accepted): Dropout inside body rejected in v1. *Why:* Search and recompute passes would
  see different masks.
- **D17** (Superseded by D19): Dense reductions pass body params explicitly to a custom Function.
  *Why:* Grads flow through normal autograd, so DDP hooks fire.
- **D18** (Accepted): Input is always `(B, C, *spatial)`. Token inputs are `(B, 1, N)` and the body
  embeds them. *Why:* One way to do things. Embedding outside the pool would materialize an O(T*E)
  tensor that needs grad.
- **D19** (Accepted): Dense reductions: each tile (move to device, body, partial reduction) runs
  under non-reentrant `torch.utils.checkpoint`; partials combine with plain autograd. *Why:* Far
  less code than a custom Function; AMP, DDP and compile are inherited, and dropout could work.
  Cost: device memory grows by about `B*C_out` floats per tile, which is negligible next to one
  tile's activations.
- **D20** (Accepted): Bodies must be `nn.Module`. *Why:* Simpler implementation and analysis;
  wrapping a function is trivial.
- **D21** (Accepted): Samples with no valid output position raise an error; opt-in `pad_value=` pads
  them to `R`. Top-k with fewer than `k` valid positions raises, like `torch.topk`. *Why:* Reject
  rather than guess; matches native torch.
- **D22** (Accepted): Indices: int64, shape `(B, C_out[, k], ndim)`, never squeezed. *Why:* Same
  shape for 1D and N-d; int64 because gigapixel and multi-GB inputs overflow int32.
- **D23** (Accepted): Static analysis runs once at construction and records the mode-sensitive
  submodules (BatchNorm, Dropout); each forward checks only their train/eval flags. *Why:* Catches
  `.train()` after construction while allowing frozen BatchNorm; the flags are compile guards, so
  the check is free under compile.
- **D24** (Accepted): Constant spatial crops (`x[..., a:-b]`) compose like a stride-1 kernel: `R <-
  R + (a + b)*S`. The branch-merge rule (identical geometry) is unchanged. *Why:* Makes unpadded
  residual blocks with a cropped skip valid. Analyzer support lands in M2; no change to `Geometry`.
- **D25** (Accepted): `torch.compile` is first-class: an M0 experiment fixes how the pool and
  compile fit together; compile tests run in CI from M1. *Why:* Critical requirement; retrofitting
  would be expensive.
- **D26** (Accepted): Support only the two most recent torch minor releases; Python >= 3.10 (raise
  if those torch releases require it). *Why:* Modern compile features save a lot of work.
- **D27** (Accepted): `tile_size` is input elements per spatial dim, rounded down to whole output
  positions; a heuristic default, overridable by the user. *Why:* Simple and predictable; a
  memory-budget knob can come later if requested.
- **D28** (Accepted): Exact support for internally padded bodies is deferred until the core is
  complete. The input-window calculation stays in one function in `_geometry.py`. *Why:* Padding
  wraps the tiling logic without changing its structure; it is easier to add once the test suite
  exists.
- **D29** (Accepted): The library is domain-generic; demos use synthetic data. *Why:* Demos show the
  architectures working, not results on a dataset.
- **D30** (Accepted): License: BSD-3-Clause. *Why:* Matches PyTorch; maintainer had no preference.
- **D31** (Accepted at the reassessment, see D58): Winner deduplication is an optimization, not part of the contract; the default
  recompute uses a fixed number of windows (`B*C_out*k`). *Why:* Deduplication makes the window
  count data-dependent, which hurts compile. Revisit after the M0 compile experiment and benchmarks.
- **D32** (Accepted): No hosted CI for now. All checks (lint, types, CPU and GPU tests, benchmarks)
  run locally through one script; GitHub Actions can be added later. *Why:* The GPU test surface has
  to run locally anyway, so hosted CI adds little at this stage.
- **D33** (Accepted): Benchmarks run only when the GPUs are idle; the benchmark script checks GPU
  utilization and memory before starting and refuses to run (or waits) otherwise. *Why:* Results are
  only comparable when nothing else is using the GPUs.
- **D34** (Accepted): Code style as in `agent/style.md`: few, loosely coupled modules that are useful
  on their own; locality over fine-grained functions; minimal comments; one name per concept; ASCII
  only; banners to group code. *Why:* Code is reviewed by humans; AI tends to over-modularize and
  over-comment.
- **D35** (Accepted): Raise standard exceptions (`ValueError`, `TypeError`, `RuntimeError`); body
  validation raises `ValueError`, not a custom `InvalidBody`. *Why:* Users already know them.
- **D36** (Accepted): Tooling is ruff (lint + format) and ty; ty replaces pyright. *Why:* ty is
  stable now; one toolchain vendor, fast.
- **D37** (Accepted): Code and docs wrap at 100 columns. Docs avoid tables with long rows (this log
  was converted from a table to a list; content unchanged). *Why:* Readable in a terminal.
- **D38** (Accepted): AI workflow, commits, review cadence and server resource limits as in
  `agent/workflow.md`. *Why:* Shared server; continuity across sessions; token efficiency.
- **D39** (Superseded by D42): torch.compile integration follows the M0 experiment
  (`agent/experiments/m0-compile.md`): the tile loop runs eagerly behind `torch.compiler.disable`;
  the pool calls a compiled body at one tile shape and one recompute shape; the surrounding model
  graph-breaks at the pool. The plain body is the registered submodule (clean state_dict); the
  compiled callable is a plain attribute. Tracing the loop (recompiles per length) and
  `while_loop` (needs the whole input on device) were rejected. *Why:* Only pattern that is
  correct, recompile-free across lengths and constant-memory with host input.
- **D40** (Accepted): Keep `ruff format`. Blocks whose aligned shape comments help readability
  are wrapped in `# fmt: off` / `# fmt: on`. *Why:* ruff has no option to preserve inline comment
  alignment; this keeps automatic formatting everywhere else.
- **D41** (Accepted): Autocast (AMP) support is a core requirement, as important as
  `torch.compile` (D25). Search and recompute must run under the caller's autocast state, and
  tests cover fp16/bf16 autocast in eager and compiled modes. *Why:* Long inputs are exactly
  where users train in reduced precision.
- **D42** (Accepted, supersedes D39): torch.compile integration is "graph break at the pool"
  (option B in `agent/experiments/m0-compile.md`). Search and recompute run as ordinary eager code
  behind `torch.compiler.disable`; the caller's compiled graph breaks at the pool. The body is
  compiled once (a plain attribute, not a submodule, so state_dict keys stay clean) and always
  sees one tile shape and one recompute shape. `compile_options` on the pool: `None` (default)
  compiles the body with default options when the caller is being compiled (detected with
  `torch.compiler.is_compiling()` in the traced part of `forward`); a dict always compiles with
  those options; `False` never compiles. Rejected: option E (search pass as an opaque
  `torch.library.custom_op`, recompute traced by the caller's compile). E removes the graph break
  (so `fullgraph=True` and CUDA graphs across the pool work) and applies the caller's compile
  options to the recompute, but the op boundary drops dispatcher state: autocast was off inside
  the op (fp32 search, bf16 recompute), so autocast (D41), and likewise `vmap`, would need manual
  forwarding; it also needs a module registry (in the prototype a `deepcopy` would search with the
  original's weights). Tracing the loop and `while_loop` were rejected earlier. *Why:* B inherits
  autocast and all other ambient state for free, is much simpler, and its costs (no
  `fullgraph=True`, CUDA graphs split at the pool, compile options given twice when non-default)
  were judged minor.
  Activation checkpointing around the pool re-runs the search; documented, not defended against.
- **D43** (Accepted, amends D42): Compile shapes and budgets. (1) Every tile is padded to the full
  tile shape, including for inputs smaller than one tile, so the input size never changes a
  compiled shape. (2) Instead of a compiled body stored as a plain attribute, the body runs
  through `_call(body, x)`, and each body gets its own copy of that function (fresh code object)
  per `compile_options`, compiled and kept in a weak map keyed by the body. (3) Compiled shapes
  depend on the batch size; users keep batch sizes fixed and run a ragged last batch uncompiled.
  *Why:* dynamo caps compiled versions per code object (`recompile_limit`, default 8). Measured
  in M1: shrinking tiles for short inputs recompiled per distinct length under
  `dynamic=False`, and one shared compiled function made all pools share one budget (4 bodies of
  different architectures filled it, after which pools silently ran uncompiled). Padding a rare
  short input to one full tile costs at most one tile of compute.
- **D44** (Accepted): Static analysis design (M2). (1) torch.fx only: no `torch.export` or
  module-walk fallback; an untraceable body is rejected with a pointer to `@cmpool.local`.
  (2) The graph is interpreted abstractly: each input-derived value carries axis labels (batch,
  feature, spatial i) and its geometry; parameters and constants are evaluated for real so their
  shapes can be checked where they meet the input (a constant varying along a spatial axis is
  positional). (3) `ndim` comes from the input in `max_pool`, and from the first conv/pool layer
  (or `@local` declaration) in `MaxPool`. (4) The result is cached per body (weakly); modifying a
  body after first use is not detected. (5) An explicit `geometry` must equal the inferred one.
  (6) `@cmpool.local` applies to the exact class, not subclasses. (7) Only BatchNorm/Dropout
  modules the forward actually calls are recorded as mode-sensitive (D23). (8) Functional
  dropout and batch norm are rejected (their mode is a traced constant). *Why:* fx is enough for
  the bodies we target and the fallbacks add code paths that are hard to make sound. Known gap:
  tensor factories called without input-derived args (e.g. `torch.randn(3, 1)`) run once at
  trace time and look like constants; the determinism probe covers them.
- **D45** (Accepted): `strict=False` and probes. (1) `strict` is on both `MaxPool` and
  `max_pool`. (2) `strict=False` downgrades only "cannot follow" failures (unknown op, untraceable
  body, reshape) to a warning; known-invalid ops are still rejected. (3) An unproven body needs an
  explicit `geometry`; the probes check it but never infer it. (4) Probes run automatically only
  for unproven bodies, on the first input at least as large as the receptive field; a body proven
  by static analysis is not probed unless the user calls `pool.check(x)`. (5) `check` takes the
  input explicitly (probes need real data, e.g. valid tokens). (6) Probes run outside autocast,
  under no_grad, on the first two samples cropped to 6 outputs per dim, with tolerance 1e-3 of
  the largest output. *Why:* reject rather than guess (no geometry from probes); no surprise
  extra body calls for proven bodies; one cached check otherwise.
- **D46** (Accepted at the reassessment): Top-k API (M3). `k=None` (default) is global max with output `(B, C_out)`
  and indices `(B, C_out, ndim)`; an int `k` (including 1) adds a `k` axis: `(B, C_out, k)` and
  `(B, C_out, k, ndim)`, sorted descending. The search pass uses `max` when `k == 1` and a stable
  sort of each tile otherwise, then merges with the running top-k by position, then stably by
  value. A sample with fewer than `k` output positions raises before the search. *Why:* the output
  rank follows the argument's type, not its value (like `torch.max(x)` vs `torch.topk(x, 1)`), and
  it matches the reference, which already used `k=None`. The design draft had `k=1` as the
  default, which would make `k=1` and `k=2` differ in rank. Sorting a whole tile costs more than
  `torch.topk` but gets ties right. Measured on GPU: about the same as `topk(4)` on a small tile
  (4 x 64 x 3.7k scores: 44 vs 88 us), 12x slower on a large one (8 x 128 x 65k: 22 vs 1.9 ms).
  Maintainer: keep the stable sort; if end-to-end profiling (M8) shows it is a bottleneck, add an
  opt-in flag for native `torch.topk` with ties broken arbitrarily (indices and gradients may then
  differ from the reference on ties). Packing value and position into a unique int64 key was
  considered and rejected as too complicated for the gain.
- **D47** (Accepted at the reassessment): Dense reduction API (M4). `cmpool.functional.reduce(body, x, *, op="mean",
  geometry, strict, lengths, pad_value, tile_size, device, compile_options)` and
  `cmpool.Reduce(body, *, op=...)`, `op` one of `"sum"`, `"mean"`, `"logsumexp"` or a
  `cmpool.AttentionPool(C_out)` module (registered as a submodule, its query gets gradients). Output
  `(B, C_out)` in float32, or float64 for a float64 body: partials and their combination run outside
  autocast in at least float32, since sums over millions of positions in bf16/fp16 lose too much.
  `pad_value` is accepted (same meaning as for `max_pool`, shared code); `k`, `output_size` and
  `return_indices` are not. `AttentionPool`: one learned query `q` of size C, score `q . h_p`,
  softmax over the sample's valid positions; `q` starts at zero, so the pool starts as mean pooling
  (no `1/sqrt(C)` scale, which a learned query makes redundant). It is also a plain layer on a
  materialized `(B, C, *spatial)` tensor, which the reference uses. *Why:* one name per reduction,
  extension point for learned reductions without a registry; float32 partials avoid silent
  precision loss.
- **D48** (Accepted at the reassessment): The per-tile checkpoints run with `preserve_rng_state=False`. *Why:* bodies
  hold no randomness (train-mode Dropout is rejected), and replaying RNG state raises when compiling
  the body first touches the device inside the checkpoint. Supporting Dropout later (design.md
  section 5) means turning it back on. Related caveat, found in testing: if the body's compiled
  guards fail between forward and the backward recompute (e.g. guards on Python state the body
  mutates), the recompute runs a different graph and the checkpoint raises a metadata mismatch.
  This is loud, not silent, and normal bodies do not mutate Python state.
- **D49** (Accepted): Streaming API (M5). `MaxPool.stream()` and `Reduce.stream()` return a
  `cmpool.streaming.Stream` with `update(chunk)`, `result(*, return_indices=False)` and `length`.
  Differences from the design draft: no `batch_size=` argument (B comes from the first chunk; later
  chunks must match), and indices only with `return_indices=True`, as in `forward`. `result()`
  does not consume the stream. No functional entry point and no `lengths` (one length per stream).
  The stream runs only full tiles during `update`, so the body sees one shape and memory is one
  tile; `result()` runs the last partial tile. Chunks are copied to the device with blocking
  copies. *Why:* one way to stream, mirroring the modules' forward; the batch size is redundant
  with the chunks; non-blocking copies from a pinned buffer that the caller refills would race.
  The maintainer accepted this at the M5 review: streams keep blocking copies, and non-blocking
  stream copies are not planned (hard to write and debug for a small gain).
- **D50** (Accepted): Milestone order after M5: M7 (adaptive grid), M8a (benchmarks, prefetch,
  tile-size default), M9 (padded bodies, starting with a design note), M8b (profile-driven
  optimizations), then reassess before release. M6 (tile-parallel multi-GPU) and the fused Triton
  kernel move after release; multi-GPU stays in scope (D7). Moves M9 ahead of release (refines
  D28's "after the core is complete"). *Why:* M7 completes the pooling API and changes the code M8
  optimizes; benchmarks decide whether M6 is worth building (one GPU may be transfer-bound) and
  DDP already covers the common case; bodies with `padding="same"` are the likely biggest
  adoption barrier.
- **D51** (Accepted): Adaptive grid API (M7). `output_size=int | Sequence[int] | None` on
  `max_pool` (and `MaxPool`); an int is broadcast to all spatial dims, `None` entries (keep the
  input size, as torch allows) are rejected because they are not constant memory. Bins follow
  `torch.nn.AdaptiveMaxPool*d` over each sample's own valid output positions, so samples with
  different `lengths` get different bins, and a grid finer than the outputs repeats positions as
  torch does. Output `(B, C_out, *output_size)`, indices `(B, C_out, *output_size, ndim)` in global
  output positions; ties go to the earliest position in raster order within the bin. `k` and
  `output_size` together raise (top-k per bin stays out of scope). Streams reject a grid: bins
  depend on the total length, which a stream only knows at the end. Search: each tile is reduced
  per bin one dim at a time (bins are boxes), materializing `G_last` masked copies of the tile's
  body output in the first step; the recompute reuses top-k's, with `B*C_out*prod(output_size)`
  windows. *Why:* matches the torch semantics users know; per-sample bins keep the reference
  semantics (each sample pooled alone); the per-bin masked max is fixed-shape and simple, and the
  extra memory is a multiple of the body's final output only.
  Accepted by the maintainer at the M7 review.
- **D52** (Accepted): Benchmark scope. The benchmarks show users when they need the library:
  for a few representative pooling types (max, mean, attention), each in 1D, 2D and 3D, they
  report both memory and time vs input size against a naive forward and per-layer gradient
  checkpointing, including where the baselines run out of memory. Not every pooling type in
  every dimension. Order: profile and tune the tile size first, then build the full suite. How
  to present the time cost (latency, throughput, largest input or batch under a memory budget)
  is decided after the first full runs; it may be negligible in many cases. *Why:* the
  library's value is performance, mainly memory, and users need evidence per use case.
- **D53** (Accepted, amends D43 (1)): The last tile per dim is cut to the outputs it holds when
  the body runs eagerly; a compiled body still gets every tile padded to the full tile shape. No
  option. *Why:* padding wastes up to a tile of work per dim. Measured in M8a with 1024^2 and
  188^3 tiles (`agent/experiments/m8a-profile.md`): no gain in 1D/2D, 5-10% for 3D max, 18-29%
  for 3D mean, and more with larger tiles. Under compile, cut tiles would add shapes, and running
  them eagerly would leave inputs smaller than one tile (common with a large default tile) never
  compiled. The maintainer asked for the simplest choice and not to spend more on it now.
- **D54** (Superseded by D56; D27 left the default to measurement): Default tile size. A tile of 2^19
  input elements per sample in 1D, 2^20 (1024^2) in 2D and 2^24 (256^3) in 3D and above;
  each side is raised to at least `4 * (R - S)` (4 halos) and to `R`. *Why:* the M8a sweep
  (`agent/experiments/m8a-profile.md`; B=4, three bodies, max and mean): the old 2^16 was 2-250x
  slower than the best tile. The best volume grows with the dims because halos cost more in more
  dims. The chosen sizes are within about 20% of the fastest tile measured for each case, at a
  few hundred MiB for B=4, except 2D max (38 ms vs 23 ms at 2048^2, which takes 4x the memory;
  2D timings at 1024^2 ranged 23-38 ms across runs). The halo floor guards bodies with large overlaps; it does not change
  the measured bodies' tiles. Memory depends on the body's width, which the default cannot see:
  users with wide bodies lower `tile_size`.
- **D55** (Accepted, supersedes D33): Benchmarks need one free GPU, not idle GPUs. The benchmark
  picks the first GPU with no other process and at most 5% utilization (or checks the one given
  with `--gpu`), refuses to run if there is none, and records whether another process appeared
  on it by the end. Other GPUs may be busy. *Why:* a benchmark uses one GPU; on the shared
  server some GPU is nearly always busy, and waiting for all of them stalled the benchmarks.
- **D56** (Accepted, supersedes D54): The default tile is the fastest one in the M8a sweep for
  each number of dims: 2^19 input elements per sample in 1D, 2048^2 in 2D, 352^3 in 3D and
  above, each side still raised to at least `4 * (R - S)` and `R`. Tiles that cover the whole
  sweep input (4096^2) are left out: they are no longer tiling. Memory cost of the faster tiles
  at B=4 (`agent/experiments/m8a-profile.md`): 2D about 430-530 MiB (1024^2: 110-135), 3D about
  1.4-1.7 GiB (256^3: 550-680), still flat in input size. Time cost is stated plainly, as
  measured: max and top-k are faster than naive on large inputs; dense reductions are slower in
  2D and 3D; the README and `demos/benchmarks/README.md` say by how much. *Why:* the maintainer
  wants the best measured tile as the default, and the cost stated as it is. Users short on
  memory lower `tile_size`.
- **D57** (Accepted, amends D50): M8b (profile-driven optimizations) comes before M9 (padded
  bodies). Optimizations stay light: each must be simple, robust to future changes, and show a
  measured gain. *Why:* the maintainer's call after the M8a results.
- **D58** (Accepted at the reassessment): No winner deduplication in the recompute for now (D31 stands: one window
  per winner). *Why:* on the benchmark inputs 97-100% of winner windows are distinct
  (`agent/experiments/m8b-profile.md`), so it cannot show the measured gain D57 asks for. Revisit
  if a trained model shows many shared winners.
- **D59** (Accepted, M9): `Geometry` gains padding `(left, right)` per dim, composed like the
  receptive field. Output `j` reads `[S*j - PL, S*j - PL + R)` clipped to the sample; a sample of
  length `L` has `floor((L + A) / S)` outputs with `A = PL + PR - R + S` (`ceil_mode` pools fit
  the same form). Branch merges need the same `S` and `A` (same output grid), and the merged
  window is the hull of the branch windows. Unpadded bodies are unchanged. *Why:* exact counts and
  windows for padded bodies; ResNet blocks merge branches with different receptive fields
  (`agent/experiments/m9-padded-bodies.md`).
- **D60** (Accepted, M9): Each sample's end is handled by masks: a copy of the traced graph sets
  each padded op's input to the op's pad value past the sample's end at that layer (avg pools get
  a computed divisor). Tiles and recompute windows start on the stride grid, are clipped at 0,
  keep one shape, and drop outputs near artificial edges. Padded bodies run this masked copy;
  unpadded bodies run `forward` as before. *Why:* cutting slices at each sample's end gives up to
  `S` shapes per dim; hooks miss functional calls and modify user modules; masks inside
  `torch.compile`'s graph break where compile falls back to Python. Checked exact in float64.
- **D61** (Accepted, M9): Scope follows two principles. P1 (locality): an output depends only on a
  bounded input window and where it meets the sample's edges; circular and size-dependent
  ("SAME") padding break it and are rejected. P2: cmpool must see every padded op, so opaque parts
  (`strict=False`, `@local`) must be unpadded. Built: zero-padded convs, constant pads, padded and
  `ceil_mode` max/avg pools (`count_include_pad` either way). Not built until needed: reflect,
  replicate. Amends D13. *Why:* measured on 1436 timm/torchvision models, this covers every
  padding kind they use except TF "SAME" ports; reflect/replicate occur in none.
- **D62** (Accepted, M9): `traced=True` runs the body as its traced graph instead of `forward`.
  Padded bodies require it (without it a padded layer is rejected, with a message saying why and
  naming the flag); any other fully analyzable body may use it; `strict=False` with it raises.
  With it cmpool checks the traced-graph contract: train and eval traces must match, tracing must
  not write module attributes, no forward hooks on the body module or global ones, and replaced
  submodules/tensors or `forward` trigger re-analysis. Not the default; docs say to use it only
  when required. *Why:* the traced graph follows the `torch.jit.trace` contract, stricter than
  `torch.compile`'s, so users opt in knowingly; naming the flag after how the body runs (not after
  padding) gives it one meaning and lets future features that need the graph reuse it.
- **D63** (Accepted, amends D50): After the reassessment, the next step is the release work
  (`scope-and-roadmap.md`), then the first release. M6 (tile-parallel multi-GPU), the Triton
  kernel and other possible features are kept as "Ideas", not milestones: each is built only if
  the maintainer picks it later. *Why:* the maintainer would build M6 before release if it were
  the last planned feature; since there are several plausible further features, release first
  and decide on them one by one, informed by real-world demos and users.
- **D64** (Accepted, release step 3): Implementation modules are private (`_analysis`,
  `_modules`, `_reductions`, `_streaming`, `_validation`, `_tiling`, plus `_geometry` and
  `_reference`). The public API is the top-level names (`MaxPool`, `Reduce`, `AttentionPool`,
  `Geometry`, `local`, `verify`, `VerifyReport`, `Stream`) and `cmpool.functional`. `Stream` is
  exported for type hints; streams are made only by `pool.stream()`. *Why:* one import path per
  name, and internals can move after release without breaking users
  (`agent/experiments/step3-proposal.md`).
- **D65** (Accepted, release step 3): `Geometry`'s public surface is the constructor and its
  fields, `ndim`, `padded`, `conv`, `chain`, `num_outputs` and `input_window`. Composition and
  tiling helpers (`identity`, `crop`, `then` -> `compose`, `merge` -> `merge_branches`,
  `input_range`, `input_slice`, `input_extent`, `outputs_per_tile`) are functions in the private
  `_geometry` module. The functionals lose `device=`: every pool and stream runs on the device of
  the body's first parameter or buffer, else on the input's. *Why:* users need to state and read
  a geometry, not tile it; one device rule for all entry points, and buffers let a body without
  parameters pick the GPU (`agent/experiments/step3-proposal.md`).
- **D66** (Accepted, release step 5): the name stays `cmpool` (package, import and PyPI name).
  *Why:* free on PyPI, no ML project of that name, already used everywhere; ten alternatives
  were considered (`agent/prior-work.md`, "Name").
- **D67** (Accepted 2026-12-08, release step 7a): the benchmarks use synthetic,
  library-only bodies (`gated1d`, `conv2d`, `conv2d-padded`, `conv3d`) with continuous float16
  input, not the demo bodies; the demo-body cases are dropped (results in git history), and
  everything was rerun once on one GPU. Alternative: keep the demo-body cases, labeled, next to
  the synthetic ones. *Why:* the 1D demo body's byte embedding made most of naive's cost and is
  data-dependent; one set of numbers is simpler to explain
  (`agent/experiments/step7a-benchmarks.md`).
- **D68** (Accepted 2026-12-08 as "revisit"; outcome in D72): revisit the default 1D tile (D56: 2^19
  per sample). For the synthetic 1D body 2^21 is 1.7x faster at 246 instead of 63 MiB; the M8a
  sweep picked 2^19 on the embedding body. Recommendation: rerun the M8a sweep on the synthetic
  bodies (1D, and 2D/3D to check D56 there) and pick the default from both; or keep 2^19 and
  document "try larger tiles for cheap bodies" (done in `docs/limits.md`). Not changed tonight:
  D56 is Accepted.
- **D69** (Accepted, the maintainer's answer to D67): benchmarks measure cmpool's core
  operations alone (synthetic, library-only bodies, no training-loop parts); the real-world
  demos report memory and time too, but need not isolate the library. *Why:* benchmark numbers
  must not mix cmpool with other parts of a model that cmpool also affects.
- **D70** (Accepted, the maintainer's answer on step 7b): demos use real datasets, real tasks
  and published architectures (no synthetic tasks), trained for a few epochs, each reporting
  accuracy, memory and time. Server limits may be exceeded only under the maintainer's
  supervision. Candidates: `agent/experiments/step7b-demos-proposal.md`, "Revision".
- **D71** (Accepted, the maintainer's answer on step 9): the formal documentation is public
  (README, `CHANGELOG.md`, `CITATION.cff`, `docs/guide.md`, `docs/limits.md`, `agent/design.md`,
  `agent/body-validation.md`, `agent/prior-work.md`); the working documentation (status,
  decisions, workflow, experiments, CLAUDE.md, style, roadmap) is not published. The move
  follows `agent/experiments/step9-dev-material-plan.md`, with the notes branch kept private,
  done right before the first push. Benchmark input stays float16 (the maintainer: floats are
  more representative of the architectures than integers). First release: version 0.1.0,
  author Luke Kurlandski (no email in the metadata); URLs once the repository is hosted.
- **D72** (Accepted, supersedes D56; the maintainer's answer to D68): the default tile is the
  smallest tile within 1.2x of the fastest, for both max and mean, on every synthetic
  benchmark body (padded 2D included), among sides that are powers of two (the maintainer's
  preference; 384 allowed in 3D, where it is clearly better than 256 and 512). Result
  (`agent/experiments/d68-tile-sweep.md`): 2^20 input elements per sample in 1D, 2048^2 in 2D,
  384^3 in 3D and above, each side still raised to at least `4 * (R - S)` and `R`. The
  benchmarks use the default. *Why:* the maintainer wants a tile that is fast but also shows
  how little memory cmpool needs, not the fastest one. 1D: 218 vs 192 ms (fastest) for max at
  124 vs 490 MiB. 2D: 1024^2 is 1.3-2.4x the fastest for the padded body, whose traced graph
  costs per tile. 3D: 384^3 is the fastest measured for max and mean, 512^3 no faster at 2.4x
  the memory, 256^3 1.31x the fastest.
- **D73** (Accepted, the maintainer's answers of 2026-12-08): the demo datasets are BV-BRC
  E. coli AMR genomes (1D), CBIS-DDSM (2D) and LIDC-IDRI (3D) (`step7b-demos-proposal.md`,
  second revision). All three stay in `/scratch/$USER/cmpool-demos/` at once (about 0.5 TB
  allowed, about 235 GB used), downloaded in full; raw files are deleted after conversion.
  Every download and preprocessing step is a committed script (`demos/*/prepare.sh`). The
  synthetic demos (`demos/seq1d`, `demos/image2d`) are removed (D70: no synthetic tasks); the
  full runs take about one day on one GPU and are run by the maintainer.
- **D74** (Accepted 2026-12-08, with the changes in D75): the demo protocol and models
  (`agent/experiments/demos.md`). cmpool is trained at full size with each demo's own tile (a few
  times the receptive field: 2^18, 1024^2, 128^3; the defaults use 4-20x more memory on these
  bodies); naive and per-stage checkpointing get 50-step measurement runs only (exactness makes
  their trained accuracy equal cmpool's), and naive is trained at the largest size that fits
  (crop to 2 Mb, downscale 2x). Attention is the pool in 2D (max pooling's recompute over
  ResNet-18 `layer4` is OOM), attention and max in 3D, max and attention in 1D.
  *Alternatives:* train every baseline to the end (about 2x the time, same accuracy); a 1x1
  projection to few channels so 2D max pooling fits.
- **D75** (Accepted, the maintainer's answers on the demos, 2026-12-08): no gigapixel dataset;
  the three demos show off-the-shelf networks with less memory, and users adapt them to larger
  inputs. 2D trains attention and mean pooling (max pooling over ResNet-18 `layer4` runs out of
  memory), replacing the max measurement in D74. The 3D label is the nodule-level LIDC
  convention (median rating of nodules marked by at least 3 radiologists: above 3 malignant,
  below 3 benign, 3 left out; scan malignant if any nodule is), with our own grouping of marks
  instead of pylidc (`demos/ct3d/convert.py`). Every demo also measures memory and time vs
  input size (`demos/scaling.py`). Streaming inference gets a demo with the multi-GPU work for
  single very large inputs. Open idea from the discussion: max pooling as a dense reduction
  (per-tile checkpointing, one tile's memory, dense-reduction time) or merged winner windows,
  for wide bodies with large receptive fields (`agent/experiments/demos.md`, finding 2).
- **D76** (Accepted, the maintainer, 2026-12-08): before the release, add max pooling by
  per-tile checkpointing next to the winner recompute, consider exposing the algorithm as a user
  option, and explain in the user docs how and why each algorithm saves memory (release work in
  `agent/scope-and-roadmap.md`). For now the 2D demo's second pool is mean.

- **D77** (Accepted, the maintainer, 2026-12-08; implements D76): max pooling gets a second
  algorithm built exactly like the dense reductions, so cmpool has two algorithms in all: *tile
  checkpointing* (every op) and the *window recompute* (max only). With gradients, each tile runs
  under non-reentrant checkpointing and returns its candidates (top-k or grid-bin winners, values
  picked by index so each carries one position's gradient); the merges run outside with plain
  autograd. Memory: one tile's activations plus `B * C_out * K` candidates per tile; time: two
  forwards and one backward of every tile. Without gradients it is the search alone. Option
  `algorithm="auto" | "windows" | "tiles"` on `max_pool` and `MaxPool`, default `"auto"`: windows
  when the winner windows' input (`B * C_out * K * prod(window)`) is at most one tile's
  (`B * prod(tile)`), else tiles, so `tile_size` bounds memory either way; `C_out` comes from one
  cached no-grad run on the smallest input. Rejected: a no-grad search, then checkpointed reruns
  of only the tiles holding winners (exact positions, but a third algorithm and one more
  forward). Accepted rough edge: the backward recomputes each tile and picks its candidates
  again; a non-deterministic kernel could move a near-tie, sending the gradient to a position
  whose value differs from the returned one by float noise.
- **D78** (Accepted, the maintainer, 2026-12-08; supersedes D77's `"auto"`): max pooling's
  `algorithm` is `"windows"` (default) or `"tiles"`; no automatic choice. *Why:* the proposed
  rule (windows if their input is at most one tile's) compares memory proxies, not speed: it
  picked tiles for the 3D demo, where windows fit in 10.8 GiB and ran about 3x faster. Switch
  automatically only given a heuristic that is reliably right. The guide gives a rule of thumb
  instead.
- **D79** (Accepted, the maintainer, 2026-12-08; supersedes D75's 2D mean): the 2D demo trains
  attention and max pooling, max with `algorithm="tiles"` (D77), like the other demos (two pools
  each, max and attention). Mean was only a stand-in while max ran out of memory; the demos no
  longer offer mean. `Spec.algorithm` sets a demo's max algorithm, recorded in its results.
- **D80** (Accepted, the maintainer, 2026-12-08): release first, choose the paper venue later.
  The venue no longer gates the release. *Why:* releasing rules out neither option: JOSS wants a
  public repository with real history, and MLSys (arXiv allowed per its 2026 call) would review
  against an anonymized copy, with the public repo a known risk to double-blind review. Git
  history is still kept (no squash), so either venue stays open.
- **D81** (Accepted, the maintainer, 2026-12-09; replaces the step 9 notes-branch plan): the
  development branch is `dev` (all history and notes; may be pushed to GitHub). `main` is a
  release branch created without history (orphan), holding only cleaned-up public files, one
  commit per release. *Why:* the released branch must not carry development notes in its tree
  or its history; `dev` on GitHub keeps the real development history public.
- **D82** (Accepted, the maintainer, 2026-12-09): the released documentation is the README plus
  the docstrings. The README is skimmable: features, public API, short usage examples, a brief
  section on the two algorithms, and the limitations enumerated (each also in its docstring).
  `docs/guide.md` and `docs/limits.md` are removed (merged into the README); `design.md`,
  `body-validation.md` and `prior-work.md` stay on `dev` only. `CONTRIBUTING.md` covers only
  how to run the checks, benchmarks and demos. `CITATION.cff` cites cmpool alone; Raff et al.
  are credited in the docstrings and the README's algorithm section. *Why:* users don't read
  long docs, and the code is documented.
- **D83** (Accepted, the maintainer, 2026-12-09; replaces D81): standard layout. One branch,
  `main`, with the full development history; releases are tags (`vX.Y.Z`, steps in
  `CONTRIBUTING.md`). Development material (`CLAUDE.md`, `docs/`, `demos/experiments/`,
  `demos/run_all.sbatch`) was untracked in 7de5d3c and is listed in `.git/info/exclude`; it
  stays in older history. No release is tagged yet; `v0.1.0` will be the first public
  release. No attribution trailers on new commits. Features are built on branches and merged into
  `main` when the checks pass; `main` always works. *Why:* the usual open-source
  setup, simplest; the two-branch export was too complicated.
- **D84** (Accepted, the maintainer, 2026-12-09; amends D82 and D83): no `CHANGELOG.md` and no
  `CONTRIBUTING.md`. Release notes go on the GitHub Release of each tag; the check commands are
  in the README's "Development" section; benchmark and demo commands stay in the demos'
  READMEs; branch and release steps are in `agent/workflow.md`. `CITATION.cff` stays (GitHub's
  "Cite this repository" button, Zenodo). The README is restructured: intro, quickstart (body
  + head), bodies (locality), choosing a pool, recipes (one sentence and one snippet each), API
  tables, how it works, performance table, limitations in collapsible groups. *Why:* a small
  project; the files repeated the README or held maintainer-only process.
- **D85** (Accepted, the maintainer, 2026-12-13): tiles of pinned host input are copied to a
  CUDA device by the copy engine straight from the input (`cudaMemcpy2DAsync` /
  `cudaMemcpy3DAsync` through `ctypes`, from the `libcudart` torch loaded), on a side stream,
  instead of being gathered on the CPU into a pinned buffer. Any other host input (pageable,
  memory-mapped, not row-major, requiring grad), or no `libcudart` found (ROCm, Windows, some
  builds), keeps the gather; `max_pool` and `reduce` then warn once, silenced by
  `CMPOOL_NO_SLOW_COPY_WARNING=1`. Streams keep their own copy path and never warn. *Why:* the
  CPU gather dominated and varied 0.6-8 s per step for 2D/3D `Reduce` (thread placement), and
  `Reduce`'s copies did not overlap with compute. Prototype on GPU 3 (L40S): 2D mean 16384^2
  1.0-2.4 s -> 572 ms, 3D mean 1024^3 1.73 -> 1.13 s, 1D mean 256M 635 -> 472 ms, same peak
  memory, stable to ~1%. `ctypes` is stdlib (no new dependency); `cuda-python` was rejected as
  a dependency for two calls. torch's host allocator does not see these copies, so a one-element
  torch copy from the same input follows them on the stream to hold its pinned block.
- **D86** (Accepted, the maintainer, 2026-12-14; amends D82): the README credits the methods
  for pooling in constant memory that cmpool builds on, in a list under "Citing": Raff et al.
  (window recompute), Pinckaers et al., Streaming CNN (tile checkpointing), and Rabe and Staats
  (attention pooling across tiles). The Tile Checkpointing section says how it differs from
  Streaming CNN: pooling tile by tile keeps memory constant rather than just lower.
  Commonplace techniques (gradient checkpointing, online softmax, k-max and attention pooling,
  receptive field arithmetic) are not cited. Docstrings are unchanged, so no release is needed;
  PyPI shows the new README at the next release. The README also gains a generative AI usage
  statement. *Why:* the maintainer wanted fairer credit; Streaming CNN is the closest prior
  algorithm to tile checkpointing.
- **D87** (Accepted, the maintainer, 2026-12-22; replaces D32): hosted CI on GitHub Actions, on
  every push to `main` or `dev`: lint, types and CPU tests on Python 3.10-3.14, with torch 2.14 on
  3.10 and 2.15 elsewhere, both from the CPU-only index (the locked torch is a CUDA build of
  several GB). GPU and slow tests stay local. *Why:* the repository is public, and checks ran
  only when someone ran them.
- **D88** (Accepted, the maintainer, 2026-12-22; replaces D83): blobhoard's layout. `dev` holds
  everything, including `CLAUDE.md` and `agent/` (the notes formerly in the untracked `docs/`);
  `main` gets one squashed commit of the public files per release. Unlike blobhoard, `main` keeps
  its existing history, so the branches share the commits up to f4491da. *Why:* the notes get
  history and a backup, and `docs/` is free for the public documentation.
- **D89** (Accepted, the maintainer, 2026-12-22; replaces D82): a documentation site as in
  blobhoard (Sphinx, MyST, furo, GitHub Pages) with a guide, how it works, limitations,
  benchmarks and the API reference; the README keeps the pitch, a short performance table,
  install, quick start and links. *Why:* the README had become the manual.
- **D90** (Accepted, the maintainer, 2026-12-23): releases are made by a short shell script that
  checks out `main` in place, `release/publish.sh`, instead of blobhoard's `publish.py` with a
  second worktree. *Why:* no extra directory next to the project, and far less code; the guard runs
  first, so the working tree leaves `dev` only for about a second.
- **D91** (Accepted, the maintainer, 2026-12-23; extends D47): `AttentionPool(channels, *,
  hidden=None, gated=False, queries=None)`. `hidden` and `gated` score positions with the tanh and
  gated attention of Ilse et al. 2018, always with biases; the pooled values stay the raw features.
  `queries=Q` gives `(B, C, Q)`, like `MaxPool(k=...)`, and starts random; None starts at zero, as
  before, and keeps the state_dict. No multi-head option. *Why:* the standard multiple-instance
  learning head could not be built from the existing op. Heads are a special case of queries, and
  projections belong in the body or the head. Design: `agent/experiments/attention-design.md`.
- **D92** (Accepted, the maintainer, 2026-12-23; settles the open API of M6): one huge input's
  tiles are split over GPUs with `process_group=` on the pools and functionals: one process per
  GPU, the whole `x` on every rank, the full result on every rank. No `devices=[...]` for now.
  *Why:* it fits how multi-GPU training is launched, works across nodes, and leaves the body,
  autograd and compile paths alone; `devices` needs replicas, gradients back to the original and
  thread-safe checkpoint reruns, and can be added later without breaking anything.
- **D93** (Accepted, the maintainer, 2026-12-23): with a group, gradients are exact after averaging
  over its ranks, and every rank recomputes all winner windows. *Why:* DDP averages, so the
  alternative (exact after summing) would be silently wrong under it; the windows are a small part
  of the work, and splitting them needs communication in backward.
- **D94** (Accepted, the maintainer, 2026-12-23; extends D49): streams accept 2D and 3D bodies, along
  the first spatial dim only. The input of one row of tiles is buffered on the compute device, so
  memory is flat along that dim but grows with the cross-section; users shrink it with fewer tile
  rows. *Why:* files are read by rows or slices, and no new API is needed. A host buffer would keep
  device memory flat in every dim, but costs a copy and pinning rules; smaller tiles suffice.
  Streaming along another dim or tiles in any order: not planned.
- **D95** (Accepted, the maintainer, 2026-12-23; amends D49 and D51):
  `stream(lengths=...)` takes each sample's full size up front, as in `forward`. Required for
  `output_size` (which streams used to reject) and ragged batches. With it, `result` raises until
  the longest sample has arrived (for every op, so a truncated source is an error rather than a
  silent partial result); input past it is ignored, as in `forward`. *Why:* bins and masks depend on the sizes, and a
  running max cannot drop a position later.
- **D96** (Accepted, the maintainer, 2026-12-23): cmpool does not guard against bugs in torch
  itself. First case: padded, dilated max pools whose windows can hold only padding, for which
  torch's CPU backward writes out of bounds. *Why:* the same body fails without cmpool, and
  rejecting it would also block sizes for which it works.
- **D97** (Accepted, the maintainer, 2026-12-23; supersedes D16, amends D23 and D48): dropout layers
  may be in train mode with `traced=True`. Each call draws one seed from torch's CPU generator; a
  mask element is a hash of seed, layer call, sample, channel and position. No new option.
  Alternatives: turning `traced` on by itself (rejected: its rough edges are opt-in for padded
  bodies too), replaying the RNG (fixes checkpoints, but not halos or winner windows). Functional
  dropout, hooks on active layers and dropout in opaque parts stay rejected. *Why:* the result is
  exactly one thinned network, whatever the tiles, algorithm, ranks or compilation. Design:
  `agent/experiments/dropout-design.md`.
- **D98** (Accepted, the maintainer, 2026-12-23; narrows D96): the checkpointed paths ("tiles" and
  `Reduce`) raise when the body modifies in place a tensor that backward needs. *Why:* autograd
  raises for this, but `torch.utils.checkpoint` hides it from autograd, so gradients were silently
  wrong. It is torch's bug, but silent, and cmpool chose the checkpoint, not the user. The first tile
  of each call compares the version counters of its saved tensors; this needs a private torch
  function to call the checkpoint's own hooks. It raises in forward, so also for calls with grad
  enabled that never run backward; the message says to use `no_grad`.
- **D99** (Accepted, the maintainer, 2026-12-23): bodies that write to a buffer or parameter in `forward` are
  rejected, with `traced=False` too, by a dispatch mode around tracing and analysis that raises before
  the write. Buffers are traced as live nodes, like parameters. *Why:* each tile saw another value
  (silently wrong), the analysis itself changed the module, and values computed from buffers while
  tracing would go stale. Cost: a body that only counts its calls in a buffer is rejected, and Python
  control flow on a buffer's value cannot be traced (as for parameters).
- **D100** (Accepted, the maintainer, 2026-12-24): the operation tests are generated from the analysis' own tables
  (`tests/test_operations.py`), and the random bodies draw from the same templates. *Why:* the old
  random bodies used 17 of the 113 elementwise operations, and every bug found since 0.3.0 was in
  something they never generated. A new table entry without a template fails the test.
- **D101** (Accepted, the maintainer, 2026-12-24): input past a sample's end is always replaced by zeros, also without
  gradients and for bodies without padding. *Why:* fast convolution kernels mix nearby positions, so
  NaN or huge values there changed valid results. Cost on one GPU, ragged batches: 0-2% time for
  bodies of 3 or 8 convs in 1D and 2D, 2% for one 2D or 3D conv, 4-5% for one 1D conv; no memory; nothing if
  all samples have the same size. Training with "tiles" and `Reduce` always paid it.
- **D102** (Accepted, the maintainer, 2026-12-24): tracing and the contract check hold one process-wide lock and run
  with inference mode off. *Why:* `torch.fx` patches `nn.Module.__call__` globally, so two threads
  making pools broke each other and the process.
- **D103** (Accepted, the maintainer, 2026-12-23): bodies whose modules have forward hooks are probed on
  the first input, and again when hooks are added; torch layers with a replaced `forward` are not
  proven valid (`strict=False` still takes them). *Why:* the analysis doesn't look inside torch's
  layers, so both could mix positions silently. Rejecting all hooks would break harmless ones. The
  probe needs input, so it cannot run when the pool is made. Cost: hooks that record activations
  also see the probe's calls on the first input (documented).
- **D104** (Accepted, the maintainer, 2026-12-23): `spectral_norm` in train mode raises, like BatchNorm.
  *Why:* it writes buffers at every call (D99), up to 38% off after a large weight change. Reading
  `layer.weight` once in train mode and then calling `.eval()` trains exactly like torch (tested).
- **D105** (Accepted, the maintainer, 2026-12-23; narrows a documented limit): backward of "tiles" and
  `Reduce` raises if a parameter was replaced or modified since the forward. *Why:* it reruns the
  body, so gradients were silently wrong with `functional_call` or an early optimizer step. Buffers
  are compared by identity only, because DistributedDataParallel rewrites equal values. Under 1% slower.
- **D106** (Accepted, the maintainer, 2026-12-24): what the analysis finds out about a body is stored
  in an attribute of the body (`_cmpool_cache`), not in a global dict with weak keys. *Why:* the traced
  graph refers to a body that is a single layer or `@cmpool.local` module, so the dict kept both alive
  forever. Copies and pickles get an empty dict in its place, so files don't need cmpool to load.
- **D107** (Accepted, the maintainer, 2026-12-24): stricter arguments. `pad_value` must fit the input's
  dtype; `lengths` must be integers (whole floats raise, too); sizes take NumPy ints but not bools.
  An empty batch gives an empty result with zero gradients, as in torch. Integer body output raises
  for max pooling, while `Reduce` still accepts it. The slow-copy warning appears once per body.
- **D108** (Accepted, the maintainer, 2026-12-25): each call checks whether a layer or its `forward`
  was replaced since the analysis, with `traced=False`, too, and analyzes the body again if so. The
  docs still say to make a new pool after changing a body. *Why:* a layer replaced by one that isn't
  allowed was silently wrong. Alternative: dropping the check for `traced=True` as well (rejected:
  errors would become silent). Cost: 22 us per call for 10 layers, 0.5 ms for 300; a replaced
  `forward` of a torch layer always raises, even if it is local. Not noticed: settings, flags, and
  layers inside `@cmpool.local` modules or with `strict=False`.
- **D109** (Accepted, the maintainer, 2026-12-26; supersedes D26): keep supporting a torch version
  for as long as its tests pass, now 2.14 and later, on Python 3.10 and later. The docs list the
  tested combinations, not percentages; CI runs the oldest and the newest torch. *Why:* users who
  need an older torch shouldn't be turned away while the code works. 2.11 was tried as the minimum,
  but GPU tests fail there. Results: `agent/experiments/versions/versions.md`.
- **D110** (Accepted, the maintainer, 2026-12-28; amends D109): the minimum is torch 2.11. A failure
  that plain torch shows as well doesn't rule a version out: the tests work around it and the docs
  list it. *Why:* cmpool wraps torch and doesn't define its behavior. 2.10 stays out, although its
  bug is torch's, too: "windows" always runs into it under autocast, and the body silently doesn't
  train.
- **D111** (Accepted, the maintainer, 2026-12-29; amends D88, D90): `release/publish.sh --update` commits
  the public files of `dev` to `main` without a version, tag or PyPI upload, for changes to the README,
  docs and demos. It refuses if `src/`, `pyproject.toml` or `CITATION.cff` differ. *Why:* the README's
  figure loads from `main`, and a release only for the README isn't wanted. As in blobhoard.
- **D112** (Accepted, the maintainer, 2026-12-29; always on, without a flag): in the traced graph, inputs of operations with infinite derivatives
  (`sqrt`, `log`, division by a feature, ...) are set to a harmless constant past each sample's end,
  and checkpointed tiles read the real input wherever it exists. *Why:* those positions are often 0,
  and an infinite derivative times their zero gradient is NaN, also where plain torch is finite.
  Other bodies get no extra mask; the default `MaxPool` costs the same (no masks without gradients).
  Eager `Reduce` trains 3-7% slower on an L40S (23% for one 1D conv, 21% with such an operation after
  each of 8 convs) with 5-8% more memory (up to 39%); compiled, at most 3% slower. With `traced=False` the body's own `forward` runs, so nothing can be
  masked: still documented. Alternative: filling with real input values (rejected: inner values past
  the end can still be 0, and padded layers need zeros there).
- **D113** (Accepted, 2026-12-29): masks run only where they can matter. Divisions mask only the divisor,
  with 1.0 (0.5 could overflow half precision), and eager tiles that end before every sample does skip
  all masks of the traced graph, also those of padded layers. *Why:* the masks of D112 made `Reduce` up to
  23% slower; now most padded bodies train faster than before D112 (up to 24%). Compiled bodies keep the
  masks, as skipping them compiles two graphs. The check for in-place writes now looks at the first tile
  with masks and the first without, as masks copy what a later operation may overwrite.
- **D114** (Accepted, 2026-12-29): in tiles that run masks, the masks of operations with infinite
  derivatives also cover the positions that read before the slice's start, which gave NaN in tiles past a
  sample's end. The traced graph takes the slices' starts for it. Not in tiles without masks: documented.
- **D115** (Accepted, 2026-12-29): the analysis evaluates constants made from the number of channels, e.g.
  `torch.arange(h.shape[1])`, at a stand-in number (480, or a size of the body's parameters) and checks
  their shapes like other constants'. What cannot be evaluated at any of these is rejected.
- **D116** (Accepted, 2026-12-29): the masks of operations with infinite derivatives cover both edges of
  every tile, not only of tiles past a sample's end (replaces the last sentence of D114). Eager tiles
  overwrite these values in place instead of copying the feature map, which made it free: no slower than
  D114 on any body, up to 10% faster. *Why:* the maintainer wants it fixed for everybody, but not at the expense
  of common cases. Values whose memory others need (crops, opaque modules) are copied. Alternative: an
  option for masks in every tile (not needed).
