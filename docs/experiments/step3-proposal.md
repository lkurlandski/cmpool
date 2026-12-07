# Release step 3: organization, simplification, API audit (proposal)

Written 2026-12-07, for the maintainer's review before any code changes. Items marked **API**
change what users see; the others are internal. Each item gives one recommendation.

## Where we are

| Module | Lines | Holds |
|---|---|---|
| `_geometry.py` | 455 | `Geometry`, `Tile`, `TilePlan` (torch-free) |
| `_reference.py` | 230 | naive reference (test oracle, `verify`), `normalize_lengths` |
| `analysis.py` | 1558 | `@local`, fx analysis, allowlist, interpreter, masked traced graph |
| `functional.py` | 1083 | `max_pool`, `reduce`, shared setup/tiling/transfer, merges, recompute |
| `modules.py` | 272 | `MaxPool`, `Reduce` |
| `reductions.py` | 154 | `AttentionPool`, per-tile partial / merge / finish |
| `streaming.py` | 288 | `Stream` |
| `validation.py` | 299 | probes, `verify`, `VerifyReport` |

Coupling problems:

- `streaming.py` imports five private functions from `functional.py` (`_prepare`,
  `_body_runner`, `_run_body`, `_tile_size`, `_merge_topk`). The shared machinery has no home of
  its own; `functional.py` is half "the two ops" and half "the runtime every op uses".
- Production code imports `normalize_lengths` from `_reference.py`, the test oracle.
- Every implementation module is a public import path (`cmpool.analysis.analyze`,
  `cmpool.validation.probe`, `cmpool.streaming.Stream(...)`), so any later move breaks users,
  and there are two paths to several names (`cmpool.local` and `cmpool.analysis.local`).

## 1. Layout

1. Move the shared runtime out of `functional.py` into `_tiling.py` (the `tiling.py` CLAUDE.md
   already plans): argument setup (`_prepare`, `_Fill`, `normalize_lengths`), tile planning
   and the default tile size, running a tile (`_run_tile`, `_beyond`, padding/fill), host to
   device transfer (`_prefetch`, `_to_device`), and the body runner with its compile cache.
   Names lose their leading underscore inside it (the module itself is private), so
   `streaming.py` and `functional.py` import ordinary names. `functional.py` keeps `max_pool`
   (search, merges, recompute) and `reduce`: about 650 lines. `streaming.py` imports the top-k
   merge from `functional.py` as `merge_topk`.
2. **API.** Make every implementation module private: `_analysis`, `_modules`, `_reductions`,
   `_streaming`, `_validation` (plus the existing `_geometry`, `_reference`, new `_tiling`).
   Public surface = the top-level names plus `cmpool.functional`:
   `MaxPool`, `Reduce`, `AttentionPool`, `Geometry`, `local`, `verify`, `VerifyReport`,
   `Stream` (new top-level name, for type hints; made by `pool.stream()`), `functional`.
   One import path per name; everything else can move freely after release. Tests keep
   importing internals (`cmpool._analysis.analyze`), which is fine for tests.
3. Leave `analysis.py` whole. It is large but one concept (prove a body valid, and build the
   graph that runs it); splitting the masked-graph part (~180 lines) out would split code that
   changes together.

## 2. Public API

4. **API.** Trim `Geometry`'s public methods to what users need to state or read a geometry:
   the constructor and its fields, `ndim`, `padded`, `conv` and `chain` (compute a geometry by
   hand for `strict=False`), `num_outputs`, `input_window` (map indices to input). Make private:
   `identity`, `crop`, `then`, `merge` (analysis internals; `chain` covers composition) and
   `input_range`, `input_slice`, `input_extent`, `outputs_per_tile` (tiling internals). Today
   all of these are public API with no user-facing purpose.
5. **API.** Drop `device=` from `functional.max_pool` / `functional.reduce`. The modules and
   `Stream` already follow one rule, "the body's parameter device, else the input's"; only the
   functionals add an override, and no test exercises it. To keep parameter-free bodies on the
   GPU with host input, widen the rule to "the device of the body's first parameter or buffer,
   else the input's" (`body.to("cuda")` then moves it), applied in one place (`_tiling`).
6. Leave the rest of the signatures as they are. Checked for consistency across `MaxPool`,
   `Reduce`, the functionals and `Stream`: option names and defaults agree (`geometry`,
   `strict`, `traced`, `pad_value`, `tile_size`, `compile_options`); per-call data (`lengths`,
   `return_indices`) is a forward argument and per-pool settings are constructor arguments, as
   in torch; `k` and `output_size` follow torch's names. `Stream`'s constructor becomes
   internal by item 2 (documented as "use `pool.stream()`"); its `per_tile` and `tile_extent`
   attributes get a leading underscore.

## 3. Simplifications (internal)

7. `_merge_bins`: drop the `torch.where(member, ..., -inf)` copy; `_first_max` already masks
   non-members and its `masked_fill` broadcasts (checked). One fewer `G_last` copy of each tile
   output.
8. `analysis._pool`: remove the dead `return_indices` check (torch dispatches those calls to
   `max_poolNd_with_indices`, which the allowlist rejects); keep the module-level one.
9. `Stream._fold` calls `_prepare` on every tile only to get the traced graph (and refresh
   it). Resolve the target once per `update` / `result` call, as the pool does once per
   forward.
10. `functional.max_pool` restates its 13 options in three overloads, the implementation and a
    private `_max_pool` (five copies). Keep the overloads (typed return) but call the private
    function with keywords, so a new option is added in fewer places without positional
    mistakes. Same for `reduce`.
11. Tests: test files follow the renamed modules; no test logic changes in the layout chunks.

## Considered, not recommended

- A base class shared by `MaxPool` and `Reduce`: the duplicated code is a few attributes and
  two three-line methods; style.md prefers no hierarchies.
- Making `traced` automatic when a body pads: D62 chose an explicit flag on purpose.
- Renaming `Reduce` / `functional.reduce` (shadows `functools.reduce` on `from ... import`):
  minor; users can import the module instead.
- Accepting `compile_options=True` as `{}`: a second spelling of the same thing.

## Chunks, if approved

a. Private modules + top-level `Stream` (item 2), docs updated (design.md section 6,
   body-validation.md), new decision entry.
b. `_tiling.py` (item 1) and items 9, 10.
c. `Geometry` surface (item 4) and `device` (item 5), with a decision entry.
d. Items 7, 8; benchmark item 7 on 2D grids (expected: faster or equal).

Each chunk ends with `scripts/check.sh --all` passing; a and b move code without changing
behavior, so the existing suite is the safety net.
