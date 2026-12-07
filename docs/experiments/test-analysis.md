# Test analysis (release step 2)

Goal: a safety net before the refactors (step 3). Find code no test runs, code whose breakage no
test notices, and edge cases no test draws; fill the holes in chunks.

## Method and results

**Coverage** (`pytest-cov`, branches, CPU + GPU suite without slow): 91% overall. `functional.py`,
`streaming.py`, `validation.py` 99%, `_geometry.py` 96%, `_reference.py` 93%: the misses are
argument-validation errors. `analysis.py` 84%: besides rejection messages, whole allowlisted
handlers never run (listed under gaps). An allowlisted handler that no test runs is the risky kind
of miss: a wrong geometry there is accepted silently.

**Mutation** (mutmut 3.10 on `functional.py`, `reductions.py`, `streaming.py`, `_geometry.py`;
CPU tests without compile, DDP and train-mode tests, which mutmut's wrappers break): 2370 mutants,
1759 killed, 297 timed out (counted as caught), 314 survived. Triage of the survivors:

- Equivalent or out of reach of a CPU run (most): `device=None` (CPU only), `strict=` dropped on
  equal-length zips, `dim=` dropped where it is the last dim anyway, `stable=False` where CPU
  sorts are stable at test sizes, compile options and `compiling` flags (compile tests excluded),
  prefetch skipped (same result), error-message text.
- Redundant code (candidates for step 3): `_merge_bins` fills non-members with `-inf` before
  `_first_max`, which masks them again; `tile_partial` zeroes invalid positions for attention
  before masking their scores (it does guard against non-finite junk outputs, keep it).
- Dead code (step 3): `_pool`'s `return_indices` check; torch dispatches functional max pools
  with `return_indices=True` to `max_poolNd_with_indices`, which is rejected as not allowlisted.
- Real, minor: no test checks `x.dim()` against `geometry.ndim`, `reduce` with a contradicting
  `geometry`, `AttentionPool(1)`, or that partials leave autocast on CPU (GPU tests do).
- Real, fixed: the core merges had no special-value tests; see below.

**Special values** (probes over every op, 1D/2D, tile sizes 1-3 and whole, ragged; CPU, GPU,
host input): two bugs, both fixed with regression tests (commit 995aeb8):

- Grid bins lost NaN across tiles (final merge used `>` only). Global and top-k were right.
- NaN/inf junk past a sample's end gave NaN gradients (values right): reductions with any body,
  max pool with padded bodies. Input past a sample's end now reads as `pad_value` (0) whenever
  gradients flow.

Everything else matched the reference: all `-inf`, all `+inf`, mixed `+-inf`, `-inf` except the
last position, all NaN, NaN anywhere, huge (1e300), all-equal and 0/1 ties, for max, top-k, grid,
sum, mean, logsumexp, attention and streams.

## Matrix

Equivalence with the reference (values, indices, gradients). `H` = hypothesis test, `P` =
parametrized or constructed test, `-` = gap, `n/a` = not applicable. Test files: `fn` =
test_functional, `red` = test_reductions, `pad` = test_padded, `str` = test_streaming.

| Axis | max | top-k | grid | sum | mean | lse | attention | streams |
|---|---|---|---|---|---|---|---|---|
| 1D, ragged, tiles 1..80 | H fn | H fn | H fn | H red | H red | H red | H red | H str (all 6) |
| 2D, ragged per dim | H fn | H fn | H fn | H red | H red | H red | H red | n/a |
| 3D, ragged per dim | H fn | H fn | H fn | H red | H red | H red | H red | n/a |
| batch of 1 | H 1D | H 1D | H 1D | H 1D | H 1D | H 1D | H 1D | H |
| pad_value (short samples) | P 1D, 2D | - | - | P 1D | P 1D | P 1D | P 1D | P |
| traced (padded body) 1D/2D | H pad | H pad | H pad | - | H pad | - | H pad | H max/top3/mean |
| traced 3D | - | - | - | - | - | - | - | n/a |
| ties | P 1D, 2D | P 2D | P 2D | n/a | n/a | n/a | n/a | P |
| NaN / +-inf values | P 1D, 2D | P | P | - | - | - | - | - |
| NaN/inf past ends | H pad | H pad | H pad | P red, H pad | H pad | P red | P red, H pad | n/a |
| host input (memmap/pinned) | P CPU, GPU | P GPU 2D | - | - | P memmap | P GPU | P GPU | P |
| autocast | P CPU, GPU | - | P | - | - | - | P | P top3, attention |
| compile (bounded graphs) | P | P traced | P | - | - | - | P | P |
| constant memory (GPU) | P | - | P | - | - | - | P | P |

Edge cases from the plan, as drawn by the hypothesis strategies: sample of exactly `min_size`,
one output, `k` equal to the valid count, grid finer than the outputs, stride larger than the
receptive field, short in one dim only, tiles holding no valid output for some sample: all drawn
(lengths range over `[R, N]` per dim, `k` up to the fewest valid outputs, grids up to 6, strides
up to 3 with kernels from 1). Batch of 1 is drawn in 1D only.

## Gaps, by priority

1. Done: `analysis.py` 84% -> 98% (four new accepted bodies, 23 rejection cases; every valid
   body is now also pooled in tiles against the reference). Found on the way: the rejection test
   matched its regex against the whole message, which quotes the body's source line, i.e. the
   parametrize line holding the regex itself, so one-line lambda cases could not fail; it now
   ignores the quoted line (all cases still hold). Was: handlers accepted but never run:
   `_movedim`, `_unsqueeze`, `_flatten`,
   `_unbind`, `_getattr`, `_size`, `_dim`, functional `linear`, `layer_norm`, `embedding`,
   `_constant`, and branches of `_cat`, `_permute`, `_getitem`, `_reduce`, `_pool`. Each needs a
   body that uses it, accepted with the right geometry and matching the reference, or rejected.
2. Special values in reductions (`+-inf`, NaN as values; logsumexp of an all-`-inf` tile or
   sample) and in streams: probes pass, no test pins it. Add to a shared special-value test.
3. Traced reductions `sum` and `logsumexp` (cheap: widen the `sampled_from` in `pad`); traced 3D
   (one constructed test).
4. `pad_value` with top-k and grid, and in 2D for reductions (one parametrized test each).
5. Minor: input-ndim check, `reduce` with a contradicting geometry, `AttentionPool(1)`, CPU check
   that partials run outside autocast.

Not planned: host input, autocast, compile and memory for every op. Those paths are shared by
all ops (`_run_tile`, `_body_runner`, `tile_partial`), and one or two ops per path exercise them.
