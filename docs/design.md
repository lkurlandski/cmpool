# Design spec

Status: draft. Everything here is open to revision; record changes in `decisions.md`.

## 1. Problem

A conv feature extractor followed by global max pooling needs O(T) activation memory for an input of
size T (length in 1D, HxW in 2D, ...), because autograd keeps every activation. But the gradient of
a max is non-zero only at the winning position, and a conv output at one position depends only on a
bounded input window. So we only need activations for the winners' windows, and those cost O(C_out *
k * R), independent of T.

## 2. Terminology

- **Body**: an `nn.Module` (D20) mapping `(B, C_in, *S_in) -> (B, C_out, *S_out)` that satisfies the
  body contract (see `body-validation.md`). Input is always channels-first `(B, C, *spatial)` (D18).
  Token inputs use `(B, 1, N)` integer tensors, and the body itself squeezes, embeds and transposes.
  The embedding must stay inside the body, or its O(T*E) output would need grad.
- **Geometry**: per spatial dim, receptive field `R`, total stride `S`, padding `(PL, PR)` and
  `min_size` (D59). Output position `p` reads input window `[S*p - PL, S*p - PL + R)`, clipped to
  the sample, and `num_outputs = floor((N + PL + PR - R + S) / S)` for `N >= min_size`. Unpadded
  bodies have `PL = PR = 0` and `min_size = R`: window `[S*p, S*p + R)`, `floor((N - R) / S) + 1`
  outputs. Every input slice for `n` consecutive outputs has length `S*(n - 1) + R` plus, when
  padded, the slack that puts its start on the stride grid (`_geometry.input_extent`; valid even
  when `R < S`).
- **Tile**: a block of *output* positions processed together, plus the input slice (with halo)
  needed to compute them. `tile_size` (D27) is given in input elements per spatial dim and rounded
  down to whole output positions. The default (D72) is a tile of 2^20 input elements per sample
  in 1D, 2048^2 in 2D and 384^3 in 3D, with each side at least 4 halos (`4 * (R - S)`) and one
  output's slice. For a padded body, a tile's slice starts on the stride grid (clipped at 0) and
  the body's outputs next to the slice's artificial edges are cropped off (the exactness rule,
  `docs/experiments/m9-padded-bodies.md`).
- **Winner**: `(b, c, position)` selected by the pooling op.
- **Reference semantics**: the result of running the body + pooling naively, **per sample,
  unbatched**, on each sample's true (unpadded) extent. All equivalence tests compare against this.

## 3. Algorithm: constant-memory max pooling

Max pooling has two algorithms (D77), chosen by `algorithm=`: the **window recompute** below,
and **tile checkpointing**, the dense reductions' algorithm (section 5) with a tile's top-k or
grid-bin winners as its partial. `"auto"` (default) takes the window recompute when the winner
windows hold no more input than one tile (`C_out * K * prod(R) <= prod(tile input)`; `C_out`
from one cached eager run of the body on its smallest input), else tile checkpointing; without
grad, always tile checkpointing, which is then the search pass alone. Either way peak memory is
about one tile's activations.

**Tile checkpointing for max.** Each tile runs under non-reentrant checkpointing and returns its
candidates: values and global flat positions, `(B, C_out, K')` each, picked as in the search
(below), each value taken by index so its gradient reaches one position. The merges across tiles
run without grad on detached values, carrying each candidate's index into the list of all
candidates; at the end the winners' values are gathered from that list with grad. Autograd so
keeps only `B * C_out * K'` values per tile (as the dense reductions keep partials), not a
merge graph per tile. The values are those of the tile kernels, so they equal the search's
exactly; versus the window recompute they differ by float noise. Backward runs each tile again
and picks its candidates again; a non-deterministic kernel can move a near-tie there, sending
the gradient to a position whose value differs from the returned one by float noise (accepted,
`limits.md`). Rejected alternative: a no-grad search, then checkpointed reruns of just the tiles
holding winners (exact positions, but a third algorithm and one more forward).

**Window recompute.** Given body `f`, input `x: (B, C_in, *N)` (any device), optional `lengths`:

1. **Geometry**: inferred by static analysis or supplied explicitly.
2. **Search pass** (`torch.no_grad()`): iterate tiles over the output grid. For each tile: slice the
   input it needs (see section 2), move it to the compute device, run `f`, then update the running
   `(values, indices)` per `(b, c)` (or per `(b, c, k)` / per bin, see section 4). Invalid
   positions (past a sample's end, or outside a bin) rank below every valid one, even a valid
   `-inf`. A NaN beats every number, as in `torch.max`. Ties (NaNs included): **earliest position
   wins** (strict `>` when merging, in raster order). A compiled body gets the last tile per dim
   padded to the full tile shape and masked, so it only ever sees one tile shape (no recompiles);
   an eager body gets the last tile cut to the outputs it holds, which saves up to a tile of work
   per dim (D53).
3. **Gather**: collect the input windows for all winners. Shape: `(U, C_in, *R)`. By default `U =
   B*C_out*k` (`k = prod(G)` for a grid), a fixed size, so compile sees static shapes.
   Deduplicating by `(b, position)` (channels often share winners) gives a smaller,
   data-dependent `U`. It is an optimization to
   benchmark, not part of the contract (D31, Proposed).
4. **Recompute** (grad enabled): run `f` on the gathered windows, where each produces exactly one
   output position (padded bodies: a few, of which the winner's is picked), and select channel `c`
   for each winner. Scatter into the output tensor. These
   values carry gradients to body parameters (and to `x`, if it requires grad).
5. **Debug check** (optional flag): assert recompute values ~= search values.

Notes:
- Both passes must run under the same autocast state and module train/eval state. Tile vs window
  shapes can pick different cuDNN algorithms, so the values can differ by float noise; the returned
  value is always the recompute value, which is consistent with its gradient.
- Memory on device: `O(one tile's activations) + O(U x the body's activations on one R-window)`. The
  second term includes every intermediate layer kept for backward, not just the `U * C_in * prod(R)`
  gathered input. Both terms are independent of T. The full input may stay on host (CPU / pinned /
  memory-mapped). When R >> S (deep 2D bodies), winner windows overlap heavily, so recomputing each
  one separately repeats work. Merging overlapping windows is a post-benchmark optimization (M8b).
- Host input: tiles and winner windows are cut from `x` on the host, staged in pinned memory
  (torch's caching host allocator) when they are not already pinned and contiguous, and copied
  asynchronously. Where no autograd history is recorded (the search pass, and dense reductions
  under `no_grad`), the next tile is copied on a side CUDA stream while the body runs on the
  current one, so device memory holds two tile inputs. Dense reductions with grad do not
  prefetch: the checkpoint would keep every prefetched input.
- All position arithmetic and indices are int64.

### Variable lengths

`lengths`: `(B,)` for 1D or `(B, ndim)` for N-d. Output position `p` is valid iff the body run on
the sample alone has it: for an unpadded body, iff its window lies fully inside the sample's valid
extent; for a padded body, `p < floor((L + A) / S)`, where the traced graph's masks make each
padded op pad at the sample's own end (D60). A sample with no valid output position (shorter than
`min_size`) raises an error, unless the user passes `pad_value=`, which pads it to `min_size` with
that value (D21). Top-k raises when a sample has fewer than
`k` valid positions, matching `torch.topk`. Input past a sample's end is junk the result never
depends on, not even its gradients when the junk is NaN or inf: the body reads it as `pad_value`
(0 without one), since `0 * inf` in the backward of a layer that reads it would give NaN.

## 4. Pooling variants

- **Global max (`k=None`)**, output `(B, C_out)`: The paper's case. M1.
- **Top-k max** (`k=int`), output `(B, C_out, k)` even for `k=1`, sorted descending: Merge running
  top-k with tile top-k. `torch.topk` does not guarantee earliest-wins on ties, so each tile is
  sorted stably (local raster order agrees with global raster order within a tile) and the merge
  breaks ties by position explicitly (D46).
- **Adaptive max grid** (`output_size=G`, an int or one per dim), output `(B, C_out, *G)`,
  indices `(B, C_out, *G, ndim)` (D51): Bins follow PyTorch's adaptive pooling, per dim
  `start=floor(i*n/G)`, `end=ceil((i+1)*n/G)` over the sample's `n` valid output positions, so
  each sample gets its own bins. Neighboring bins overlap when `G` does not divide `n`, and a grid
  finer than the outputs repeats positions, both as in torch. Tiles straddle bins: the search
  reduces each tile per bin one dim at a time (bins are boxes; `max` keeps the first maximum along
  each dim, which gives earliest-raster ties), then merges elementwise with the running winners,
  comparing positions on ties. The first step holds `G_last` masked copies of the tile's body
  output, a small term next to the tile's activations. The recompute is top-k's with `k =
  prod(G)`. Streams reject a grid, since bins depend on the total length.
- **Dense reductions**, output `(B, C_out)`: mean, sum, logsumexp, attention pooling with a learned
  query. See section 5.

Top-k combined with adaptive grids is out of scope for now (passing both raises).

## 5. Dense reductions (chunked recompute)

Gradients aren't sparse, so the winner trick doesn't apply. These reductions are associative,
though, so each tile can be reduced to a small partial and the partials combined (D19):

- **Per tile**: a function that slices the *host* input, moves the slice to the device, runs the
  body, masks, and returns the tile's partial statistics `(B, C_out, ...)`. This runs under
  non-reentrant `torch.utils.checkpoint`, so autograd keeps only the function's inputs (the host
  tensor, already in memory) and its small outputs. Tile activations are recomputed during backward,
  one tile at a time.
- **Combine** with ordinary autograd. Sum/mean: sum the partial sums and divide by the number of
  valid positions (known from the lengths). Logsumexp: logsumexp over the per-tile logsumexps.
  Attention pooling: combine per-tile `(max, sumexp, weighted sum)` like an online softmax
  (flash-attention style). The max only keeps `exp` in range, so it is detached; a tile with no
  valid position for a sample gets the lowest finite max, so its weights are 0, not NaN.
- **Precision**: partials and the combine run outside autocast in at least float32, so the output
  is float32 (float64 for a float64 body). Summing millions of positions in bf16 loses too much.
- **Attention pooling** (`cmpool.AttentionPool(C)`): one learned query `q` of size C; position
  `p` scores `q . h_p`, and the output is the softmax-weighted sum of `h_p` over the sample's valid
  positions. `q` starts at zero, so the pool starts as mean pooling (D47).

There's no custom `autograd.Function`, so AMP, DDP and compile work as for any checkpointed model.
The checkpoints don't replay the RNG state (D48), since bodies hold no randomness; dropout could be
supported here later by turning that back on. Cost: about 2x forward
compute. Memory: one tile's activations plus `O(num_tiles * B * C_out)` partials. That's
near-constant, not strictly constant, but the partials are negligible next to one tile's
activations. This supersedes the custom-Function design (D17).

## 6. Public API

The public names are those in `cmpool.__all__` plus `cmpool.functional`; every other module is
private (D64).

```python
import cmpool

# Functional core
values = cmpool.functional.max_pool(
    body,                        # nn.Module
    x,                           # (B, C_in, *N), any device
    *,
    geometry=None,               # cmpool.Geometry; inferred by static analysis if None
    strict=True,                 # False: allow ops static analysis can't follow; probes check
    traced=False,                # run the traced graph; required for padded bodies (D62)
    k=None,                      # None: global max; int: top-k (adds a k axis)
    output_size=None,            # adaptive grid; None -> global
    lengths=None,                # (B,) or (B, ndim)
    pad_value=None,              # pad too-short samples to min_size; None -> error
    tile_size=None,              # input elements per dim (rounded down); None -> heuristic
    compile_options=None,        # None: follow caller's compile; dict: always; False: never
    algorithm="auto",            # "windows" | "tiles" | "auto" (section 3, D77)
    return_indices=False,
)  # -> Tensor, or (Tensor, Tensor) if return_indices

values = cmpool.functional.reduce(  # dense reductions, (B, C_out) float32 (float64 body: float64)
    body, x, *,
    op="mean",                   # "sum" | "mean" | "logsumexp" | cmpool.AttentionPool(C_out)
    geometry=None, strict=True, traced=False, lengths=None, pad_value=None, tile_size=None,
    compile_options=None,        # all as for max_pool
)

# Modules
pool = cmpool.MaxPool(body, k=None, output_size=None, tile_size=..., strict=True, traced=False,
                      geometry=None, compile_options=None, algorithm="auto")
values, idx = pool(x, lengths=lengths, return_indices=True)
pool.geometry          # cmpool.Geometry
pool.check(x)          # run empirical probes on input x now (body-validation.md)

@cmpool.local(receptive_field=(7,), stride=(2,))   # declare an opaque block
class Block(nn.Module): ...

red = cmpool.Reduce(body, op="logsumexp" | "mean" | "sum" | cmpool.AttentionPool(C_out),
                    tile_size=..., strict=True, traced=False, geometry=None, pad_value=None,
                    compile_options=None)
values = red(x, lengths=lengths)   # (B, C_out); red.check(x) as for MaxPool

# Geometry (framework-free)
g = cmpool.Geometry(receptive_field=(512,), stride=(512,))
g.num_outputs(input_size)          # tuple[int, ...]
g.input_window(output_index)       # tuple[slice, ...]
g = cmpool.Geometry.conv(7, stride=2)            # one conv or pooling layer
g = cmpool.Geometry.chain([g1, g2])               # layers in order

# Verification
report = cmpool.verify(pool, x, lengths=None, atol=..., rtol=...)   # pool: MaxPool or Reduce
report.ok, report.max_value_err, report.index_mismatches, report.max_grad_err

# Streaming inference (1D, inference only)
stream = pool.stream()             # a cmpool.Stream; pool: MaxPool or Reduce
for chunk in source:               # chunk: (B, C_in, t), arbitrary t, any device
    stream.update(chunk)
values, idx = stream.result(return_indices=True)   # as pool(x); idx are global positions
```

The compute device is that of the body's first parameter or buffer, else that of `x` (D65).

**Indices** are int64 positions in output space, shape `(B, C_out[, k | *G], ndim)`. The `ndim`
axis is never squeezed, so 1D has a trailing axis of size 1 (D22). Use `geometry.input_window` to
map them to input ranges.

## 7. Streaming inference

A stateful object for inputs that arrive incrementally (generator, socket, file read in pieces),
created by `MaxPool.stream()` or `Reduce.stream()` (`cmpool.Stream`, D49). It runs under
`no_grad` only and supports 1D only (streams are inherently 1D). A `MaxPool` with `output_size`
cannot stream: its bins depend on the total length (D51).

- `update(chunk)` copies the chunk into a device buffer of one full tile (blocking copies, so the
  caller may reuse a pinned chunk buffer). Each time the buffer is full the body runs on it, the
  outputs fold into a running state (top-k winners via the same merge as the search pass, or a
  reduction partial via `reductions.merge`), and the input the next tile shares with it (`R - S`
  elements of halo, unpadded) moves to the front. Tile starts follow `_geometry.input_slice`, as in
  the pool. With `S > R` the next tile starts past the received input and the gap is skipped.
  The body sees one input shape, so a compiled body compiles once.
- `result(return_indices=False)` runs the last, partial tile (padded, outputs past the end
  masked; several tiles when a padded body pads its end by more than its stride) on a copy of the
  state, so it can be called mid-stream and the stream continues.
  Max-pool values come from the search outputs; there is no recompute, since the input is gone.
- All samples in a stream have the same length (no `lengths`); stream ragged inputs one per
  stream. `pad_value` pads a stream shorter than `min_size` as in the pool.
- Device memory is one tile plus the state, whatever the stream length (GPU test).
- `update` and `result` behave like the pool's forward under compile and autocast: dynamo skips
  them (graph break), `compile_options` applies to the body as in the pool (None compiles it only
  when the caller is compiled), and the body runs under the ambient autocast. The stream works
  with `torch.inference_mode` on or off for any of its calls (the tile buffer is never an
  inference tensor). Tests cover each of these.
- Agrees with the pool's forward on the concatenated input for any chunking: indices exactly,
  values up to rounding (property test over bodies, ops, tile sizes and chunkings).

## 8. Multi-GPU

- **Data parallel (DDP)**: must just work with the pool inside a DDP-wrapped model. The search pass
  produces no grads, and only the recompute (or the checkpointed dense-reduction tiles) touches
  parameter grads. Test early.
- **Tile parallel** (one huge sample across devices): split the search pass's tiles across devices
  or ranks, each with a parameter replica. All-gather the small `(values, indices)` per rank, merge,
  then recompute on one device. The API is still open: maybe `devices=[...]` within a process, plus
  a `process_group=` variant.

## 9. Testing strategy

- **Equivalence**: property-based (`hypothesis`) over random valid bodies, geometries, lengths and
  tile sizes. Compare values, indices and gradients against the reference semantics. Run in double
  precision on CPU.
- **Tiling invariance**: results are identical across tile sizes, including tiles smaller than the
  receptive field and tiles that don't divide N.
- **Ties and special values**: constructed inputs with ties check the earliest-wins rule; inputs
  with NaN, +-inf (as values, and as junk past a sample's end) check values, indices and gradients.
- **Constant memory** (GPU): the ratio of `torch.cuda.max_memory_allocated` at input sizes T and 8T
  stays below ~1.1 with input kept on the host.
- **Streaming**: matches the non-streaming result for random chunkings.
- **DDP**: 2-process CPU (gloo) test that gradients match single-process.
- **compile** (from M1, D25): a model containing the pool runs under `torch.compile` and matches
  eager; inputs of different lengths don't trigger a recompile each time (bounded recompile count).

## 10. torch.compile and autocast integration

Critical requirements (D25, D41). Settled by the M0 experiment (`docs/experiments/m0-compile.md`,
D42):

- Search and recompute run as ordinary eager code behind `torch.compiler.disable`. The caller's
  compiled graph breaks at the pool. Tracing the loop makes dynamo unroll it and recompile per
  input length; `while_loop` needs the whole input on device.
- A compiled body always sees one tile shape (every tile padded to full size, even for inputs
  smaller than one tile; eager bodies get a cut last tile instead, D53) and one recompute shape
  (`U = B*C_out*k`): two graphs per batch size, no recompiles across input sizes. Users keep
  batch sizes fixed and run a ragged last batch uncompiled (e.g.
  `torch.compiler.set_stance("force_eager")`) (D43).
- The body runs through a small function `_call(body, x)`. Each body gets its own copy of it (a
  fresh code object) per options set, so each body has its own dynamo `recompile_limit` budget
  instead of all pools sharing one. Copies live in a weak map keyed by the body; nothing is
  stored on the module (clean state_dict, deepcopy-safe) (D43).
- `compile_options` (on `max_pool`, `reduce` and the modules): `None` (default) compiles the body with
  default options when the caller is being compiled. The traced part of `forward` evaluates
  `torch.compiler.is_compiling()` (constant `True` under dynamo, `False` in eager) and passes it
  into the disabled region. A dict always compiles with those options (use it for non-default
  `mode` / `backend`, or when the pool is nested somewhere dynamo does not trace, such as a
  checkpointed region). `False` never compiles.
- Autocast and other ambient state (grad mode, train/eval) are inherited for free because the pool
  runs as ordinary eager code under the caller's context; both passes see the same state.
- Not supported: `fullgraph=True` across the pool; CUDA graphs (`mode="reduce-overhead"`) are
  split at the pool.
- Do not wrap the pool in activation checkpointing: the pool already stores only the winners'
  windows, and checkpointing re-runs the search in backward (correct, but twice the cost).
  `reduce` checkpoints each tile itself.
- Dense reductions: the body has one graph (the tile shape). Its backward recompute must run the
  same compiled graph as the forward; a body whose dynamo guards change in between (e.g. it
  mutates Python state) makes the checkpoint raise a metadata mismatch (D48).

## 11. Open questions

1. Tile-parallel API shape (if that idea is picked, D63).
2. ~~Exact support for internally padded bodies (D28).~~ Built in M9 (D59-D62, `traced=True`).
3. Dropout in max-pool bodies: rejected for now (D16); revisit if a sound approach turns up.
4. ~~Whether to keep winner deduplication.~~ No, for now (D58).
