# M9 design note: padded bodies

Status: accepted (D59-D62). Chunk 1 (geometry) is built; see `agent/status.md`.

## Goal

Accept bodies whose convs and pools pad (`padding=1`, `padding="same"`, ResNet-style blocks with
strided padded convs and a 1x1 strided skip, `ceil_mode` pools) and return exactly what the
reference returns: the body run per sample, unbatched, on the sample's true extent (D14), so the
body pads at each sample's real edges. Tiles, recompute windows and streams must not change the
result.

## Why it is hard

A padded layer pads at the edges of whatever it is given. On a tile it pads at the tile's edges,
which are not real edges, so outputs near them are wrong (D13). That part is easy: give each tile
enough extra input and drop the outputs near its edges. The real difficulty is the end of each
sample. The reference pads every padded layer at that sample's own end, but a batched tile holds
all samples in one shape, and data past `lengths[b]` is just more data to the body. Zeroing the
input past the end is not enough: after a conv with a bias and an activation, the intermediate
values past the end are not zero, while the reference pads each layer with zeros.

## Principles

- **P1, scope: locality.** An output may depend on a bounded input window and on where that window
  meets the sample's edges, and on nothing else. Padding that breaks this is out of scope:
  circular padding (the first outputs read the last inputs) and padding whose amount depends on
  the input's total size (TensorFlow "SAME", e.g. timm's `tf_*` ports: the output grid shifts with
  the sample's length). Everything else is in scope; whether it is built is a demand question.
- **P2, mechanism: cmpool must see every padded op.** Each padded op needs a correction in front of
  it at each sample's end (masks, below), so padded bodies run as the graph static analysis traced.
  Opaque parts (`strict=False` bodies, `@cmpool.local` modules) may not pad.

## Proposal

### Explicit opt-in: `traced=True` (D62)

`traced=True` on `MaxPool`, `Reduce` and the functionals (streams inherit it from their pool) runs
the body as its traced graph instead of `forward`. The name says what changes: how the body is run.
Padded bodies require it; a padded layer without it is rejected, and the message says in one line
why (padded layers need the traced graph to handle each sample's end) and names the flag. Any
other analyzable body may use it too: with no padded ops there are no masks, and the graph equals
the body under the same checks. It is not the default path, and the docs say to use it only when
required. Future features that need the graph use the same flag. With it:

- the body must pass static analysis (`strict=False` raises);
- the pool runs the traced graph (with masks, if padded), not `forward`, and adds checks:
  - at construction: trace in train and in eval mode, and raise if the graphs differ (a branch on
    `self.training` would be frozen); raise if tracing wrote module attributes (counters, caches
    of activations would not be updated later);
  - on every forward: raise if the body module or the global module hooks hold forward hooks (they
    would not run); re-analyze if a submodule, parameter or buffer the graph uses was replaced
    (`convert_sync_batchnorm`, adapters, fusion) or `forward` was reassigned.
- Not detectable, documented: a Python setting the body branches on, changed after construction
  (the old branch keeps running), and `print`/logging in `forward` (runs only at tracing).
  `verify` runs the real `forward` as its reference, so it catches the first case on the inputs it
  is given.

Why explicit: this is the `torch.jit.trace` contract (a snapshot), which is stricter than
`torch.compile`'s (guards, recompiles and replayed side effects keep Python semantics). Checked on
torch 2.15 with a toy body: the traced graph keeps the old branch for a toggled flag, a train/eval
branch, a replaced submodule, and ignores a hook on the body module; `torch.compile` handles all
of them. Users should opt into the stricter contract knowingly. Without the flag, bodies run
`forward` exactly as today.

### Geometry (D59)

`Geometry` gains a padding per dim, `(left, right)` in input elements, composed through the layers
like the receptive field. For a chain of layers `(k, s, pl, pr)` with cumulative stride `S_prev`:

```
R  += (k - 1) * S_prev
PL += pl * S_prev
A  += (pl + pr - k + s) * S_prev       # A = PL + PR - R + S
S  *= s
```

Then output `j` reads input `[S*j - PL, S*j - PL + R)`, clipped to the sample, and a sample of
length `L` has `floor((L + A) / S)` outputs (nested floors compose exactly). A `ceil_mode` pool is
the same form with `a = min(p - 1, 2p - k + s - 1) + s` in place of `2p - k + s` (torch drops a
last window that starts in the right padding; checked against torch's output sizes for kernels
2-4, strides 1-3, padding 0-2, lengths up to 40). An unpadded body has `PL = PR = 0` and gives
today's formulas.

Branch merges (`a + b`, `cat`) are valid when the branches have the same `S` and `A` (then they
give the same output grid for every input size). The merged window is the hull of the branch
windows. A ResNet block (`3x3 p1 -> 3x3 p1` plus identity, or `3x3 s2 p1 -> 3x3 p1` plus
`1x1 s2`) passes; today's rule ("same R and S") rejects it. For unpadded branches the new rule
accepts exactly what the old one did.

### Exactness rule

Run the body on an input slice `[a, c)` whose start `a` is a multiple of `S` (so every
intermediate layer's grid lines up with the full input's grid). Body output `q` is global output
`q + a/S`. Output `j` is exact when its window lies inside the slice, where a side of the window
past a *real* edge does not count: the left edge when `a = 0` (the body pads there itself), the
right edge at the sample's end (masks). Sketch of why: with non-negative per-layer padding, every
intermediate position `j` depends on exists in the slice run iff it exists in the full run, and
holds the same value.

- Tiles: a tile's slice is the hull of its output block's windows, start rounded down to a
  multiple of `S` and clipped at 0; the body's output is cropped to the block. The halo is still
  `R - S`; padding shifts the slice by `PL`. The first tile is extended to the right instead of
  starting before 0, so every tile has one slice shape (compile sees one tile shape, D43).
- Recompute: one window per winner, of fixed size `R + (PL rounded up to S) - PL`, starting at the
  aligned position before the winner's window (clipped at 0); the winner is output `j - a/S` of
  its window (a per-window index).
- Dense reductions and streams use the same slice-and-crop tiles.

### Masks for each sample's end (D60)

In the traced graph, a mask goes in front of each padded op and sets the op's input to the op's
pad value past the sample's end *at that layer*. A layer whose input has cumulative `(S_l, A_l)`
keeps positions `q < floor((e + A_l) / S_l)`, where `e = lengths[b] - a` is the sample's end
relative to the slice start (one `(rows, ndim)` int tensor per body call; rows are samples for
tiles and windows for the recompute). The pad value is 0 for convs and constant pads, `-inf` for
max pools. Avg pools sum the masked input and divide by a divisor computed from the window
bounds, the sample's end and the op's `count_include_pad`/`ceil_mode`, so every avg pool variant
is exact. After a padded max pool, its outputs past the sample's end are set to 0: a window there
can hold only masked `-inf`, and `-inf` turns into NaN in gradients downstream (found in chunk 3:
the values were exact but weight gradients were NaN).

With the masks, a slice can run past a sample's end (or past the end of `x`, where the tile is
filled with junk) and still behave as if the sample ended there. So batching, fixed shapes, the
compiled full-tile padding (D43) and the recompute gather keep working, and the left edge needs
nothing (slices start at 0 or inside the sample).

The masked graph is a copy of the traced graph with the mask nodes and an extra `ends` input,
sharing the body's submodules and parameters; it is cached per body like the analysis, and
nothing is stored on the body.

### What is supported (D61)

Measured on all 1436 timm (1.0.31) and torchvision (0.29) classification models, instantiated on
the meta device; module walk only (padding done by function calls in `forward` is not counted).
801 models are pure CNNs (no attention module), in 72 families.

| Op | CNN models | families | M9 |
|---|---|---|---|
| zero-padded conv | 765 | 68 | built |
| padded max pool | 174 | 21 | built |
| `ceil_mode` avg pool (ResNet-D shortcut, RegNet, ResNeSt, NFNet, ...) | 114 | 8 | built |
| `ceil_mode` max pool (GoogLeNet, SqueezeNet, SENet, VoVNet, HGNet) | 29 | 5 | built |
| padded avg pool, `count_include_pad=False` (Inception-v4, NASNet, ...) | 13 | 3 | built |
| constant pad modules | 8 | 3 | built |
| size-dependent "SAME" (`tf_*` ports) | 53 | 4 | rejected (P1) |
| reflect / replicate | 0 | 0 | not built |
| circular | 0 | 0 | rejected (P1) |

Reflect and replicate are local, so in scope, but the correction at a sample's end is a
per-sample copy of nearby values rather than a fill, and with strides those values can lie just
outside the window the geometry predicts (extra halo). They appear in image-to-image generators
and vocoders (from memory, not measured), which do not end in global pooling. Not built until
someone needs them; the error says so. Transposed convs and resampling stay rejected (not local
in the sense the tiles need).

### Other changes

- `pad_value` (D21) pads a sample with no outputs up to the shortest input that has one
  (`Geometry.min_size`, 1 for a `"same"` body), instead of up to `R`. `min_size` is stored, not
  derived: an unpadded layer before a padded one can need more input than `R - PL - PR`.
- `geometry.input_window(j)` clips the window at 0 (a negative slice start would wrap around).
  Explicit `geometry=` must match the inferred one, padding included.
- The reference and `verify` need no change beyond the new count formula.
- Recompute windows (chunk 3): each winner's window is its one-output `input_slice`, of size
  `input_extent(1)`, and starts at window index `max(0, j - ceil(PL/S))`. A padded window can run
  past the end of `x`, so padded bodies gather windows element by element (indices clamped to the
  end of `x`; masks hide the rest) instead of indexing an unfold view. No device sync is added.
- Probes (`check(x)`): the shape, receptive-field and tiling probes use the padded geometry and the
  masked runner.

## Cost

Per tile, the body also computes the outputs next to the tile edges that get dropped, about
`(PL + PR) / S` per side and dim, plus one `where` per padded op (fused into the previous op under
compile; one extra pass over the activation in eager). With the default tiles this should be a few
percent; M9 measures it with a padded 2D benchmark body against the same body unpadded. Memory
stays flat in the input size.

## Alternatives considered

- **Cut slices at each sample's real end instead of masking.** No body rewrite. But a slice that
  ends at `lengths[b]` and starts on the stride grid has a length that depends on
  `lengths[b] mod S`: tiles and recompute windows lose their single shape (up to `S` shapes per
  dim, `S = 512` in the 1D demo), so compile recompiles and ragged batches break into per-sample
  calls.
- **Process each sample alone.** Same shape problem, plus lost batching.
- **Forward pre-hooks on padded modules.** Misses functional calls (`F.conv2d(padding=1)`), and adds
  hooks to the user's modules (visible in deepcopy, and a dynamo guard).
- **Masks inside the graph `torch.compile` captures** (a custom backend), to keep compile's Python
  semantics. Where compile falls back to Python the body splits into pieces, and a piece cannot
  tell where it sits in the body, which the masks need.
- **Only zero the input past each sample's end.** Wrong after the first layer.
- **Run every analyzed body as traced.** One way to run bodies, but stricter than `torch.compile`
  for everyone when only padded bodies need it.
- **A flag named after padding (`padded_body=True`), allowed only on padded bodies.** Names the
  use case instead of what changes, and needs an extra rule for unpadded bodies.

## Feasibility checks (done)

Ad hoc scripts, not kept.

1. A padded, strided ResNet-style body (`conv k5 s2 p2`, `maxpool k3 s2 p1`, two residual blocks
   with `3x3 p1` convs and a `1x1` strided skip; `R=65, S=8, PL=32, A=7`), traced with `torch.fx`,
   masks inserted before each padded op from the per-node `(S, A)`. Tiles of 7 outputs and of 1
   output (the recompute case), fixed slice size, random junk past the end of `x`, three samples
   with ragged lengths, 1D (N=403) and 2D (288^2, per-dim lengths). float64: maximum error 0.0
   against the per-sample reference with masks; 0.13-0.22 without.
2. Max and avg pools over kernels 2-4, strides 1-3, padding 0-2, `ceil_mode` and
   `count_include_pad` both ways, lengths up to 40: the count formula matches torch, and masked
   tiles (avg: computed divisor) match to 2e-16.

## Plan (chunks)

1. `_geometry.py`: padding in `Geometry` (composition, `ceil_mode`, counts, windows, aligned
   slices, hull merge); property tests against an extended brute-force dependency simulation.
2. `analysis.py`: `traced`, the padded ops above, the new merge rule, the masked graph copy
   and its construction-time checks; hypothesis test over random padded stacks (inferred geometry
   predicts real output sizes; masked copy on ragged batches equals the per-sample body).
3. `functional.py` / `reductions.py` / modules: slice-and-crop tiles, masked runner, per-forward
   checks, recompute gather; reference count formula; equivalence tests 1D/2D/3D (max, top-k,
   grid, reductions, lengths, tile sizes), compile graph counts, autocast, GPU constant memory.
4. Streams, probes, a padded option in the 2D demo, benchmark overhead (padded vs unpadded body),
   docs (`design.md` sections 2-3, `body-validation.md`, README).
