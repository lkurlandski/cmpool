# M9 design note: padded bodies

Status: proposal (D59-D62, Proposed), waiting for the maintainer. Nothing is built yet beyond the
feasibility check at the end.

## Goal

Accept bodies whose convs and pools pad (`padding=1`, `padding="same"`, ResNet-style blocks with
strided padded convs and a 1x1 strided skip) and return exactly what the reference returns: the
body run per sample, unbatched, on the sample's true extent (D14), so the body pads at each
sample's real edges. Tiles, recompute windows and streams must not change the result.

## Why it is hard

A padded layer pads at the edges of whatever it is given. On a tile it pads at the tile's edges,
which are not real edges, so outputs near them are wrong (D13). That part is easy: give each tile
enough extra input and drop the outputs near its edges. The real difficulty is the end of each
sample. The reference pads every padded layer at that sample's own end, but a batched tile holds
all samples in one shape, and data past `lengths[b]` is just more data to the body. Zeroing the
input past the end is not enough: after a conv with a bias and an activation, the intermediate
values past the end are not zero, while the reference pads each layer with zeros.

## Proposal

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
length `L` has `floor((L + A) / S)` outputs (nested floors compose exactly). An unpadded body has
`PL = PR = 0` and gives today's formulas, so nothing changes for it.

Branch merges (`a + b`, `cat`) are valid when the branches have the same `S` and `A` (then they
produce the same output grid for every input size, which is what makes the add well-defined). The
merged window is the hull of the branch windows. A ResNet block (`3x3 p1 -> 3x3 p1` plus identity,
or `3x3 s2 p1 -> 3x3 p1` plus `1x1 s2`) passes this; today's rule ("same R and S") rejects it. For
unpadded branches the new rule accepts exactly what the old one did.

### Exactness rule

Run the body on an input slice `[a, c)` whose start `a` is a multiple of `S` (so every
intermediate layer's grid lines up with the full input's grid). Body output `q` is global output
`q + a/S`. Output `j` is exact when its window lies inside the slice, where a side of the window
past a *real* edge does not count: the left edge when `a = 0` (the body pads there itself), the
right edge at the sample's end (see masks). Sketch of why: with non-negative per-layer padding,
every intermediate position that `j` depends on exists in the slice run iff it exists in the full
run, and holds the same value.

Consequences:

- Tiles: a tile's slice is the hull of its output block's windows, start rounded down to a multiple
  of `S` and clipped at 0; the body's output is cropped to the block (it also computes outputs at
  both tile edges, which are dropped). The halo is still `R - S`; padding only shifts the slice by
  `PL`. The first tile is extended to the right instead of starting before 0, so every tile has one
  slice shape (compile still sees one tile shape, D43).
- Recompute: one window per winner, of fixed size `R + (PL rounded up to S) - PL`, starting at the
  aligned position before the winner's window (clipped at 0); the winner is output
  `j - a/S` of that window, a per-window index (a gather) instead of today's single output.
- Dense reductions and streams use the same slice-and-crop tiles.

### Masks for each sample's end (D60)

For each padded op in the body, insert a mask in front of it that sets the op's input to the op's
pad value at positions past the sample's end *at that layer*. A layer whose input has cumulative
`(S_l, A_l)` keeps positions `q < floor((e + A_l) / S_l)`, where `e = lengths[b] - a` is the
sample's end relative to the slice start (one `(rows, ndim)` int tensor per body call; rows are
samples for tiles and windows for the recompute). The pad value is 0 for convs, constant pads and
`AvgPool(count_include_pad=True)`, and `-inf` for padded max pools.

With the masks, a slice can run past a sample's end (or past the end of `x`, where the tile is
filled with junk) and still behave as if the sample ended there. So batching, fixed shapes, the
compiled full-tile padding (D43) and the recompute gather all keep working, and the left edge needs
nothing (slices start at 0 or inside the sample).

How the masks get in: static analysis already traces the body with fx and knows each node's
geometry. For a padded body it also builds a copy of the traced graph with the mask nodes and an
extra `ends` input, sharing the body's submodules and parameters (nothing stored on the body;
cached per body like the analysis). Pools run that copy, compiled or not, instead of `body(x)`.
Unpadded bodies run `body(x)` exactly as today.

Behavior change for padded bodies only: the pool runs the traced graph, so Python code in a
`forward` that is not part of the graph (prints, counters) and hooks on the top-level body module
do not run, and a `forward` changed after construction is not seen. Hooks on submodules still run.
Static analysis already assumes the traced graph is the body (D23, D44).

### What is accepted (D61)

- Padded `Conv{1,2,3}d` / `F.conv*d` with `padding_mode="zeros"` (int, tuple, `"same"`, which may
  be asymmetric for even kernels); padded `MaxPool*d` / `AvgPool*d` with `count_include_pad=True`
  (module and functional); `ConstantPad*d`, `ZeroPad*d` and `F.pad(mode="constant")`.
- Still rejected, each with its own message: `padding_mode` reflect/replicate (the end of a sample
  would need a per-sample gather instead of a mask; possible later), circular (not local: the
  first outputs read the last inputs), `count_include_pad=False` (the divisor counts masked
  positions), `ceil_mode=True` (a different count formula; possible later), transposed convs and
  resampling.
- Padding needs static analysis (D62): `strict=False` bodies and `@cmpool.local` modules must stay
  unpadded, since there is no graph to put masks in. Their error message says so.

### Other changes

- `pad_value` (D21) pads a sample with no outputs up to the shortest input that has one
  (`S - A`, which is 1 for a `"same"` body), instead of up to `R`.
- `geometry.input_window(j)` clips the window at 0 (a negative slice start would wrap around).
  Explicit `geometry=` must match the inferred one, padding included.
- The reference and `verify` need no change beyond the new count formula: the reference already
  runs the body per sample on its true extent.
- Probes (`check(x)`): the shape, receptive-field and tiling probes use the padded geometry and the
  masked runner.

## Cost

Per tile, the body also computes the outputs next to the tile edges that get dropped, about
`(PL + PR) / S` per side and dim (each padded intermediate layer likewise), plus one `where` per
padded op (fused into the previous op under compile; one extra pass over the activation in eager).
With the default tiles this should be a few percent; M9 measures it with a padded 2D benchmark body
against the same body unpadded. Memory stays flat in the input size.

## Alternatives considered

- **Cut slices at each sample's real end instead of masking.** No body rewrite, and it handles any
  padding mode. But a slice that ends at `lengths[b]` and starts on the stride grid has a length
  that depends on `lengths[b] mod S`: batched tiles and recompute windows lose their single shape
  (up to `S` shapes per dim, `S = 512` in the 1D demo), so compile recompiles and ragged batches
  break into per-sample calls. Rejected.
- **Process each sample alone.** Same shape problem at the end, plus lost batching. Rejected.
- **Forward pre-hooks on padded modules** instead of a graph copy. Misses functional calls
  (`F.conv2d(padding=1)`), and adds hooks to the user's modules (visible in deepcopy, and a dynamo
  guard). Rejected.
- **Only zero the input past each sample's end.** Wrong after the first layer (shown above).
- **Require equal lengths for padded bodies.** The compiled full tile and recompute windows near
  the end of `x` still need masks, so it saves little and drops a common case.

## Feasibility check (done)

Ad hoc script (not kept): a padded, strided 2-block ResNet-style body (`conv k5 s2 p2`,
`maxpool k3 s2 p1`, two residual blocks with `3x3 p1` convs and a `1x1` strided skip; `R=65, S=8,
PL=32, A=7`), traced with `torch.fx`, masks inserted before each padded op using the per-node
`(S, A)`. Tiles of 7 outputs and of 1 output (the recompute case), slices of fixed size, junk
(random) data past the end of `x`, three samples with ragged lengths, 1D (N=403) and 2D (288^2,
per-dim lengths). Result in float64: maximum error 0.0 against the per-sample reference with
masks; 0.13-0.22 without them. So the geometry formulas, the slice rule (aligned, clipped at 0,
fixed shape) and the per-layer masks are exact on a body with strides, padded pools and
merges.

## Plan (chunks)

1. `_geometry.py`: padding in `Geometry` (composition, counts, windows, aligned slices, hull merge);
   property tests against an extended brute-force dependency simulation.
2. `analysis.py`: accept the padded ops above, the new merge rule, and build the masked graph copy;
   hypothesis test over random padded stacks (inferred geometry predicts real output sizes; masked
   copy on ragged batches equals the per-sample body).
3. `functional.py` / `reductions.py`: slice-and-crop tiles, masked runner, recompute gather;
   reference count formula; equivalence tests 1D/2D/3D (max, top-k, grid, reductions, lengths,
   tile sizes), compile graph counts, autocast, GPU constant memory.
4. Streams, probes, a padded option in the 2D demo, benchmark overhead (padded vs unpadded body),
   docs (`design.md` sections 2-3, `body-validation.md`, README).

## Questions for the maintainer

1. The masked graph copy (D60), including the behavior change for padded bodies (the traced graph
   runs, not `forward`).
2. The accepted and rejected padding kinds (D61); reflect/replicate and `ceil_mode` left for later.
3. Padding only for statically analyzed bodies (D62).
