# Design note: streaming in 2D and 3D

Status: accepted with the changes below (2026-12-23) and implemented; `agent/design.md` section 7
describes the result. The rest of this note is the original proposal.

**Changes at the review:**

- The band buffer stays on the compute device, as in 1D before, so there is no host buffer, no
  pinning and no change to `prefetch`. It grows with the cross-section; fewer tile rows
  (`tile_size=(256, 2048)`) shrink it, down to about the receptive field.
- `pool.stream(lengths=...)` takes each sample's full size up front, as in `forward`: required for
  `output_size` (now supported) and ragged batches. `result()` then raises until the longest
  sample has arrived; input past it is ignored.
- Prototype below: CPU only, backs the claims marked "prototype".

## Problem

`pool.stream()` rejects 2D and 3D bodies. Images and volumes too large for host memory are usually
read in order along one axis: rows of a TIFF or a scanner's output, slices of a CT or microscopy
stack. A memory-mapped array on local disk already works with the pool's normal forward, so
streams are for inputs that are decoded, downloaded or generated piece by piece. Inference only,
as in 1D.

## API

No new names or arguments. `pool.stream()` accepts N-d bodies, and a chunk is a piece of the input
along the **first spatial dim**, whole in the others:

```python
pool = cmpool.MaxPool(body, k=16)  # a 2D body
stream = pool.stream()
for rows in read_rows("slide.tif"):  # (B, C_in, t, W), any t >= 0
    stream.update(rows)
values, indices = stream.result(return_indices=True)  # indices (B, C_out, 16, 2)
```

- 1D chunks stay `(B, C_in, t)`; `length` stays the size received along the streamed dim.
- `result()` equals the pool's forward on the concatenated chunks: indices exactly, values up to
  rounding. It can be called mid-stream, as now.
- The first chunk fixes B, C_in, dtype and the other dims' sizes; a later mismatch raises.

**Only the first dim.** Rows and slices come first in `(H, W)` and `(D, H, W)`, so this fits how
files are read. Tiles in any order would need the user to supply overlapping input, or us to keep
a halo for every unfinished neighbor, plus a way to say what is still missing; a source with
random access can read full rows instead. To stream a wide image along its width, a `dim=`
argument could come later; we would not build it now.

## What must be known when

| Quantity | Known | Used for |
|---|---|---|
| Sizes of the other dims | first chunk | tile grid, their valid outputs, buffer size |
| Size of the streamed dim | `result()` | end padding, last tiles, mean count, `min_size`, `k` |

Flat positions and ties need no change. The raster stride of dim d is the product of the output
counts *after* d, so it never involves the streamed dim. Every winner gets its final flat position
at once, and merges break ties by it as in the pool (prototype, with tied inputs).

A size too small in another dim can raise at the first `update` (no `pad_value`); one too small in
the streamed dim still raises at `result()`.

## Algorithm

Call the input needed for one row of tiles a **band**: `E0 x (other dims)`, where `E0` is a full
tile's input extent along the streamed dim.

1. `update` copies the chunk into the band buffer.
2. When the band is full, run the body on each tile across the other dims, exactly as the pool
   does (`run_tile`, with the tile's input start taken relative to the band), and fold it into the
   running top-k winners or reduction partial.
3. Move the rows the next band shares (`R - S`, more for padded bodies) to the front. If the
   stride exceeds the receptive field, skip the gap.
4. `result()` runs the remaining rows as the last, cut band (several, if a padded body pads its
   end by more than its stride), without changing the stream.

1D is the case with one tile per band, so there is one code path, and `Stream` loses its own
tail-filling and cropping code in favor of `run_tile`.

## Memory and device moves

**Not constant in every dim: flat along the streamed dim, proportional to the cross-section.**

- **Buffer**: `B * C_in * E0 * prod(other dims)`, plus briefly a copy of the shared rows when
  moving on. `tile_size=(rows, cols)` with fewer rows shrinks it; its floor is one receptive field.
- **Compute device** (host chunks): one tile's activations, two tile inputs (prefetch) and the
  state, independent of all input sizes.

Buffer size at the default tile sizes, for a body with a small receptive field:

| Input | dtype | Buffer |
|---|---|---|
| 2D, 100k wide, 3 channels, 2048 rows | uint8 / float32 | 0.6 / 2.5 GB |
| 3D, 512 x 512 slices, 1 channel, 384 slices | float32 | 0.4 GB |
| 3D, 1024 x 1024 slices, 1 channel, 384 slices | float32 | 1.6 GB |

**Where the buffer lives**: on the first chunk's device. Host chunks give a host buffer, and tiles
move to the compute device one at a time through `Staging` and `prefetch`; GPU chunks give a GPU
buffer that costs GPU memory. This changes 1D, whose buffer is on the compute device today: host
chunks take one more host copy, and the time must be measured. The alternative, always buffering
on the compute device, is simpler to copy but makes GPU memory grow with the image width.

The host buffer is ordinary (pageable) memory. Chunks are copied into it synchronously, so callers
may reuse theirs (D49). It must not be pinned without care: `Staging` copies pinned input
asynchronously, so moving rows inside the buffer could race with a copy still running. Tiles from
pageable memory are gathered on the CPU, which was slow for 2D/3D forwards (D85). If measurements
show the same here, pin the buffer and wait for the band's copies before reusing it. For the same
reason, a non-CUDA accelerator needs a blocking copy (`Staging` passes `non_blocking=True`).

## Semantics

- **Padded bodies** (`traced=True`): supported. The other dims' ends are known; the streamed end is
  the band's end until `result()`, which no full band's kept outputs read past (prototype).
- **Max, top-k, all `Reduce` ops**: supported, through the existing merges. Values come from the
  search, since there is no recompute.
- **`output_size`**: still rejected; bins along the streamed dim depend on its total size.
- **`lengths`**: still absent. Every sample in a stream has the same size; use one stream per
  sample for ragged input.
- **`pad_value`**: pads short samples up to `min_size` in any dim, as the pool does.
- **compile**: a compiled body always gets the full tile shape (`run_tile` pads edge tiles), so it
  compiles once per batch size. An eager body gets edge tiles cut to size, as in the pool.
- **autocast, inference mode, `strict=False` probes**: as in 1D. Probes must see received input
  only, never the unfilled part of the buffer.

## Prototype

About 100 lines on top of the existing helpers, without touching the package. Of 2000 random cases
(CPU, float64), 65 were skipped (too few positions for k=3) and the other 1935 matched the
pool's forward, with equal indices: 1D, 2D and 3D; padded and
unpadded; max, top-3, sum, mean, logsumexp and attention; strides above the receptive field, short
inputs with `pad_value`, ties, random chunks. Not covered: GPU, compile, autocast, speed.

## Tests

- Property test against the pool's forward for random bodies, ops, tile sizes and chunks, extended
  from 1D to 2D and 3D, padded and unpadded; `tests/test_random_bodies.py` streams N-d bodies too.
- `result()` mid-stream equals forward on the prefix, and the stream then continues correctly.
- Ties across tiles and bands; valid `-inf` and NaN; bodies that write to their input; reused chunk
  buffers; chunks of 0 rows, 1 row, and several bands at once.
- Errors: changed cross-section, short other dim (first `update`), short streamed dim, grid pool.
- Compile: one tile shape per batch size, for any cross-section. Autocast and inference mode in 2D.
- GPU: peak device memory flat as the streamed dim grows, **and** as the width grows with host
  chunks. CPU: the buffer keeps its size as the streamed dim grows.
- The existing 1D tests pass, except `test_2d_body_raises`, which is replaced.

## Files and steps

1. `_geometry.py`: the tiles of one band (torch-free), with property tests: bands cover the pool's
   plan exactly once. `_tiling.py`: `prefetch` takes a list of tiles instead of a plan.
2. `_streaming.py`: band buffer, tile loop, `result()`; 1D goes through the same code. CPU tests.
3. GPU, compile and memory tests; time 1D before and after, and 2D/3D against the forward. Decide
   on pinning from the numbers.
4. Docs: `stream()` docstrings in `_modules.py`, `docs/guide.md`, `docs/limitations.md` (buffer
   size, first dim only), `agent/design.md` section 7, `agent/decisions.md`.

## Decisions for the maintainer

1. **Stream along the first spatial dim only?** Recommended: yes; add `dim=` if someone asks.
2. **Buffer on the first chunk's device, including 1D?** Recommended: yes. GPU memory then stays at
   the tile level for any image width, at the price of a host buffer and an extra copy in 1D. If 1D
   gets clearly slower, bring the numbers back before merging.
3. **Keep `output_size` and `lengths` rejected?** Recommended: yes. A grid would need the total size
   declared up front, which can be added later without breaking anything.
