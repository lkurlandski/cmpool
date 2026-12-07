# M8a experiment: profile of the baseline

Scripts: `demos/benchmarks/bench.py` (cases and methods) and an ad-hoc `torch.profiler` driver
(one training step: forward, linear head, sum loss, backward; bf16 autocast; B=4; uint8 input
in pinned host memory). torch 2.15.0, one L40S (GPU 0), other GPUs partly busy, so the numbers
are indicative, not benchmark results. "GPU busy" is the union of device activity in the step.

## Findings

1. **The default tile size (2^16 input elements per tile, D27) is far too small.** Per-tile host
   overhead dominates in 1D, and in 3D a 2^16 tile (40^3) is raised to the receptive field
   (60^3), one output position per tile: 2197 tiles for a 256^3 volume, 5.2 s per step. In 1D
   (16M bytes), going from 2^16 to 2^20 tiles takes the step from 237 ms to 51 ms (before the
   fixes below). Small tiles are also slow on the device: the k=512 conv takes 257 us on a
   2^16 tile.
2. **Host tile slices were copied synchronously.** A slice of pinned input is strided, so
   `.to(device, non_blocking=True)` first made a pageable contiguous copy and then copied it
   synchronously. Fixed: `_to_device` stages host slices (and recompute windows) in a pinned
   buffer from torch's caching host allocator, then copies asynchronously.
3. **Per-tile device syncs.** `torch.tensor(tile_start, device=cuda)` and `torch.unravel_index`
   (which checks bounds on the host) synchronized every tile, so the host could not queue work
   ahead. Fixed: tile starts are passed as Python ints (`_beyond`, the merges), and `_unravel`
   uses div/mod. One sync per call remains (winners to the host for the recompute gather).
4. **`einsum` in the attention partial** ran as a Triton bmm with high host overhead (48 ms of
   host time in its backward per step in 2D). Replaced by multiply and sum: 2D attention 141 ->
   96 ms.
5. **Dense reductions cost about 1.3x naive in 1D** (mean 129 ms, attention 131 ms vs naive
   100 ms): per-tile checkpointing (D47) runs each tile's body forward twice and copies each tile
   twice. Inherent to the design; the win is memory.
6. **Padding and halo waste in 2D/3D.** Every tile is full size (D43), so the last tile in each
   dim is mostly padding, and halos overlap. 4096^2 with 1024^2 tiles: 5x5 tiles of 61x61
   outputs for 253x253 needed, about 1.57x the input's pixels. 512^3 with 188^3 tiles: 64 tiles,
   about 3.2x the input's voxels. This multiplies every per-tile cost.
7. **Host-to-device copies are a large share in 2D/3D, and serialized with compute.** 2D
   mean/attention: 31 of 70 ms GPU busy; 3D max: 41 of 107 ms; 3D attention: 81 of 238 ms. In
   1D they are small (3-9 ms). This is the case for prefetch (copies on a side stream).
8. **3D max recompute memory.** B*C_out = 256 winner windows of 60^3 voxels, recomputed with
   grad: 475 MiB peak at 512^3 (flat in input size; naive 4.6 GB). Winner deduplication (D31,
   M8b) would cut it.

## After the fixes (tuned tile sizes)

```
case (B=4)                    tile      cmpool     naive    GPU busy (cmpool)
seq1d-gated 16M, max          2^20      28.7 ms   100 ms    26 ms (copies 3)
seq1d-deep 16M, max           2^20      70.9 ms   293 ms    68 ms (copies 3)
seq1d-gated 16M, mean         2^20     128.7 ms   ~100 ms  128 ms (copies 8)
seq1d-gated 16M, attention    2^20     131.0 ms   101 ms   131 ms (copies 9)
image2d 4096^2, max           1024      24.3 ms    25 ms    19 ms (copies 9)
image2d 4096^2, mean          1024      65.9 ms    25 ms    69 ms (copies 32)
image2d 4096^2, attention     1024      95.7 ms    26 ms    71 ms (copies 31)
volume3d 512^3, max           188      140 ms      54 ms   107 ms (copies 41)
volume3d 512^3, attention     188      276 ms      ~54 ms  238 ms (copies 81)
```

Max pooling beats naive by 3-4x in 1D (its backward only touches winner windows) and matches it
in 2D; dense reductions and 3D are slower than naive, mostly from findings 5-7.

## Chunk 3: prefetch

The search pass (and dense reductions under `no_grad`) copies the next tile on a side stream
while the body runs (`_prefetch`). Median of 10 steps, max pooling training step:

```
case (B=4)               no prefetch   prefetch
seq1d-gated 16M          28.7 ms       26.8 ms
image2d 4096^2           24-28 ms      23 ms
volume3d 512^3           141 ms        111 ms
```

Mean pooling inference (`no_grad`): volume3d 109 -> 70 ms; image2d within noise (15-24 ms both
ways). Copies now overlap with compute; what remains in 2D/3D is host time staging strided
slices into pinned memory (3D: 1.7 GB per step at about 17 GB/s), so the device waits on the
host. A CUDA sanitizer test (`torch.cuda._sanitizer`) checks the stream synchronization; it
fails when the wait is removed. Kept: a clear gain in 3D, neutral elsewhere.

## Chunk 4, step 1: a smaller last tile

Question: does letting the last tile in each dim shrink to the outputs it needs (instead of
padding it to the full tile, D43) save enough time to matter? Experiment: an uncommitted switch
in `_run_tile` (tile input extent from the tile's own outputs; masks from the body output's
shape). All equivalence tests passed with it; only the compile and full-tile tests failed, as
expected. Training step, B=4, best median of 3 interleaved runs of 10 steps:

```
case                       tile    full tiles   smaller last tile
image2d 4096^2, max        1024     23.3 ms      23.5 ms
image2d 3000^2, max        1024     17.0 ms      24.5 ms
image2d 4096^2, mean       1024     69.1 ms      69.7 ms
image2d 3000^2, mean       1024     55.2 ms      52.6 ms
volume3d 512^3, max        188     109.2 ms     103.5 ms
volume3d 400^3, max        188      66.5 ms      59.5 ms
volume3d 512^3, mean       188     237.9 ms     194.0 ms
volume3d 400^3, mean       188     116.0 ms      82.8 ms
seq1d-gated 3M, max        2^20      8.2 ms       8.0 ms
```

- 1D and 2D: no gain. 2D wall time is bound by host work per tile (staging, launches), not by
  device compute, so less device work does not show; 3000^2 got slower (its last tiles are
  1024x60 strips; not investigated).
- 3D: 5-10% for max, 18-29% for mean (dense reductions run each tile twice, so padding costs
  twice).
- The waste the last tile can save grows with the tile size relative to the input (up to almost
  one tile per dim), so a larger default tile (step 2) makes this matter more, mostly in 3D.

## Chunk 4, step 2: tile-size sweep

`demos/benchmarks/bench.py --tile-sizes ...`, idle GPUs (checked before and after each case),
B=4, training step, median of 5 steps. Time in ms / peak memory in MiB. Eager bodies, so the last
tile is cut (D53).

```
tile volume        2^16        2^18       2^19       2^20       2^22        2^24       naive
1D gated, max      172/30      34/91      23/175     27/346     28/1372     40/5380    101/7189
1D deep, max       206/55      59/101     45/201     67/401     75/1601     93/6272    294/11778
1D gated, mean     295/32      97/116     94/229     128/652    114/1800    137/7189   100/7189
1D deep, mean      451/48      215/186    252/370    307/738    340/2946    388/11778  296/11778
2D, max            313/24      77/33      -          38/134     23/528      27/1917    25/1728
2D, mean           1020/8      137/27     -          60/108     56/432      51/1725    24/1728
```

3D (512^3; sides 64, 101, 161, 176, 256, 352):

```
side               64          101        161        176        256         352        naive
3D, max            14138/475   663/475    138/475    106/475    76/675      75/1704    54/4608
3D, mean           37958/96    1672/28    259/131    253/176    151/551     132/1449   54/4608
```

Chosen default (D54): 2^19 in 1D, 1024^2 in 2D, 256^3 in 3D, each side at least 4 halos and R.
At the default, against naive: 1D max 4-6.5x faster; 1D mean on par to 15% faster; 2D max
1-1.5x slower (2D timings are noisy); 2D mean 2.5x slower; 3D max 1.4x and 3D mean 2.8x slower.
Memory is 7-60x lower than naive at these sizes and stays flat as inputs grow.

Superseded by D56: the default is now the fastest tile measured per number of dims (2^19,
2048^2, 352^3), trading the memory D54 saved for time.

## Consequences for M8a

- Chunk 3 (prefetch): justified for 2D/3D by finding 7; measure whether a copy stream hides the
  copies. Not needed for 1D.
- Chunk 4 (default tile size): the default must be much larger and per dimension (finding 1),
  bounded by memory. Finding 6 suggests also trying a smaller last tile per dim in eager mode
  (it conflicts with D43's fixed shapes under compile, so it would need a decision).
