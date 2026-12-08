# D68: default tile size on the synthetic bodies

The maintainer's answer to D68 (2026-12-08): revisit the default tile and the tile used in the
benchmarks. The default need not be the fastest tile: it should be fast and also show how little
memory cmpool needs.

## Sweep

cmpool only, at commit 027e1a6, on one free GPU, with the `bench.py` defaults (batch 4, bf16,
2 warmup + 5 measured steps). Ops max and mean (top-k behaves like max, attention like mean in
every earlier run). One input size per case, large next to every tile:

- `gated1d`, 256M positions: tiles 2^17 to 2^24.
- `conv2d`, 16384^2: tiles 512, 768, 1024, 1536, 2048, 3072, 4096 per side.
- `conv3d`, 1024^3: tiles 128, 192, 256, 352, 448, 512 per side.

Results: `demos/benchmarks/results/tiles/`.

## Rule, fixed before the run

For each number of dims, the default is the **smallest tile whose time is within 1.2x of the
fastest tile's, for both max and mean**. Most of the speed, at the least memory. The benchmarks
use the default (one tile per case, no tuning per op), and the tile tables stay in the benchmark
README so readers see the trade-off.

## Result

(after the run)
