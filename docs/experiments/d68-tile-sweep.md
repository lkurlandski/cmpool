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

Run on GPU 0 (no other process), about 6 minutes. Time per step / peak memory, cmpool only:

| 1D tile (256M) | max | mean |
|---|---|---|
| 2^17 | 1.21 s / 18 MiB | 2.48 s / 19 MiB |
| 2^18 | 633 ms / 34 MiB | 1.37 s / 31 MiB |
| 2^19 (old default) | 343 ms / 63 MiB | 858 ms / 59 MiB |
| **2^20** | **218 ms / 124 MiB** | **631 ms / 107 MiB** |
| 2^21 | 195 ms / 246 MiB | 637 ms / 211 MiB |
| 2^22 | 192 ms / 490 MiB | 644 ms / 419 MiB |
| 2^23 | 196 ms / 978 MiB | 665 ms / 835 MiB |
| 2^24 | 204 ms / 1.9 GiB | 683 ms / 1.6 GiB |

| 2D tile (16384^2) | max | mean |
|---|---|---|
| 512 | 864 ms / 38 MiB | 2.19 s / 27 MiB |
| 768 | 401 ms / 88 MiB | 1.04 s / 60 MiB |
| **1024** | **274 ms / 154 MiB** | **982 ms / 104 MiB** |
| 1536 | 288 ms / 347 MiB | 878 ms / 234 MiB |
| 2048 (old default) | 281 ms / 616 MiB | 900 ms / 416 MiB |
| 3072 | 280 ms / 1.4 GiB | 906 ms / 935 MiB |
| 4096 | 308 ms / 2.4 GiB | 925 ms / 1.6 GiB |

| 3D tile (1024^3) | max | mean |
|---|---|---|
| 128 | 2.06 s / 476 MiB | 5.82 s / 69 MiB |
| 192 | 684 ms / 476 MiB | 1.96 s / 229 MiB |
| 256 | 562 ms / 796 MiB | 1.64 s / 550 MiB |
| **352 (old default)** | **495 ms / 2.0 GiB** | **1.49 s / 1.4 GiB** |
| 448 | 452 ms / 4.2 GiB | 1.35 s / 2.9 GiB |
| 512 | 472 ms / 6.4 GiB | 1.36 s / 4.4 GiB |

By the rule: **2^20 in 1D, 1024^2 in 2D, 352^3 in 3D** (bold). 3D stays: 256^3 is 1.24x the
fastest for max and 1.22x for mean, just past 1.2x. In 3D, max's memory at small tiles is the
recompute (476 MiB at 128 and 192), not the tile. Logged as D72; the benchmarks were rerun with
the new defaults (`demos/benchmarks/README.md`).
