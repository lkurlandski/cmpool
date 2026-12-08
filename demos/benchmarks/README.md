# Benchmarks

`bench.py` measures one training step (forward, a linear head, a sum loss, backward; no
optimizer) as input size grows, for three ways to pool a body over a large input. The bodies
are synthetic and use only convs and pointwise ops, so their cost does not depend on the input's
values. All three methods start from the same continuous random input (float16, normal samples)
in pinned host memory:

- **cmpool**: `cmpool.MaxPool` (max, top-4) or `cmpool.Reduce` (mean, attention), default tiles.
- **naive**: copy the whole input to the GPU, run the body, pool.
- **per-layer checkpointing**: as naive, with the body under `checkpoint_sequential`, one
  segment per layer.

Time is the median of 5 steps after 2 warmup steps; memory is the step's peak device memory
above what was allocated before it. A method that runs out of memory skips the larger sizes.
The script runs on one free GPU (no other process, no load).

```
uv run python demos/benchmarks/bench.py --case conv2d --op mean --out results/conv2d-mean.json
uv run --with matplotlib python demos/benchmarks/plot.py demos/benchmarks/results
```

## Results (December 2026)

NVIDIA L40S (45 GiB), torch 2.15.0, batch 4, bf16 autocast, all on GPU 0 at commit 794787c,
with no other process on it at the start or end of any run. Cases:

- `gated1d`: one input channel, a gated conv to 128 channels (conv to 256, `a * sigmoid(b)`),
  R = S = 512, as in Raff et al. 2021 without the byte embedding.
- `conv2d`: 3 input channels, four strided convs with GELU (16, 32, 64, 64 channels), R = 60,
  S = 16.
- `conv3d`: the same body in 3D, one input channel.

Raw data: `results/*.json` (`*-big`, `*-huge`: the largest sizes, run separately).

![1D](results/gated1d.png)
![2D](results/conv2d.png)
![3D](results/conv3d.png)

### Findings

- **Memory is flat for cmpool**: 59-67 MiB in 1D, 416-624 MiB in 2D, 1.4-2.1 GiB in 3D once an
  input spans a full tile. Naive and checkpointing grow with the input and run out of memory at
  2G positions (1D), 32768^2 (2D) and 1536^3 (3D), where cmpool still runs.
- **Time at the largest size naive fits** (cmpool time / naive time; below 1 means cmpool is
  faster):

  | | max | top-4 | mean | attention |
  |---|---|---|---|---|
  | 1D, 1G | 1.83x | 1.95x | 4.93x | 4.40x |
  | 2D, 16384^2 | 0.54x | 0.55x | 1.75x | 1.70x |
  | 3D, 1024^3 | 1.00x | 1.06x | 2.73x | 2.73x |

  cmpool buys memory with time, and how much time depends on the body. Max and top-k skip the
  full backward, so they win when the body's backward is expensive next to cmpool's overhead
  (copying tiles from the host, per-tile work): in 2D they take about half naive's time. The 1D
  body is a single cheap conv, so the overhead dominates and cmpool is about 2x slower (its
  default tile is also too small for this body; see "Tile size" below). Mean and attention run
  each tile's forward twice (per-tile checkpointing) and are 1.7-5x slower than naive. On small
  inputs cmpool is slower than naive for every op, and in 2D and 3D its fixed memory can exceed
  naive's (2D max and top-4 up to 2048^2, 3D max and top-4 below 512^3).
- **Per-layer checkpointing saves almost no memory** for these bodies: each layer still holds
  its full input and output, and the first layers' outputs dominate.
- **The byte embedding drove the old 1D numbers.** With the earlier demo body (byte
  `nn.Embedding` before the same gated conv, uint8 input; git history before commit 794787c),
  cmpool max took 0.13x naive's time at 64M bytes, and naive ran out of memory at 256M. Without
  the embedding, naive is 7x faster at 64M (101 vs 694 ms) and fits up to 1G: the embedding's
  backward over every position, whose speed depends on how often ids repeat, was most of
  naive's cost. cmpool's own time barely changed (89 vs 91 ms).
- Naive 1D at 64M is off the trend (more memory and time than 4x its 16M point would give, less
  than 256M would suggest); likely a different cuDNN algorithm there, not investigated.

### Tile size (1D)

The default tiles (2^19 input elements per sample in 1D, 2048^2 in 2D, 352^3 in 3D) were picked
on the earlier demo bodies. For `gated1d` a larger tile is much faster (cmpool only, results in
`results/tiles/`):

| tile (per sample) | max, 64M | max, 256M | mean, 64M | mean, 256M | peak memory (max / mean) |
|---|---|---|---|---|---|
| 2^19 (default) | 88 ms | 344 ms | 245 ms | 865 ms | 63 / 59 MiB |
| 2^21 | 52 ms | 198 ms | 164 ms | 636 ms | 246 / 211 MiB |
| 2^23 | 55 ms | 198 ms | 167 ms | 663 ms | 978 / 835 MiB |
| 2^25 | 67 ms | 216 ms | 181 ms | 697 ms | 3.8 / 3.3 GiB |

With 2^21 tiles, max at 256M takes 198 ms against naive's 178 ms (1.1x) in 246 MiB against
10 GiB.

### Padded bodies

`conv2d-padded` is the 2D body with `padding=1` on its three 3x3 convs, run with `traced=True`;
`--traced` runs the unpadded body through the traced graph too. cmpool only (`results/padded/`).
Peak memory was the same for all three (607-616 MiB for max, 416 MiB for mean).

| op, side | unpadded | unpadded, traced | padded, traced |
|---|---|---|---|
| max, 4096^2 | 25 ms | 24 ms | 39 ms |
| max, 8192^2 | 73 ms | 74 ms | 77 ms |
| max, 16384^2 | 272 ms | 273 ms | 276 ms |
| mean, 4096^2 | 62 ms | 65 ms | 64 ms |
| mean, 8192^2 | 220 ms | 222 ms | 241 ms |
| mean, 16384^2 | 865 ms | 869 ms | 917 ms |

Running the traced graph costs nothing measurable. Padding costs 1-10% on large inputs (the
masks before each padded op and a few more outputs per tile); the 4096^2 max point (39 ms) is
an outlier of a short step.

### Caveats

- Steps under ~20 ms vary by up to 3x between runs; medians of 5 steps.
- The input is float16, 2 bytes per element. The earlier runs with uint8 input (1 byte) and
  otherwise the same 2D and 3D convs had cmpool max at 0.38x naive in 2D (16384^2) and 0.70x in
  3D (1024^3), so with uint8 images cmpool is likely faster than shown here: it copies its
  tiles from host memory. Not isolated by a separate run.

### All numbers

Time / peak memory per training step.


1D max:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1M | 4 ms / 62 MiB | 2 ms / 106 MiB | 2 ms / 106 MiB | 2.52x |
| 4M | 10 ms / 63 MiB | 6 ms / 418 MiB | 6 ms / 418 MiB | 1.58x |
| 16M | 24 ms / 63 MiB | 25 ms / 1.6 GiB | 25 ms / 1.6 GiB | 0.98x |
| 64M | 89 ms / 63 MiB | 101 ms / 6.5 GiB | 101 ms / 6.5 GiB | 0.87x |
| 256M | 344 ms / 63 MiB | 178 ms / 10.0 GiB | 177 ms / 10.0 GiB | 1.94x |
| 1G | 1.36 s / 63 MiB | 745 ms / 40.0 GiB | 744 ms / 40.0 GiB | 1.83x |
| 2G | 2.73 s / 63 MiB | OOM | OOM | - |

1D top-4:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1M | 5 ms / 62 MiB | 2 ms / 106 MiB | 2 ms / 106 MiB | 2.75x |
| 4M | 11 ms / 64 MiB | 6 ms / 418 MiB | 6 ms / 418 MiB | 1.71x |
| 16M | 30 ms / 64 MiB | 25 ms / 1.6 GiB | 25 ms / 1.6 GiB | 1.21x |
| 64M | 92 ms / 64 MiB | 100 ms / 6.5 GiB | 100 ms / 6.5 GiB | 0.92x |
| 256M | 357 ms / 64 MiB | 171 ms / 10.0 GiB | 171 ms / 10.0 GiB | 2.09x |
| 1G | 1.40 s / 64 MiB | 718 ms / 40.0 GiB | 720 ms / 40.0 GiB | 1.95x |
| 2G | 2.80 s / 64 MiB | OOM | OOM | - |

1D mean:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1M | 4 ms / 59 MiB | 1 ms / 106 MiB | 2 ms / 106 MiB | 2.92x |
| 4M | 24 ms / 59 MiB | 6 ms / 418 MiB | 6 ms / 418 MiB | 3.99x |
| 16M | 70 ms / 59 MiB | 25 ms / 1.6 GiB | 25 ms / 1.6 GiB | 2.85x |
| 64M | 215 ms / 59 MiB | 99 ms / 6.5 GiB | 101 ms / 6.5 GiB | 2.17x |
| 256M | 858 ms / 59 MiB | 169 ms / 10.0 GiB | 169 ms / 10.0 GiB | 5.07x |
| 1G | 3.51 s / 59 MiB | 711 ms / 40.0 GiB | 710 ms / 40.0 GiB | 4.93x |
| 2G | 6.96 s / 62 MiB | OOM | OOM | - |

1D attention:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1M | 8 ms / 59 MiB | 3 ms / 106 MiB | 4 ms / 106 MiB | 2.50x |
| 4M | 28 ms / 59 MiB | 6 ms / 418 MiB | 6 ms / 418 MiB | 4.50x |
| 16M | 83 ms / 59 MiB | 26 ms / 1.6 GiB | 26 ms / 1.6 GiB | 3.24x |
| 64M | 228 ms / 59 MiB | 102 ms / 6.5 GiB | 102 ms / 6.5 GiB | 2.24x |
| 256M | 908 ms / 60 MiB | 183 ms / 10.0 GiB | 183 ms / 10.0 GiB | 4.97x |
| 1G | 3.74 s / 63 MiB | 849 ms / 40.0 GiB | 851 ms / 40.0 GiB | 4.40x |
| 2G | 7.55 s / 67 MiB | OOM | OOM | - |

2D max:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1024^2 | 6 ms / 128 MiB | 2 ms / 104 MiB | 5 ms / 147 MiB | 2.35x |
| 2048^2 | 13 ms / 512 MiB | 7 ms / 416 MiB | 8 ms / 449 MiB | 1.80x |
| 4096^2 | 25 ms / 608 MiB | 30 ms / 1.6 GiB | 32 ms / 1.8 GiB | 0.85x |
| 8192^2 | 73 ms / 616 MiB | 124 ms / 6.5 GiB | 132 ms / 7.0 GiB | 0.59x |
| 16384^2 | 272 ms / 616 MiB | 503 ms / 26.0 GiB | 533 ms / 26.5 GiB | 0.54x |
| 32768^2 | 1.07 s / 616 MiB | OOM | OOM | - |

2D top-4:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1024^2 | 7 ms / 128 MiB | 2 ms / 104 MiB | 5 ms / 147 MiB | 2.94x |
| 2048^2 | 15 ms / 512 MiB | 7 ms / 416 MiB | 8 ms / 449 MiB | 2.15x |
| 4096^2 | 28 ms / 608 MiB | 30 ms / 1.6 GiB | 32 ms / 1.8 GiB | 0.92x |
| 8192^2 | 76 ms / 624 MiB | 123 ms / 6.5 GiB | 130 ms / 7.0 GiB | 0.62x |
| 16384^2 | 273 ms / 624 MiB | 497 ms / 26.0 GiB | 526 ms / 26.5 GiB | 0.55x |
| 32768^2 | 1.08 s / 624 MiB | OOM | OOM | - |

2D mean:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1024^2 | 7 ms / 104 MiB | 3 ms / 104 MiB | 7 ms / 147 MiB | 2.09x |
| 2048^2 | 20 ms / 416 MiB | 7 ms / 416 MiB | 9 ms / 449 MiB | 2.81x |
| 4096^2 | 62 ms / 416 MiB | 30 ms / 1.6 GiB | 32 ms / 1.8 GiB | 2.08x |
| 8192^2 | 220 ms / 416 MiB | 122 ms / 6.5 GiB | 130 ms / 7.0 GiB | 1.80x |
| 16384^2 | 865 ms / 416 MiB | 495 ms / 26.0 GiB | 525 ms / 26.5 GiB | 1.75x |
| 32768^2 | 3.45 s / 416 MiB | OOM | OOM | - |

2D attention:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1024^2 | 5 ms / 104 MiB | 4 ms / 104 MiB | 8 ms / 147 MiB | 1.37x |
| 2048^2 | 21 ms / 416 MiB | 7 ms / 416 MiB | 11 ms / 449 MiB | 2.92x |
| 4096^2 | 64 ms / 416 MiB | 30 ms / 1.6 GiB | 32 ms / 1.8 GiB | 2.14x |
| 8192^2 | 224 ms / 416 MiB | 125 ms / 6.5 GiB | 132 ms / 7.0 GiB | 1.80x |
| 16384^2 | 882 ms / 416 MiB | 519 ms / 26.0 GiB | 548 ms / 26.5 GiB | 1.70x |
| 32768^2 | 3.53 s / 417 MiB | OOM | OOM | - |

3D max:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 18 ms / 476 MiB | 2 ms / 72 MiB | 8 ms / 72 MiB | 7.04x |
| 256^3 | 30 ms / 672 MiB | 8 ms / 576 MiB | 9 ms / 576 MiB | 3.65x |
| 512^3 | 84 ms / 1.9 GiB | 68 ms / 4.5 GiB | 72 ms / 4.5 GiB | 1.24x |
| 768^3 | 251 ms / 2.0 GiB | 230 ms / 15.2 GiB | 247 ms / 15.2 GiB | 1.09x |
| 1024^3 | 543 ms / 2.0 GiB | 544 ms / 34.0 GiB | 583 ms / 34.0 GiB | 1.00x |
| 1536^3 | 1.59 s / 2.0 GiB | OOM | OOM | - |

3D top-4:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 59 ms / 1.9 GiB | 3 ms / 72 MiB | 7 ms / 72 MiB | 21.25x |
| 256^3 | 80 ms / 1.9 GiB | 13 ms / 576 MiB | 9 ms / 576 MiB | 6.19x |
| 512^3 | 150 ms / 1.9 GiB | 67 ms / 4.5 GiB | 73 ms / 4.5 GiB | 2.22x |
| 768^3 | 318 ms / 2.0 GiB | 229 ms / 15.2 GiB | 246 ms / 15.2 GiB | 1.39x |
| 1024^3 | 574 ms / 2.1 GiB | 543 ms / 34.0 GiB | 582 ms / 34.0 GiB | 1.06x |
| 1536^3 | 1.69 s / 2.1 GiB | OOM | OOM | - |

3D mean:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 4 ms / 66 MiB | 2 ms / 72 MiB | 5 ms / 72 MiB | 2.24x |
| 256^3 | 21 ms / 549 MiB | 8 ms / 576 MiB | 9 ms / 576 MiB | 2.59x |
| 512^3 | 170 ms / 1.4 GiB | 68 ms / 4.5 GiB | 72 ms / 4.5 GiB | 2.51x |
| 768^3 | 601 ms / 1.4 GiB | 229 ms / 15.2 GiB | 246 ms / 15.2 GiB | 2.62x |
| 1024^3 | 1.48 s / 1.4 GiB | 544 ms / 34.0 GiB | 583 ms / 34.0 GiB | 2.73x |
| 1536^3 | 4.83 s / 1.4 GiB | OOM | OOM | - |

3D attention:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 4 ms / 66 MiB | 2 ms / 72 MiB | 7 ms / 72 MiB | 2.27x |
| 256^3 | 21 ms / 549 MiB | 8 ms / 576 MiB | 10 ms / 576 MiB | 2.52x |
| 512^3 | 170 ms / 1.4 GiB | 68 ms / 4.5 GiB | 73 ms / 4.5 GiB | 2.50x |
| 768^3 | 604 ms / 1.4 GiB | 230 ms / 15.2 GiB | 246 ms / 15.2 GiB | 2.63x |
| 1024^3 | 1.49 s / 1.4 GiB | 545 ms / 34.0 GiB | 585 ms / 34.0 GiB | 2.73x |
| 1536^3 | 4.88 s / 1.4 GiB | OOM | OOM | - |
