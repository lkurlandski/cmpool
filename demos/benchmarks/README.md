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

NVIDIA L40S (45 GiB), torch 2.15.0, cmpool 0.1.0, batch 4, bf16 autocast, one free GPU per
run (no other process on it at the start or end). cmpool uses its default tiles: 2^20 input elements per sample
in 1D, 2048^2 in 2D, 384^3 in 3D. Cases:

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

- **Memory is flat for cmpool**: 106-126 MiB in 1D, 416-624 MiB in 2D, 1.8-2.7 GiB in 3D once
  an input spans a full tile. Naive and checkpointing grow with the input and run out of memory
  at 2G positions (1D), 32768^2 (2D) and 1536^3 (3D), where cmpool still runs.
- **Time at the largest size naive fits** (cmpool time / naive time; below 1 means cmpool is
  faster):

  | | max | top-4 | mean | attention |
  |---|---|---|---|---|
  | 1D, 1G | 1.16x | 1.21x | 3.54x | 3.08x |
  | 2D, 16384^2 | 0.58x | 0.57x | 1.77x | 1.75x |
  | 3D, 1024^3 | 0.88x | 1.03x | 2.58x | 2.45x |

  cmpool buys memory with time, and how much time depends on the body. Max and top-k skip the
  full backward, so they win when the body's backward is expensive next to cmpool's overhead
  (copying tiles from the host, per-tile work): in 2D they take under 0.6x naive's time, in 3D
  about the same as naive, and in 1D they are faster from 16M to 64M positions (0.55-0.66x).
  The 1D body is a single cheap conv, so at 256M and beyond cmpool is 1.2x slower. Mean and
  attention run each tile's forward twice (per-tile checkpointing) and take 1.7-3.5x naive's
  time at the largest sizes. On small inputs cmpool is slower than naive for every op, and its
  fixed memory can exceed naive's (max and top-4 at 1M in 1D, up to 2048^2 in 2D and below
  512^3 in 3D).
- **Per-layer checkpointing saves almost no memory** for these bodies: each layer still holds
  its full input and output, and the first layers' outputs dominate.
- **The body decides the speed.** A body with an expensive backward (e.g. a byte
  `nn.Embedding` in front, as in MalConv) makes naive much slower and cmpool's max relatively
  faster; these bodies are kept cheap and data-independent so the numbers measure cmpool.
- Naive 1D at 64M is off the trend (more memory and time than 4x its 16M point would give);
  cuDNN may pick a different algorithm at that size.

### Inference

`--inference` times the forward pass and the head under `no_grad`, without the backward pass
(`results/inference/`, cmpool and naive only). Same GPU, settings and cases as above, 2D and 3D.

| | max | mean |
|---|---|---|
| 2D, 16384^2 | 294 ms vs 355 ms (0.83x) | 265 ms vs 355 ms (0.75x) |
| 3D, 1024^3 | 460 ms vs 449 ms (1.02x) | 489 ms vs 449 ms (1.09x) |

Without gradients, every op runs the body over the input once, so max and mean cost about the
same, and both are close to naive on large inputs. Naive still runs out of memory at 32768^2 and
1536^3: its peak is the input and the first layers' outputs, which inference keeps too. cmpool's
peak is 512-608 MiB in 2D and 2.4-2.7 GiB in 3D once an input spans a full tile, more than in
training for mean, since the next tile's input is copied to the device while the current one runs.
The first 3D mean run was up to 2.3x slower at some sizes, and one 2D mean run stalled at
32768^2, both while the machine was loaded; the reruns kept here match max.

### Tile size

The default tile is the smallest power-of-two side (or 384 in 3D) within 1.2x of the fastest
tile, for both max and mean, on these bodies (the padded 2D body included): most of the speed
at a fraction of the memory. Sweep (cmpool only, `results/tiles/`), time per step / peak
memory:

| 1D tile | max, 256M | mean, 256M |
|---|---|---|
| 2^19 | 343 ms / 63 MiB | 858 ms / 59 MiB |
| **2^20 (default)** | 218 ms / 124 MiB | 631 ms / 107 MiB |
| 2^22 | 192 ms / 490 MiB | 644 ms / 419 MiB |
| 2^24 | 204 ms / 1.9 GiB | 683 ms / 1.6 GiB |

| 2D tile | max, 16384^2 | mean, 16384^2 | padded max, 16384^2 | padded mean, 16384^2 |
|---|---|---|---|---|
| 1024 | 274 ms / 154 MiB | 982 ms / 104 MiB | 372 ms / 154 MiB | 1.06 s / 104 MiB |
| **2048 (default)** | 281 ms / 616 MiB | 900 ms / 416 MiB | 285 ms / 616 MiB | 940 ms / 416 MiB |
| 4096 | 308 ms / 2.4 GiB | 925 ms / 1.6 GiB | - | - |

| 3D tile | max, 1024^3 | mean, 1024^3 |
|---|---|---|
| 256 | 616 ms / 796 MiB | 1.63 s / 550 MiB |
| **384 (default)** | 471 ms / 2.7 GiB | 1.35 s / 1.8 GiB |
| 512 | 495 ms / 6.4 GiB | 1.37 s / 4.4 GiB |

In 2D, 1024^2 is as fast for the unpadded body but 1.3x the fastest for the padded body at
16384^2 (and 2.4x at 8192^2): a padded body runs through its traced graph, which costs per
tile. In 3D, 256^3 is 1.31x the fastest, and 512^3 is no faster than 384^3 at 2.4x the memory.

### Padded bodies

`conv2d-padded` is the 2D body with `padding=1` on its three 3x3 convs, run with `traced=True`;
`--traced` runs the unpadded body through the traced graph too. cmpool only (`results/padded/`).
Peak memory was the same for all three (607-616 MiB for max, 416 MiB for mean).

| op, side | unpadded | unpadded, traced | padded, traced |
|---|---|---|---|
| max, 4096^2 | 37 ms | 41 ms | 39 ms |
| max, 8192^2 | 79 ms | 94 ms | 82 ms |
| max, 16384^2 | 293 ms | 283 ms | 297 ms |
| mean, 4096^2 | 73 ms | 78 ms | 90 ms |
| mean, 8192^2 | 246 ms | 224 ms | 265 ms |
| mean, 16384^2 | 884 ms | 876 ms | 961 ms |

Running the traced graph costs nothing beyond run-to-run noise at this tile size. Padding
costs up to about 10% on large inputs (the masks before each padded op and a few more outputs
per tile).

### Caveats

- Steps under ~20 ms vary by up to 3x between runs; medians of 5 steps.
- The machine was shared: other jobs loaded its CPUs and host memory, and cmpool, which
  copies tiles from host memory, feels that more than naive. Large-input times vary by about
  10-20% between runs (2D max at 16384^2 with the same tile: 272-332 ms).
- The input is float16, 2 bytes per element. With a smaller input type (e.g. uint8 images)
  cmpool copies fewer bytes per tile from host memory, so it is likely faster than shown here.

### All numbers

Time / peak memory per training step.

1D max:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1M | 4 ms / 114 MiB | 2 ms / 106 MiB | 2 ms / 106 MiB | 1.89x |
| 4M | 7 ms / 124 MiB | 6 ms / 418 MiB | 6 ms / 418 MiB | 1.15x |
| 16M | 17 ms / 124 MiB | 25 ms / 1.6 GiB | 25 ms / 1.6 GiB | 0.66x |
| 64M | 56 ms / 124 MiB | 101 ms / 6.5 GiB | 102 ms / 6.5 GiB | 0.55x |
| 256M | 217 ms / 124 MiB | 178 ms / 10.0 GiB | 177 ms / 10.0 GiB | 1.23x |
| 1G | 863 ms / 124 MiB | 744 ms / 40.0 GiB | 741 ms / 40.0 GiB | 1.16x |
| 2G | 1.72 s / 124 MiB | OOM | OOM | - |

1D top-4:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1M | 3 ms / 114 MiB | 2 ms / 106 MiB | 2 ms / 106 MiB | 2.00x |
| 4M | 6 ms / 126 MiB | 6 ms / 418 MiB | 6 ms / 418 MiB | 1.03x |
| 16M | 16 ms / 126 MiB | 25 ms / 1.6 GiB | 25 ms / 1.6 GiB | 0.66x |
| 64M | 57 ms / 126 MiB | 100 ms / 6.5 GiB | 100 ms / 6.5 GiB | 0.57x |
| 256M | 218 ms / 126 MiB | 171 ms / 10.0 GiB | 171 ms / 10.0 GiB | 1.28x |
| 1G | 867 ms / 126 MiB | 718 ms / 40.0 GiB | 716 ms / 40.0 GiB | 1.21x |
| 2G | 1.73 s / 126 MiB | OOM | OOM | - |

1D mean:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1M | 3 ms / 106 MiB | 2 ms / 106 MiB | 2 ms / 106 MiB | 1.87x |
| 4M | 18 ms / 107 MiB | 6 ms / 418 MiB | 6 ms / 418 MiB | 3.06x |
| 16M | 44 ms / 107 MiB | 25 ms / 1.6 GiB | 25 ms / 1.6 GiB | 1.76x |
| 64M | 166 ms / 107 MiB | 99 ms / 6.5 GiB | 99 ms / 6.5 GiB | 1.67x |
| 256M | 632 ms / 107 MiB | 169 ms / 10.0 GiB | 169 ms / 10.0 GiB | 3.73x |
| 1G | 2.51 s / 108 MiB | 710 ms / 40.0 GiB | 709 ms / 40.0 GiB | 3.54x |
| 2G | 5.10 s / 110 MiB | OOM | OOM | - |

1D attention:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1M | 4 ms / 106 MiB | 3 ms / 106 MiB | 4 ms / 106 MiB | 1.52x |
| 4M | 18 ms / 107 MiB | 6 ms / 418 MiB | 6 ms / 418 MiB | 2.95x |
| 16M | 56 ms / 107 MiB | 26 ms / 1.6 GiB | 26 ms / 1.6 GiB | 2.19x |
| 64M | 184 ms / 107 MiB | 102 ms / 6.5 GiB | 102 ms / 6.5 GiB | 1.81x |
| 256M | 697 ms / 107 MiB | 183 ms / 10.0 GiB | 183 ms / 10.0 GiB | 3.81x |
| 1G | 2.62 s / 109 MiB | 852 ms / 40.0 GiB | 851 ms / 40.0 GiB | 3.08x |
| 2G | 5.33 s / 112 MiB | OOM | OOM | - |

2D max:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1024^2 | 8 ms / 128 MiB | 2 ms / 104 MiB | 8 ms / 147 MiB | 3.61x |
| 2048^2 | 18 ms / 512 MiB | 8 ms / 416 MiB | 10 ms / 449 MiB | 2.34x |
| 4096^2 | 37 ms / 608 MiB | 30 ms / 1.6 GiB | 34 ms / 1.8 GiB | 1.22x |
| 8192^2 | 79 ms / 616 MiB | 124 ms / 6.5 GiB | 132 ms / 7.0 GiB | 0.64x |
| 16384^2 | 293 ms / 616 MiB | 506 ms / 26.0 GiB | 536 ms / 26.5 GiB | 0.58x |

2D top-4:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1024^2 | 9 ms / 128 MiB | 4 ms / 104 MiB | 6 ms / 147 MiB | 2.54x |
| 2048^2 | 17 ms / 512 MiB | 8 ms / 416 MiB | 9 ms / 449 MiB | 2.27x |
| 4096^2 | 36 ms / 608 MiB | 30 ms / 1.6 GiB | 32 ms / 1.8 GiB | 1.22x |
| 8192^2 | 97 ms / 624 MiB | 123 ms / 6.5 GiB | 130 ms / 7.0 GiB | 0.79x |
| 16384^2 | 287 ms / 624 MiB | 500 ms / 26.0 GiB | 530 ms / 26.5 GiB | 0.57x |

2D mean:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1024^2 | 16 ms / 104 MiB | 2 ms / 104 MiB | 4 ms / 147 MiB | 6.61x |
| 2048^2 | 28 ms / 416 MiB | 8 ms / 416 MiB | 8 ms / 449 MiB | 3.72x |
| 4096^2 | 73 ms / 416 MiB | 30 ms / 1.6 GiB | 31 ms / 1.8 GiB | 2.47x |
| 8192^2 | 246 ms / 416 MiB | 122 ms / 6.5 GiB | 130 ms / 7.0 GiB | 2.02x |
| 16384^2 | 884 ms / 416 MiB | 499 ms / 26.0 GiB | 528 ms / 26.5 GiB | 1.77x |

2D attention:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1024^2 | 22 ms / 104 MiB | 5 ms / 104 MiB | 12 ms / 147 MiB | 4.52x |
| 2048^2 | 29 ms / 416 MiB | 7 ms / 416 MiB | 9 ms / 449 MiB | 4.01x |
| 4096^2 | 86 ms / 416 MiB | 30 ms / 1.6 GiB | 32 ms / 1.8 GiB | 2.86x |
| 8192^2 | 233 ms / 416 MiB | 124 ms / 6.5 GiB | 132 ms / 7.0 GiB | 1.87x |
| 16384^2 | 913 ms / 416 MiB | 521 ms / 26.0 GiB | 549 ms / 26.5 GiB | 1.75x |

3D max:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 24 ms / 476 MiB | 3 ms / 72 MiB | 7 ms / 72 MiB | 8.66x |
| 256^3 | 35 ms / 672 MiB | 8 ms / 576 MiB | 10 ms / 576 MiB | 4.26x |
| 512^3 | 84 ms / 2.4 GiB | 68 ms / 4.5 GiB | 73 ms / 4.5 GiB | 1.24x |
| 768^3 | 276 ms / 2.7 GiB | 230 ms / 15.2 GiB | 247 ms / 15.2 GiB | 1.20x |
| 1024^3 | 482 ms / 2.7 GiB | 546 ms / 34.0 GiB | 585 ms / 34.0 GiB | 0.88x |

3D top-4:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 68 ms / 1.9 GiB | 1 ms / 72 MiB | 5 ms / 72 MiB | 47.94x |
| 256^3 | 74 ms / 1.9 GiB | 13 ms / 576 MiB | 9 ms / 576 MiB | 5.75x |
| 512^3 | 145 ms / 2.4 GiB | 68 ms / 4.5 GiB | 73 ms / 4.5 GiB | 2.14x |
| 768^3 | 276 ms / 2.7 GiB | 230 ms / 15.2 GiB | 247 ms / 15.2 GiB | 1.20x |
| 1024^3 | 562 ms / 2.7 GiB | 546 ms / 34.0 GiB | 584 ms / 34.0 GiB | 1.03x |

3D mean:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 17 ms / 66 MiB | 2 ms / 72 MiB | 6 ms / 72 MiB | 8.32x |
| 256^3 | 28 ms / 549 MiB | 8 ms / 576 MiB | 9 ms / 576 MiB | 3.42x |
| 512^3 | 177 ms / 1.8 GiB | 68 ms / 4.5 GiB | 73 ms / 4.5 GiB | 2.61x |
| 768^3 | 612 ms / 1.8 GiB | 230 ms / 15.2 GiB | 246 ms / 15.2 GiB | 2.66x |
| 1024^3 | 1.41 s / 1.8 GiB | 545 ms / 34.0 GiB | 584 ms / 34.0 GiB | 2.58x |

3D attention:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 23 ms / 66 MiB | 4 ms / 72 MiB | 10 ms / 72 MiB | 5.69x |
| 256^3 | 29 ms / 549 MiB | 9 ms / 576 MiB | 14 ms / 576 MiB | 3.17x |
| 512^3 | 174 ms / 1.8 GiB | 68 ms / 4.5 GiB | 73 ms / 4.5 GiB | 2.56x |
| 768^3 | 624 ms / 1.8 GiB | 231 ms / 15.2 GiB | 248 ms / 15.2 GiB | 2.70x |
| 1024^3 | 1.34 s / 1.8 GiB | 548 ms / 34.0 GiB | 587 ms / 34.0 GiB | 2.45x |
