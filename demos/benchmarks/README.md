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

`multi_gpu.py` measures the speedup from splitting each input's tiles over GPUs with
`process_group`, for pinned and memory-mapped input. Its raw data, for one and two GPUs on a busy
machine, is in `results/multi-gpu.jsonl`.

## Results (December 2026)

NVIDIA L40S (45 GiB), torch 2.15.0, cmpool 0.2.0, batch 4, bf16 autocast, input in pinned host
memory, all runs one after another on one GPU with nothing else running on the machine. cmpool
uses its default tiles: 2^20 input elements per sample in 1D, 2048^2 in 2D, 384^3 in 3D. Cases:

- `gated1d`: one input channel, a gated conv to 128 channels (conv to 256, `a * sigmoid(b)`),
  R = S = 512, as in Raff et al. 2021 without the byte embedding.
- `conv2d`: 3 input channels, four strided convs with GELU (16, 32, 64, 64 channels), R = 60,
  S = 16.
- `conv3d`: the same body in 3D, one input channel.

Raw data: `results/*.json`.

![1D](results/gated1d.png)
![2D](results/conv2d.png)
![3D](results/conv3d.png)

### Findings

- **Memory is flat for cmpool**: 106-122 MiB in 1D, 416-608 MiB in 2D, 1.8-2.7 GiB in 3D once
  an input spans a full tile. Naive and checkpointing grow with the input and run out of memory
  at 2G positions (1D), 32768^2 (2D) and 1536^3 (3D), where cmpool still runs.
- **Time at the largest size naive fits** (cmpool time / naive time; below 1 means cmpool is
  faster):

  | | max | top-4 | mean | attention |
  |---|---|---|---|---|
  | 1D, 1G | 1.14x | 1.20x | 2.65x | 2.42x |
  | 2D, 16384^2 | 0.57x | 0.58x | 1.14x | 1.10x |
  | 3D, 1024^3 | 0.83x | 0.92x | 1.59x | 1.58x |

  cmpool buys memory with time, and how much time depends on the body. Max and top-k skip the
  full backward, so they win when the body's backward is expensive next to cmpool's overhead
  (copying tiles from the host, per-tile work): in 2D they take under 0.6x naive's time, in 3D
  0.8-0.9x, and in 1D they are faster from 16M to 64M positions (0.56-0.68x). The 1D body is a
  single cheap conv, so at 256M and beyond cmpool is 1.1-1.3x slower. Mean and attention run
  each tile's forward twice (per-tile checkpointing) and take 1.1x naive's time in 2D, 1.6x in
  3D and 2.4-2.7x in 1D at the largest sizes. On small inputs cmpool is slower than naive for
  every op, and its fixed memory can exceed naive's (max and top-4 at 1M in 1D, up to 2048^2 in
  2D and below 512^3 in 3D).
- **Very wide rows copy slower.** At 32768^2, cmpool takes about 9x its 16384^2 time for 4x the
  input. A tile's rows lie one input row apart in host memory, 64 KiB at that width, and on this
  machine copies with rows more than 32 KiB apart ran at 11-16 GiB/s instead of 25 GiB/s.
- **Per-layer checkpointing saves almost no memory** for these bodies: each layer still holds
  its full input and output, and the first layers' outputs dominate.
- **The body decides the speed.** A body with an expensive backward (e.g. a byte
  `nn.Embedding` in front, as in MalConv) makes naive much slower and cmpool's max relatively
  faster; these bodies are kept cheap and data-independent so the numbers measure cmpool.
- Naive 1D at 256M is off the trend (less memory and time than 4x its 64M point); cuDNN may
  pick a different algorithm at that size.

### Inference

`--inference` times the forward pass and the head under `no_grad`, without the backward pass
(`results/inference/`, cmpool and naive only). Same GPU, settings and cases as above.

| | max | mean |
|---|---|---|
| 1D, 1G | 853 ms vs 535 ms (1.59x) | 743 ms vs 535 ms (1.39x) |
| 2D, 16384^2 | 284 ms vs 355 ms (0.80x) | 281 ms vs 355 ms (0.79x) |
| 3D, 1024^3 | 450 ms vs 449 ms (1.00x) | 501 ms vs 449 ms (1.12x) |

Without gradients, every op runs the body over the input once, so max and mean cost about the
same, and both are close to naive on large 2D and 3D inputs. Naive still runs out of memory at
2G, 32768^2 and 1536^3: its peak is the input and the first layers' outputs, which inference
keeps too. cmpool's peak is 114-126 MiB in 1D, 512-608 MiB in 2D and 2.4-2.7 GiB in 3D once an
input spans a full tile, more than in training for mean, since the next tile's input is copied
to the device while the current one runs.

### Tile size

The default tile is the smallest power-of-two side (or 384 in 3D) within 1.2x of the fastest
tile, for both max and mean, on these bodies (the padded 2D body included): most of the speed
at a fraction of the memory. Sweep (cmpool only, `results/tiles/`), time per step / peak
memory:

| 1D tile | max, 256M | mean, 256M |
|---|---|---|
| 2^19 | 347 ms / 62 MiB | 696 ms / 59 MiB |
| **2^20 (default)** | 216 ms / 122 MiB | 471 ms / 107 MiB |
| 2^22 | 195 ms / 482 MiB | 491 ms / 419 MiB |
| 2^24 | 204 ms / 1.9 GiB | 529 ms / 1.6 GiB |

| 2D tile | max, 16384^2 | mean, 16384^2 | padded max, 16384^2 | padded mean, 16384^2 |
|---|---|---|---|---|
| 1024 | 330 ms / 152 MiB | 677 ms / 104 MiB | 337 ms / 152 MiB | 794 ms / 104 MiB |
| **2048 (default)** | 285 ms / 608 MiB | 567 ms / 416 MiB | 291 ms / 608 MiB | 575 ms / 416 MiB |
| 3072 | 266 ms / 1.3 GiB | 530 ms / 935 MiB | 272 ms / 1.3 GiB | 574 ms / 936 MiB |

| 3D tile | max, 1024^3 | mean, 1024^3 |
|---|---|---|
| 256 | 590 ms / 794 MiB | 1.13 s / 550 MiB |
| **384 (default)** | 457 ms / 2.7 GiB | 863 ms / 1.8 GiB |
| 512 | 537 ms / 6.3 GiB | 908 ms / 4.4 GiB |

In 2D, 1024^2 takes 1.2-1.4x the time of the fastest tile, 2048^2 at most 1.07x. In 3D, 256^3
takes 1.3x the time of 384^3, and 512^3 is no faster at 2.3x the memory.

### Padded bodies

`conv2d-padded` is the 2D body with `padding=1` on its three 3x3 convs, run with `traced=True`;
`--traced` runs the unpadded body through the traced graph too. cmpool only (`results/padded/`;
the unpadded column is from the main results). Peak memory was the same for all three (607-608
MiB for max, 416 MiB for mean).

| op, side | unpadded | unpadded, traced | padded, traced |
|---|---|---|---|
| max, 4096^2 | 24 ms | 23 ms | 25 ms |
| max, 8192^2 | 75 ms | 75 ms | 78 ms |
| max, 16384^2 | 287 ms | 286 ms | 291 ms |
| mean, 4096^2 | 43 ms | 39 ms | 44 ms |
| mean, 8192^2 | 142 ms | 142 ms | 145 ms |
| mean, 16384^2 | 568 ms | 567 ms | 575 ms |

Running the traced graph costs nothing beyond run-to-run noise at this tile size. Padding
costs a few percent at most (the masks before each padded op and a few more outputs per tile).

### Caveats

- Steps under ~20 ms vary by up to 2x between runs; medians of 5 steps. Larger steps repeated
  within about 1% in spot checks.
- The input is pinned. cmpool copies tiles of pinned input straight to the GPU; any other host
  input is gathered on the CPU first, which was 2-7x slower and varied with CPU load and thread
  placement in our tests, and cmpool warns about it.
- The input is float16, 2 bytes per element. With a smaller input type (e.g. uint8 images)
  cmpool copies fewer bytes per tile from host memory, so it is likely faster than shown here.

### All numbers

Time / peak memory per training step.

1D max:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1M | 3 ms / 114 MiB | 2 ms / 106 MiB | 2 ms / 106 MiB | 1.96x |
| 4M | 6 ms / 122 MiB | 6 ms / 418 MiB | 6 ms / 418 MiB | 0.96x |
| 16M | 17 ms / 122 MiB | 25 ms / 1.6 GiB | 25 ms / 1.6 GiB | 0.66x |
| 64M | 57 ms / 122 MiB | 101 ms / 6.5 GiB | 102 ms / 6.5 GiB | 0.56x |
| 256M | 217 ms / 122 MiB | 178 ms / 10.0 GiB | 178 ms / 10.0 GiB | 1.22x |
| 1G | 855 ms / 122 MiB | 747 ms / 40.0 GiB | 748 ms / 40.0 GiB | 1.14x |
| 2G | 1.71 s / 122 MiB | OOM | OOM | - |

1D top-4:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1M | 3 ms / 114 MiB | 2 ms / 106 MiB | 2 ms / 106 MiB | 1.82x |
| 4M | 6 ms / 122 MiB | 6 ms / 418 MiB | 6 ms / 418 MiB | 0.99x |
| 16M | 17 ms / 122 MiB | 25 ms / 1.6 GiB | 25 ms / 1.6 GiB | 0.68x |
| 64M | 57 ms / 122 MiB | 100 ms / 6.5 GiB | 100 ms / 6.5 GiB | 0.57x |
| 256M | 219 ms / 122 MiB | 172 ms / 10.0 GiB | 171 ms / 10.0 GiB | 1.28x |
| 1G | 865 ms / 122 MiB | 721 ms / 40.0 GiB | 721 ms / 40.0 GiB | 1.20x |
| 2G | 1.73 s / 122 MiB | OOM | OOM | - |

1D mean:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1M | 4 ms / 106 MiB | 2 ms / 106 MiB | 2 ms / 106 MiB | 2.09x |
| 4M | 17 ms / 107 MiB | 6 ms / 418 MiB | 6 ms / 418 MiB | 2.66x |
| 16M | 44 ms / 107 MiB | 25 ms / 1.6 GiB | 25 ms / 1.6 GiB | 1.72x |
| 64M | 120 ms / 107 MiB | 101 ms / 6.5 GiB | 100 ms / 6.5 GiB | 1.18x |
| 256M | 472 ms / 107 MiB | 170 ms / 10.0 GiB | 170 ms / 10.0 GiB | 2.78x |
| 1G | 1.89 s / 108 MiB | 713 ms / 40.0 GiB | 714 ms / 40.0 GiB | 2.65x |
| 2G | 3.81 s / 110 MiB | OOM | OOM | - |

1D attention:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1M | 4 ms / 106 MiB | 2 ms / 106 MiB | 4 ms / 106 MiB | 2.15x |
| 4M | 14 ms / 107 MiB | 6 ms / 418 MiB | 6 ms / 418 MiB | 2.35x |
| 16M | 51 ms / 107 MiB | 26 ms / 1.6 GiB | 26 ms / 1.6 GiB | 1.97x |
| 64M | 145 ms / 107 MiB | 104 ms / 6.5 GiB | 104 ms / 6.5 GiB | 1.40x |
| 256M | 498 ms / 107 MiB | 184 ms / 10.0 GiB | 184 ms / 10.0 GiB | 2.71x |
| 1G | 2.06 s / 109 MiB | 854 ms / 40.0 GiB | 856 ms / 40.0 GiB | 2.42x |
| 2G | 4.06 s / 112 MiB | OOM | OOM | - |

2D max:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1024^2 | 7 ms / 128 MiB | 3 ms / 104 MiB | 6 ms / 147 MiB | 2.45x |
| 2048^2 | 12 ms / 512 MiB | 8 ms / 416 MiB | 9 ms / 449 MiB | 1.54x |
| 4096^2 | 24 ms / 608 MiB | 30 ms / 1.6 GiB | 32 ms / 1.8 GiB | 0.79x |
| 8192^2 | 75 ms / 608 MiB | 125 ms / 6.5 GiB | 132 ms / 7.0 GiB | 0.60x |
| 16384^2 | 287 ms / 608 MiB | 504 ms / 26.0 GiB | 536 ms / 26.5 GiB | 0.57x |
| 32768^2 | 2.57 s / 608 MiB | OOM | OOM | - |

2D top-4:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1024^2 | 7 ms / 128 MiB | 2 ms / 104 MiB | 5 ms / 147 MiB | 2.91x |
| 2048^2 | 11 ms / 512 MiB | 7 ms / 416 MiB | 8 ms / 449 MiB | 1.48x |
| 4096^2 | 25 ms / 608 MiB | 30 ms / 1.6 GiB | 32 ms / 1.8 GiB | 0.84x |
| 8192^2 | 77 ms / 608 MiB | 123 ms / 6.5 GiB | 130 ms / 7.0 GiB | 0.63x |
| 16384^2 | 290 ms / 608 MiB | 498 ms / 26.0 GiB | 527 ms / 26.5 GiB | 0.58x |
| 32768^2 | 2.66 s / 608 MiB | OOM | OOM | - |

2D mean:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1024^2 | 6 ms / 104 MiB | 3 ms / 104 MiB | 6 ms / 147 MiB | 2.55x |
| 2048^2 | 12 ms / 416 MiB | 7 ms / 416 MiB | 8 ms / 449 MiB | 1.68x |
| 4096^2 | 43 ms / 416 MiB | 30 ms / 1.6 GiB | 32 ms / 1.8 GiB | 1.44x |
| 8192^2 | 142 ms / 416 MiB | 123 ms / 6.5 GiB | 130 ms / 7.0 GiB | 1.16x |
| 16384^2 | 568 ms / 416 MiB | 496 ms / 26.0 GiB | 528 ms / 26.5 GiB | 1.14x |
| 32768^2 | 5.16 s / 416 MiB | OOM | OOM | - |

2D attention:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1024^2 | 7 ms / 104 MiB | 3 ms / 104 MiB | 8 ms / 147 MiB | 2.00x |
| 2048^2 | 13 ms / 416 MiB | 8 ms / 416 MiB | 11 ms / 449 MiB | 1.73x |
| 4096^2 | 46 ms / 416 MiB | 30 ms / 1.6 GiB | 32 ms / 1.8 GiB | 1.53x |
| 8192^2 | 142 ms / 416 MiB | 125 ms / 6.5 GiB | 132 ms / 7.0 GiB | 1.14x |
| 16384^2 | 570 ms / 416 MiB | 519 ms / 26.0 GiB | 551 ms / 26.5 GiB | 1.10x |
| 32768^2 | 5.18 s / 417 MiB | OOM | OOM | - |

3D max:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 17 ms / 476 MiB | 2 ms / 72 MiB | 7 ms / 72 MiB | 7.17x |
| 256^3 | 25 ms / 672 MiB | 8 ms / 576 MiB | 9 ms / 576 MiB | 3.12x |
| 512^3 | 76 ms / 2.4 GiB | 68 ms / 4.5 GiB | 73 ms / 4.5 GiB | 1.13x |
| 768^3 | 227 ms / 2.7 GiB | 230 ms / 15.2 GiB | 247 ms / 15.2 GiB | 0.99x |
| 1024^3 | 452 ms / 2.7 GiB | 544 ms / 34.0 GiB | 583 ms / 34.0 GiB | 0.83x |
| 1536^3 | 1.77 s / 2.7 GiB | OOM | OOM | - |

3D top-4:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 50 ms / 1.9 GiB | 3 ms / 72 MiB | 8 ms / 72 MiB | 17.98x |
| 256^3 | 65 ms / 1.9 GiB | 8 ms / 576 MiB | 9 ms / 576 MiB | 7.96x |
| 512^3 | 126 ms / 2.4 GiB | 68 ms / 4.5 GiB | 73 ms / 4.5 GiB | 1.86x |
| 768^3 | 272 ms / 2.7 GiB | 229 ms / 15.2 GiB | 246 ms / 15.2 GiB | 1.19x |
| 1024^3 | 499 ms / 2.7 GiB | 543 ms / 34.0 GiB | 583 ms / 34.0 GiB | 0.92x |
| 1536^3 | 2.02 s / 2.7 GiB | OOM | OOM | - |

3D mean:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 4 ms / 66 MiB | 2 ms / 72 MiB | 5 ms / 72 MiB | 2.73x |
| 256^3 | 14 ms / 549 MiB | 8 ms / 576 MiB | 9 ms / 576 MiB | 1.71x |
| 512^3 | 119 ms / 1.8 GiB | 68 ms / 4.5 GiB | 73 ms / 4.5 GiB | 1.76x |
| 768^3 | 420 ms / 1.8 GiB | 230 ms / 15.2 GiB | 246 ms / 15.2 GiB | 1.83x |
| 1024^3 | 863 ms / 1.8 GiB | 542 ms / 34.0 GiB | 583 ms / 34.0 GiB | 1.59x |
| 1536^3 | 3.20 s / 1.8 GiB | OOM | OOM | - |

3D attention:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 7 ms / 66 MiB | 3 ms / 72 MiB | 7 ms / 72 MiB | 1.97x |
| 256^3 | 15 ms / 549 MiB | 9 ms / 576 MiB | 11 ms / 576 MiB | 1.74x |
| 512^3 | 120 ms / 1.8 GiB | 68 ms / 4.5 GiB | 73 ms / 4.5 GiB | 1.76x |
| 768^3 | 420 ms / 1.8 GiB | 230 ms / 15.2 GiB | 247 ms / 15.2 GiB | 1.82x |
| 1024^3 | 862 ms / 1.8 GiB | 546 ms / 34.0 GiB | 586 ms / 34.0 GiB | 1.58x |
| 1536^3 | 3.20 s / 1.8 GiB | OOM | OOM | - |
