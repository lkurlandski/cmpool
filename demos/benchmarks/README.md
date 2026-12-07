# Benchmarks

`bench.py` measures one training step (forward, a linear head, a sum loss, backward; no
optimizer) as input size grows, for three ways to pool a body over a large input. All three
start from the same uint8 input in pinned host memory:

- **cmpool**: `cmpool.MaxPool` (max, top-4) or `cmpool.Reduce` (mean, attention), default tiles.
- **naive**: copy the whole input to the GPU, run the body, pool.
- **per-layer checkpointing**: as naive, with the body under `checkpoint_sequential`, one
  segment per layer.

Time is the median of 5 steps after 2 warmup steps; memory is the step's peak device memory
above what was allocated before it. A method that runs out of memory skips the larger sizes.
The script runs on one free GPU (no other process, no load; D55).

```
uv run python demos/benchmarks/bench.py --case image2d --op mean --out results/image2d-mean.json
uv run --with matplotlib python demos/benchmarks/plot.py demos/benchmarks/results
```

## Results (December 2026)

NVIDIA L40S (45 GiB), torch 2.15.0, batch 4, bf16 autocast. Bodies: the 1D demo body (byte
embedding + gated conv, R = S = 512), the 2D demo body (4 strided convs, R = 60, S = 16) and
the same body in 3D with one input channel. Raw data: `results/*.json`.

![1D](results/seq1d-gated.png)
![2D](results/image2d.png)
![3D](results/volume3d.png)

### Findings

- **Memory is flat for cmpool** once an input spans a full tile: 175-229 MiB in 1D, 432-544 MiB
  in 2D, 1.4-1.9 GiB in 3D (smaller inputs use less). Naive and checkpointing
  grow with the input and run out of memory at 256M bytes (1D), 32768^2 (2D) and 1536^3 (3D),
  where cmpool still runs.
- **Time at the largest size naive fits** (cmpool time / naive time; below 1 means cmpool is
  faster):

  | | max | top-4 | mean | attention |
  |---|---|---|---|---|
  | 1D, 64M bytes | 0.13x | 0.13x | 0.53x | 0.54x |
  | 2D, 16384^2 | 0.38x | 0.43x | 1.64x | 1.59x |
  | 3D, 1024^3 | 0.70x | 0.81x | 2.65x | 2.64x |

  Max and top-4 are faster than naive on large inputs: their backward pass only touches the
  winners' windows, while naive backpropagates through the whole input. Mean and attention run
  each tile's forward twice (per-tile checkpointing) and are slower in 2D and 3D, where tile
  halos and host-side staging add to that. On small inputs cmpool is slower than naive (except
  1D max and top-4, faster at every size), e.g. 2D max up to 2048^2 and 3D max below 512^3, and
  its fixed memory can exceed naive's (2D up to 2048^2, 3D max up to 256^3, 3D top-4 below
  512^3): the library pays off once inputs are large.
- **Per-layer checkpointing saves almost no memory** for these bodies: each layer still holds
  its full input and output, and the first layers' outputs dominate. Checkpointing fewer,
  larger segments would differ in the constant but still grow with the input.

### Padded bodies (M9)

`image2d-padded` is the 2D body with `padding=1` on its three 3x3 convs, run with `traced=True`;
`--traced` runs the unpadded body through the traced graph too. cmpool only, bf16, batch 4, GPU 0,
2026-12-07 (raw data: `results/m9-*.json`). Time per training step; peak memory was the same for
all three (528-536 MiB for max, 432 MiB for mean).

| op, side | unpadded | unpadded, traced | padded, traced |
|---|---|---|---|
| max, 4096^2 | 19 ms | 26 ms | 20 ms |
| max, 8192^2 | 46 ms | 49 ms | 52 ms |
| max, 16384^2 | 161 ms | 163 ms | 175 ms |
| mean, 4096^2 | 46 ms | 47 ms | 58 ms |
| mean, 8192^2 | 169 ms | 169 ms | 183 ms |
| mean, 16384^2 | 664 ms | 664 ms | 702 ms |

Running the traced graph costs nothing measurable (the 4096^2 max difference is within this
run's noise for steps under ~20 ms). Padding costs 6-9% on large inputs (the masks before each
padded op and a few more outputs per tile); the body itself costs the same either way (naive:
418 vs 427 ms at 16384^2). The first measurement was 1.3-1.6x slower: each mask copied two small
constants from host memory, which synchronized the stream once per padded op per tile (fixed;
a GPU test checks that syncs do not grow with the number of tiles).

### Caveats

- The 2D and 3D cmpool rows were rerun on 2026-12-07 (commit c7627ed) with the default tiles
  (D56: 2048^2, 352^3) and the faster recompute window gather (M8b), on an idle GPU 0. The
  naive, checkpointing and 1D rows are from the first run (their code did not change); each
  JSON records both runs in `meta`.
- First run: GPU 0; the largest 2D/3D mean and attention sizes and the 3D top-4 1536^3 point
  were rerun on GPU 3 (same model) after another user's jobs made the first attempt unreliable.
  Its `busy_after` note about GPU 0 is a false positive: the end-of-run check then read the
  benchmark GPU's own utilization (fixed since).
- 2D timings vary by up to ~1.5x between runs (host-bound staging), and steps under ~20 ms by
  up to 3x (e.g. 3D mean at 128^3: 5-16 ms); medians of 5 steps.

### All numbers

Time / peak memory per training step.

1D max:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1M | 5 ms / 174 MiB | 7 ms / 650 MiB | 7 ms / 622 MiB | 0.70x |
| 4M | 10 ms / 175 MiB | 22 ms / 1.8 GiB | 22 ms / 1.8 GiB | 0.47x |
| 16M | 27 ms / 175 MiB | 101 ms / 7.0 GiB | 102 ms / 7.1 GiB | 0.27x |
| 64M | 91 ms / 175 MiB | 694 ms / 28.1 GiB | 698 ms / 28.3 GiB | 0.13x |
| 256M | 319 ms / 175 MiB | OOM | OOM | - |

1D top-4:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1M | 6 ms / 174 MiB | 7 ms / 650 MiB | 7 ms / 622 MiB | 0.86x |
| 4M | 11 ms / 176 MiB | 21 ms / 1.8 GiB | 22 ms / 1.8 GiB | 0.52x |
| 16M | 25 ms / 176 MiB | 101 ms / 7.0 GiB | 101 ms / 7.1 GiB | 0.25x |
| 64M | 92 ms / 176 MiB | 693 ms / 28.1 GiB | 696 ms / 28.3 GiB | 0.13x |
| 256M | 335 ms / 176 MiB | OOM | OOM | - |

1D mean:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1M | 7 ms / 229 MiB | 6 ms / 650 MiB | 7 ms / 622 MiB | 1.10x |
| 4M | 27 ms / 229 MiB | 21 ms / 1.8 GiB | 22 ms / 1.8 GiB | 1.23x |
| 16M | 95 ms / 229 MiB | 101 ms / 7.0 GiB | 102 ms / 7.1 GiB | 0.94x |
| 64M | 366 ms / 229 MiB | 691 ms / 28.1 GiB | 696 ms / 28.3 GiB | 0.53x |
| 256M | 1.42 s / 229 MiB | OOM | OOM | - |

1D attention:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1M | 9 ms / 229 MiB | 7 ms / 650 MiB | 8 ms / 622 MiB | 1.14x |
| 4M | 40 ms / 229 MiB | 22 ms / 1.8 GiB | 22 ms / 1.8 GiB | 1.86x |
| 16M | 97 ms / 229 MiB | 101 ms / 7.0 GiB | 102 ms / 7.1 GiB | 0.96x |
| 64M | 372 ms / 229 MiB | 694 ms / 28.1 GiB | 698 ms / 28.3 GiB | 0.54x |
| 256M | 1.48 s / 229 MiB | OOM | OOM | - |

2D max:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1024^2 | 4 ms / 120 MiB | 3 ms / 108 MiB | 6 ms / 147 MiB | 1.52x |
| 2048^2 | 11 ms / 480 MiB | 6 ms / 432 MiB | 8 ms / 449 MiB | 1.91x |
| 4096^2 | 22 ms / 528 MiB | 25 ms / 1.7 GiB | 27 ms / 1.8 GiB | 0.88x |
| 8192^2 | 45 ms / 536 MiB | 103 ms / 6.8 GiB | 111 ms / 7.0 GiB | 0.43x |
| 16384^2 | 161 ms / 536 MiB | 418 ms / 27.0 GiB | 448 ms / 27.0 GiB | 0.38x |
| 32768^2 | 630 ms / 536 MiB | OOM | OOM | - |

2D top-4:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1024^2 | 7 ms / 120 MiB | 3 ms / 108 MiB | 6 ms / 147 MiB | 2.67x |
| 2048^2 | 12 ms / 480 MiB | 6 ms / 432 MiB | 8 ms / 449 MiB | 2.08x |
| 4096^2 | 19 ms / 528 MiB | 25 ms / 1.7 GiB | 26 ms / 1.8 GiB | 0.77x |
| 8192^2 | 49 ms / 544 MiB | 102 ms / 6.8 GiB | 109 ms / 7.0 GiB | 0.49x |
| 16384^2 | 176 ms / 544 MiB | 411 ms / 27.0 GiB | 441 ms / 27.0 GiB | 0.43x |
| 32768^2 | 686 ms / 544 MiB | OOM | OOM | - |

2D mean:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1024^2 | 5 ms / 108 MiB | 2 ms / 108 MiB | 5 ms / 147 MiB | 2.43x |
| 2048^2 | 15 ms / 432 MiB | 6 ms / 432 MiB | 8 ms / 449 MiB | 2.56x |
| 4096^2 | 54 ms / 432 MiB | 24 ms / 1.7 GiB | 26 ms / 1.8 GiB | 2.20x |
| 8192^2 | 170 ms / 432 MiB | 101 ms / 6.8 GiB | 108 ms / 7.0 GiB | 1.68x |
| 16384^2 | 672 ms / 432 MiB | 410 ms / 27.0 GiB | 440 ms / 27.0 GiB | 1.64x |
| 32768^2 | 2.70 s / 432 MiB | OOM | OOM | - |

2D attention:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1024^2 | 15 ms / 108 MiB | 3 ms / 108 MiB | 7 ms / 147 MiB | 4.21x |
| 2048^2 | 20 ms / 432 MiB | 6 ms / 432 MiB | 10 ms / 449 MiB | 3.23x |
| 4096^2 | 54 ms / 432 MiB | 25 ms / 1.7 GiB | 27 ms / 1.8 GiB | 2.18x |
| 8192^2 | 178 ms / 432 MiB | 103 ms / 6.8 GiB | 111 ms / 7.0 GiB | 1.72x |
| 16384^2 | 687 ms / 432 MiB | 432 ms / 27.0 GiB | 463 ms / 27.0 GiB | 1.59x |
| 32768^2 | 2.76 s / 433 MiB | OOM | OOM | - |

3D max:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 15 ms / 475 MiB | 4 ms / 72 MiB | 9 ms / 72 MiB | 4.19x |
| 256^3 | 19 ms / 612 MiB | 6 ms / 576 MiB | 8 ms / 576 MiB | 2.95x |
| 512^3 | 54 ms / 1.7 GiB | 54 ms / 4.5 GiB | 58 ms / 4.5 GiB | 1.01x |
| 768^3 | 140 ms / 1.7 GiB | 182 ms / 15.2 GiB | 199 ms / 15.2 GiB | 0.77x |
| 1024^3 | 303 ms / 1.7 GiB | 431 ms / 36.0 GiB | 471 ms / 36.0 GiB | 0.70x |
| 1536^3 | 945 ms / 1.7 GiB | OOM | OOM | - |

3D top-4:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 52 ms / 1.9 GiB | 3 ms / 72 MiB | 8 ms / 72 MiB | 16.47x |
| 256^3 | 55 ms / 1.9 GiB | 9 ms / 576 MiB | 8 ms / 576 MiB | 5.84x |
| 512^3 | 94 ms / 1.9 GiB | 54 ms / 4.5 GiB | 58 ms / 4.5 GiB | 1.76x |
| 768^3 | 186 ms / 1.9 GiB | 182 ms / 15.2 GiB | 199 ms / 15.2 GiB | 1.02x |
| 1024^3 | 349 ms / 1.9 GiB | 429 ms / 36.0 GiB | 469 ms / 36.0 GiB | 0.81x |
| 1536^3 | 997 ms / 1.9 GiB | OOM | OOM | - |

3D mean:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 16 ms / 67 MiB | 2 ms / 72 MiB | 6 ms / 72 MiB | 6.64x |
| 256^3 | 21 ms / 550 MiB | 7 ms / 576 MiB | 9 ms / 576 MiB | 3.14x |
| 512^3 | 126 ms / 1.4 GiB | 54 ms / 4.5 GiB | 58 ms / 4.5 GiB | 2.35x |
| 768^3 | 459 ms / 1.4 GiB | 182 ms / 15.2 GiB | 198 ms / 15.2 GiB | 2.53x |
| 1024^3 | 1.14 s / 1.4 GiB | 429 ms / 36.0 GiB | 469 ms / 36.0 GiB | 2.65x |
| 1536^3 | 3.72 s / 1.4 GiB | OOM | OOM | - |

3D attention:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 12 ms / 67 MiB | 2 ms / 72 MiB | 7 ms / 72 MiB | 6.39x |
| 256^3 | 22 ms / 550 MiB | 6 ms / 576 MiB | 9 ms / 576 MiB | 3.39x |
| 512^3 | 126 ms / 1.4 GiB | 54 ms / 4.5 GiB | 59 ms / 4.5 GiB | 2.34x |
| 768^3 | 458 ms / 1.4 GiB | 182 ms / 15.2 GiB | 199 ms / 15.2 GiB | 2.52x |
| 1024^3 | 1.14 s / 1.4 GiB | 431 ms / 36.0 GiB | 471 ms / 36.0 GiB | 2.64x |
| 1536^3 | 3.72 s / 1.4 GiB | OOM | OOM | - |

