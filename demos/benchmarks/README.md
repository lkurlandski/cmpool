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

- **Memory is flat for cmpool** in every case: 175-229 MiB in 1D, 108-136 MiB in 2D, 551-676 MiB
  in 3D (1.9 GiB for 3D top-4), from the smallest input to the largest. Naive and checkpointing
  grow with the input and run out of memory at 256M bytes (1D), 32768^2 (2D) and 1536^3 (3D),
  where cmpool still runs.
- **Time at the largest size naive fits** (cmpool time / naive time; below 1 means cmpool is
  faster):

  | | max | top-4 | mean | attention |
  |---|---|---|---|---|
  | 1D, 64M bytes | 0.13x | 0.13x | 0.53x | 0.54x |
  | 2D, 16384^2 | 0.66x | 0.56x | 1.85x | 2.08x |
  | 3D, 1024^3 | 1.03x | 1.10x | 2.81x | 2.83x |

  Max and top-4 are faster than naive on large inputs: their backward pass only touches the
  winners' windows, while naive backpropagates through the whole input. Mean and attention run
  each tile's forward twice (per-tile checkpointing) and are slower in 2D and 3D, where tile
  halos and host-side staging add to that. On small inputs cmpool is slower than naive (except
  1D max and top-4, faster at every size), e.g. 2D max up to 2048^2 and 3D max up to 512^3, and
  its fixed memory can exceed naive's (3D up to 256^3; 3D top-4 below 512^3): the library pays
  off once inputs are large.
- **Per-layer checkpointing saves almost no memory** for these bodies: each layer still holds
  its full input and output, and the first layers' outputs dominate. Checkpointing fewer,
  larger segments would differ in the constant but still grow with the input.

### Caveats

- These runs used the earlier default tiles (D54: 1024^2 in 2D, 256^3 in 3D). The default is now
  the sweep's fastest tile (D56: 2048^2, 352^3), which should make 2D and 3D somewhat faster and
  use more memory (still flat); 1D is unchanged. 2D and 3D are to be rerun.
- Main runs used GPU 0; the largest 2D/3D mean and attention sizes and the 3D top-4 1536^3
  point were rerun on GPU 3 (same model) after another user's jobs made the first attempt
  unreliable. The main runs' JSON carries a `busy_after` note about GPU 0 that is a false
  positive: the end-of-run check then read the benchmark GPU's own utilization (fixed since).
- 2D timings vary by up to ~1.5x between runs (host-bound staging); medians of 5 steps.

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
| 1024^2 | 6 ms / 120 MiB | 3 ms / 108 MiB | 6 ms / 147 MiB | 2.33x |
| 2048^2 | 14 ms / 132 MiB | 6 ms / 432 MiB | 8 ms / 449 MiB | 2.35x |
| 4096^2 | 25 ms / 134 MiB | 25 ms / 1.7 GiB | 27 ms / 1.8 GiB | 1.00x |
| 8192^2 | 70 ms / 134 MiB | 103 ms / 6.8 GiB | 111 ms / 7.0 GiB | 0.67x |
| 16384^2 | 278 ms / 134 MiB | 418 ms / 27.0 GiB | 448 ms / 27.0 GiB | 0.66x |
| 32768^2 | 933 ms / 134 MiB | OOM | OOM | - |

2D top-4:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1024^2 | 10 ms / 120 MiB | 3 ms / 108 MiB | 6 ms / 147 MiB | 3.87x |
| 2048^2 | 15 ms / 132 MiB | 6 ms / 432 MiB | 8 ms / 449 MiB | 2.64x |
| 4096^2 | 27 ms / 136 MiB | 25 ms / 1.7 GiB | 26 ms / 1.8 GiB | 1.10x |
| 8192^2 | 70 ms / 136 MiB | 102 ms / 6.8 GiB | 109 ms / 7.0 GiB | 0.69x |
| 16384^2 | 229 ms / 136 MiB | 411 ms / 27.0 GiB | 441 ms / 27.0 GiB | 0.56x |
| 32768^2 | 1.18 s / 136 MiB | OOM | OOM | - |

2D mean:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1024^2 | 4 ms / 108 MiB | 2 ms / 108 MiB | 5 ms / 147 MiB | 2.00x |
| 2048^2 | 30 ms / 108 MiB | 6 ms / 432 MiB | 8 ms / 449 MiB | 5.19x |
| 4096^2 | 81 ms / 108 MiB | 24 ms / 1.7 GiB | 26 ms / 1.8 GiB | 3.30x |
| 8192^2 | 214 ms / 108 MiB | 101 ms / 6.8 GiB | 108 ms / 7.0 GiB | 2.12x |
| 16384^2 | 758 ms / 108 MiB | 410 ms / 27.0 GiB | 440 ms / 27.0 GiB | 1.85x |
| 32768^2 | 3.35 s / 109 MiB | OOM | OOM | - |

2D attention:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 1024^2 | 5 ms / 108 MiB | 3 ms / 108 MiB | 7 ms / 147 MiB | 1.35x |
| 2048^2 | 40 ms / 108 MiB | 6 ms / 432 MiB | 10 ms / 449 MiB | 6.60x |
| 4096^2 | 82 ms / 108 MiB | 25 ms / 1.7 GiB | 27 ms / 1.8 GiB | 3.31x |
| 8192^2 | 206 ms / 108 MiB | 103 ms / 6.8 GiB | 111 ms / 7.0 GiB | 1.99x |
| 16384^2 | 898 ms / 109 MiB | 432 ms / 27.0 GiB | 463 ms / 27.0 GiB | 2.08x |
| 32768^2 | 3.67 s / 110 MiB | OOM | OOM | - |

3D max:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 48 ms / 475 MiB | 4 ms / 72 MiB | 9 ms / 72 MiB | 13.49x |
| 256^3 | 35 ms / 612 MiB | 6 ms / 576 MiB | 8 ms / 576 MiB | 5.45x |
| 512^3 | 80 ms / 675 MiB | 54 ms / 4.5 GiB | 58 ms / 4.5 GiB | 1.49x |
| 768^3 | 164 ms / 676 MiB | 182 ms / 15.2 GiB | 199 ms / 15.2 GiB | 0.90x |
| 1024^3 | 444 ms / 676 MiB | 431 ms / 36.0 GiB | 471 ms / 36.0 GiB | 1.03x |
| 1536^3 | 2.20 s / 676 MiB | OOM | OOM | - |

3D top-4:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 102 ms / 1.9 GiB | 3 ms / 72 MiB | 8 ms / 72 MiB | 32.04x |
| 256^3 | 112 ms / 1.9 GiB | 9 ms / 576 MiB | 8 ms / 576 MiB | 11.80x |
| 512^3 | 169 ms / 1.9 GiB | 54 ms / 4.5 GiB | 58 ms / 4.5 GiB | 3.15x |
| 768^3 | 262 ms / 1.9 GiB | 182 ms / 15.2 GiB | 199 ms / 15.2 GiB | 1.44x |
| 1024^3 | 474 ms / 1.9 GiB | 429 ms / 36.0 GiB | 469 ms / 36.0 GiB | 1.10x |
| 1536^3 | 1.79 s / 1.9 GiB | OOM | OOM | - |

3D mean:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 5 ms / 67 MiB | 2 ms / 72 MiB | 6 ms / 72 MiB | 2.20x |
| 256^3 | 17 ms / 550 MiB | 7 ms / 576 MiB | 9 ms / 576 MiB | 2.57x |
| 512^3 | 156 ms / 551 MiB | 54 ms / 4.5 GiB | 58 ms / 4.5 GiB | 2.92x |
| 768^3 | 505 ms / 551 MiB | 182 ms / 15.2 GiB | 198 ms / 15.2 GiB | 2.78x |
| 1024^3 | 1.21 s / 551 MiB | 429 ms / 36.0 GiB | 469 ms / 36.0 GiB | 2.81x |
| 1536^3 | 4.35 s / 551 MiB | OOM | OOM | - |

3D attention:

| size | cmpool | naive | checkpointing | cmpool time / naive |
|---|---|---|---|---|
| 128^3 | 4 ms / 67 MiB | 2 ms / 72 MiB | 7 ms / 72 MiB | 2.15x |
| 256^3 | 15 ms / 550 MiB | 6 ms / 576 MiB | 9 ms / 576 MiB | 2.31x |
| 512^3 | 155 ms / 551 MiB | 54 ms / 4.5 GiB | 59 ms / 4.5 GiB | 2.88x |
| 768^3 | 510 ms / 551 MiB | 182 ms / 15.2 GiB | 199 ms / 15.2 GiB | 2.80x |
| 1024^3 | 1.22 s / 551 MiB | 431 ms / 36.0 GiB | 471 ms / 36.0 GiB | 2.83x |
| 1536^3 | 4.54 s / 552 MiB | OOM | OOM | - |

