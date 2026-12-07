# M8b experiments: candidates measured on the CPU

The GPUs were all in use by another user (33-44 GiB held on each), so these were measured on the
CPU only (Xeon Gold 6544Y, 2x16 cores). Scripts were ad hoc and not kept; they are described below.

## Winner deduplication (D31)

Question: how many of the `B*C_out*k` recompute windows are distinct? The recompute runs the full
body (all `C_out` channels) on every window and keeps one channel, so each duplicate window is
wasted work and memory. Method: the benchmark bodies (`bench.make_case`, untrained) on uniform
random uint8 input, B=4, `MaxPool(return_indices=True)`, distinct (sample, position) pairs
counted.

```
case                 input    k     windows   distinct
seq1d-gated          2^22     -        512    506 (0.99)
seq1d-gated          2^22     4       2048   1978 (0.97)
seq1d-deep           2^22     4       2048   2010 (0.98)
image2d              2048^2   -        256    255 (1.00)
image2d              2048^2   4       1024   1011 (0.99)
volume3d             160^3    4       1024    712 (0.70)
volume3d             512^3    -        256    256 (1.00)
volume3d             512^3    4       1024   1016 (0.99)
```

Almost every window is distinct. The 3D case is lower only because 160^3 has just 7^3 = 343
output positions per sample; at the benchmark's 512^3 (29^3 positions) it is 0.99-1.00.
Distinctness depends on the body, weights and data, not the device, so the CPU result holds on
the GPU (bf16 autocast may move a few near-ties, not the rate).
Trained models may put the winners of many channels on the same salient region (in the 1D and
2D demos, the planted region), but the benchmark cannot show that gain, and D57 drops changes
that do not show one.
Result: **dropped**. The recompute keeps one window per winner (D31 unchanged).

## Host staging of strided tile slices

Question: the M8a profile measured staging at about 17 GB/s in 3D. Is the strided copy into the
staging buffer itself slow, so that fewer or larger copies would help? Method: `copy_` of one
tile slice of a B=4 uint8 input into a contiguous host buffer, against a contiguous copy of the
same number of bytes, median of 5.

```
threads   slice                          strided     contiguous
1         3D 512^3, tile 352^3          6.5 GB/s     7.9 GB/s
4         3D 512^3, tile 352^3         20.0 GB/s    29.4 GB/s
16        3D 512^3, tile 352^3         55.0 GB/s    74.8 GB/s
16        2D 8192^2 x3, tile 2048^2   114.1 GB/s   113.6 GB/s
16        2D channels-last view        23.9 GB/s   114.1 GB/s
```

The strided copy runs at 75-100% of memcpy speed with channels-first input (D18), and torch
spreads it over the threads (32 by default here). Fewer, larger copies cannot gain much. The
17 GB/s seen in M8a is closer to the PCIe host-to-device rate than to this copy, so the
remaining cost in 3D is probably the transfer itself, multiplied by the halo and padding
volume (about 2.6x the input at 512^3 with 352^3 tiles). Cutting that means keeping overlaps on
the device between tiles, which is not a light change.
Result: **provisional, needs a GPU profile.** This only shows the copy alone is fast; it does
not explain the 17 GB/s seen in M8a. A profile of the 3D max step at the D56 tile on an idle
GPU must split host staging, pinned buffer allocation (cut last tiles, D53, change the buffer
size, which may miss the caching host allocator), launch overhead and copy-engine time.

## Dense reductions

Each tile's body runs twice with grad (D47: forward, then again in backward). Nothing simple
removes that without a custom autograd Function, which the design rules out. No change.
