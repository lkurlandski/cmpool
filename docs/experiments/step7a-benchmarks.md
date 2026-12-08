# Step 7a: library-only benchmarks (proposal and result)

Written during the unattended run of 2026-12-07; decided as **Proposed** (D67), for the
maintainer's review.

## Problem

`demos/benchmarks/bench.py` uses the demo bodies (D52 does not require that, it only fixes the
scope). The 1D case starts with a byte `nn.Embedding`: its backward scatters gradients into a
256-row table, so its speed depends on how often ids repeat, and in the naive baseline it runs
over every position of a 64M-byte input. The 1D speedups (8x at 64M bytes) therefore partly
measure the embedding, not the pool. The 2D and 3D bodies are library-only already (a pointwise
uint8 -> float scale, then convs, whose cost does not depend on the values), but their input is
discrete.

## Change

1. **Synthetic bodies in `bench.py`, not the demo bodies.** Every case takes continuous random
   input, float16 in pinned host memory (normal samples), and its body starts with a pointwise
   cast to float32 (so `--fp32` works; under autocast the convs run in bf16 as before):
   - `gated1d`: one input channel, gated conv to 128 channels, R = S = 512 (the old 1D body
     without the embedding: same geometry, same output channels).
   - `conv2d`, `conv2d-padded`, `conv3d`: the old 2D / 3D bodies with the cast in place of the
     uint8 scale (R = 60, S = 16; 3, 3 and 1 input channels).
2. **Demo-body cases dropped** (`seq1d-gated`, `seq1d-deep`, `image2d`, `image2d-padded`,
   `volume3d`). Their results stay in git history (commit 901a0fc and before). Keeping them
   labeled would mean two sets of numbers to explain; a practical-task benchmark line comes
   later with the real-world demos (step 7b).
3. **One clean rerun of everything**, on one commit and one free GPU, with the defaults
   (batch 4, bf16, 2 warmup + 5 measured steps). This also retires the caveats about mixed runs
   (first run on GPUs 0 and 3, cmpool rows rerun later). Input bytes per position double in 2D
   and 3D (float16 instead of uint8), so host-to-device transfer weighs more there, for cmpool
   and the baselines alike; the README states the input dtype.

Not changed: methods (cmpool, naive, per-layer checkpointing), ops (max, top-4, mean,
attention), sizes, the default tile (D56; tuned on the demo bodies, whose convs are the same).

## Result

See `demos/benchmarks/README.md` (rerun of 2026-12-07/08) and the "Embedding effect" note
below.
