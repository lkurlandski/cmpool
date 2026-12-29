# NaN gradients past a sample's end, and the cost of the fix (D112)

State on 2026-12-29. The fix is on `dev` (90522a2, 8e4a0cb), not pushed or released. The maintainer is
very concerned about its cost and has not accepted D112.

## Problem

Tiles have a fixed size, so some run past a sample's end, where the input reads as zeros. The outputs
there are dropped, so their gradient is 0. But an operation with an infinite derivative at the value it
gets there (`sqrt`, `log`, `1 / h`, ... at 0) computes 0 * inf = NaN in backward, which spreads to
the parameters. Plain torch never sees those positions, so its gradients are finite.

It takes all of: such an operation; an input exactly at the bad value (likely after layers without a bias,
or a ReLU); and tiles past a sample's end: ragged batches, or padded bodies even with equal sizes.
`Reduce` and `MaxPool(algorithm="tiles")` are the most exposed. The default "windows" recomputes only
windows of winners, so mainly padded bodies with a winner near an end.

Second source, only padded bodies: a tile whose outputs read only padding at the start loaded no input
and got zeros *before* the sample's end.

## Solution now

1. `_analysis.py`: `_pointwise` marks operations in `_SINGULAR` (not harmless ones like `h / 2`, `h ** 2`);
   `_masked_graph` puts `_mask_end(..., fill, axes, in_place)` before each of their inputs. It sets
   positions past the end to a constant with finite derivatives (0.5; 2.0 for `acosh`).
2. `_mask_end` does nothing for these without gradients, so the search pass of "windows" is free.
3. `_tiling.run_tile` reads the real input wherever it exists (second source). Not timed separately; at
   most a few extra positions per tile at the start.

Only with `traced=True`. With `traced=False` the body's own `forward` runs, so nothing can be masked: the
bug remains for ragged batches, and `docs/limitations.md` says to pass `traced=True`.

## Cost

Paid by every `traced=True` body with a marked operation, also if it could never give NaN, as in
`(h.abs() + 1e-6).sqrt()`. Training steps on an L40S, one sample, one division at the end
(`cost.py`); noise is at most 0.3%:

| Body | `MaxPool` | `Reduce` | `Reduce` memory | `Reduce`, compiled |
|---|---|---|---|---|
| 1D, 1 conv | +0.9% | +22.9% | +15% | +2.7% |
| 1D, 4 convs | +0.2% | +7.2% | +8% | -1.0% |
| 2D, 4 convs | +0.4% | +6.6% | +8% | not run |
| 2D, 8 convs | +0.3% | +3.3% | +5% | -0.3% |
| 2D, 8 convs, a division after each | +1.2% | +20.8% | +39% | -4.8% |
| 3D, 4 convs | +0.5% | +4.6% | +7% | not run |

The time goes to copying whole feature maps: each mask copies its input in the forward and again in the
checkpoint's rerun, and has a backward. `algorithm="tiles"` costs about as much as `Reduce` (+18.7% against
+25.1% for one 1D conv), and ragged batches as much as equal sizes.

## Ideas, measured with prototypes (`ideas.py`, not in `src`, waiting for the maintainer)

1. **Divisions mask only the divisor.** The derivatives 1 / b and -a / b^2 are finite once b is, if
   a is finite. In `h / h.norm()` the dividend is the large input and the divisor has one channel.
2. **No masks in tiles inside every sample**, where they change nothing. The sizes are known on the host.
3. **There, skip the masks of padded layers, too** (they predate D112), and the fixes after padded pools.

Eager `Reduce` ("mean") steps, time / peak memory against no D112 masks. Ragged: two samples, one 60%
of the other per dim. 2D inputs are 1024^2 with tiles of 512, so fewer tiles lie inside than in large inputs:

| Body | Batch | Now | 1 + 2 | 1 + 2 + 3 |
|---|---|---|---|---|
| 1D, 4 convs, divide | equal | +8.3% / +8% | +0.1% / 0 | -25.5% / -24% |
| | ragged | +8.0% / +8% | 0.0% / 0 | -11.9% / 0 |
| 1D, 4 convs, sqrt | equal | +8.5% / 0 | 0.0% / 0 | -25.7% / -26% |
| | ragged | +8.4% / 0 | +4.2% / 0 | -8.3% / 0 |
| 2D, 8 convs, divide | equal | +6.1% / +5% | +2.0% / 0 | -16.1% / -34% |
| | ragged | +4.1% / +5% | +0.3% / 0 | -6.4% / 0 |
| 2D, 8 convs, all divide | equal | +23.4% / +38% | +6.0% / 0 | -7.2% / 0 |
| | ragged | +25.0% / +38% | +2.2% / 0 | -2.5% / 0 |
| 2D, 8 convs, all sqrt | equal | +21.9% / 0 | +6.4% / 0 | -7.0% / -26% |
| | ragged | +24.9% / 0 | +19.3% / 0 | +14.1% / 0 |

The worst case left is a `sqrt` after every conv with a ragged batch. Gradients were finite and equal to
today's (differences up to 3e-7, about as large as between two runs of the same code).

Not measured: compiled bodies (keep the masks of 2 and 3 there: skipping compiles two graphs), 3D, and
the "windows" recompute, which would keep its masks. Not tested: bodies that give NaN without the masks.

An option to opt in or out (the maintainer's idea) looks unnecessary with these.

## Tests

`tests/test_operations.py` (`infinite`, `cost_no_mask`), `tests/test_random_bodies.py` (no longer
excuses NaN with `traced=True`), `fuzz_options.py`. Rounds: `../fuzzing/findings.md`, section E.
