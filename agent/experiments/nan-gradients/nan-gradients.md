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

Not measured: `algorithm="tiles"` (probably like `Reduce`), ragged batches, and where the time goes
(each mask copies its input with `masked_fill`, in the forward and again in the checkpoint's rerun, and has a
backward; a division by a feature gets two masks).

## Ideas

- **Mask only in tiles that run past some sample's end** (proposed to the maintainer, not built or
  measured, no answer yet). The lengths are known on the host before a tile runs
  (`Fill.reaches` does this test, but `fill` can be None for equal sizes). Tiles inside every
  sample would skip the masks. Expected with equal sizes: about the cost above divided by the number
  of tiles. Very ragged batches: up to today's cost. The forward and the checkpoint's rerun must decide alike.
  For compiled bodies keep the masks everywhere: they cost little, and skipping them compiles two graphs.
- An option to opt in or out (the maintainer's idea). Advice given: only if the cost stays too high, and then
  opt out, with the fix on by default, as it adds an argument to all pools and functionals.
- Cheaper masks, e.g. skip the dividend of a division, whose derivative 1 / divisor is finite once
  the divisor is masked. Not checked.

## Tests

`tests/test_operations.py` (`infinite`, `cost_no_mask`), `tests/test_random_bodies.py` (no longer
excuses NaN with `traced=True`), `fuzz_options.py`. Rounds: `../fuzzing/findings.md`, section E.
