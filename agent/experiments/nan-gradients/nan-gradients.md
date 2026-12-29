# NaN gradients past a sample's end, and the cost of the fix (D112)

State on 2026-12-29. The fix (90522a2, 8e4a0cb) and its speedup (0b9599c, D113) are on `dev`, not pushed or
released. The maintainer approved the speedup; whether to keep D112 is still open.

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

4. Cheaper since D113: divisions mask only the divisor; and eager tiles that end before every sample
   does (`_tiling.ends_inside`) run the graph with `ends=None`, which skips all masks, also those of padded
   layers and the fixes after padded pools. Compiled bodies keep the masks: skipping compiles two graphs.

## Cost

Training steps on an L40S (`cost.py`), two samples, time / peak memory against the commit before D112.
"Ragged": one sample is 60% of the other per dim. The time went to copying whole feature maps.

| Eager body | Pool | Batch | D112 | D113 |
|---|---|---|---|---|
| 1D, 1 conv, divide | `Reduce` | equal | +22.4% / +15% | -1.5% / 0 |
| | | ragged | +22.4% / +15% | -0.8% / 0 |
| 1D, 4 convs, divide | `Reduce` | equal | +7.1% / +8% | -21.4% / -24% |
| | | ragged | +7.5% / +8% | -10.7% / 0 |
| | "tiles" | equal | +6.5% / +8% | -19.5% / -24% |
| | | ragged | +6.5% / +8% | -9.7% / 0 |
| | "windows" | equal | 0.0% / 0 | -23.7% / 0 |
| | | ragged | -0.1% / 0 | -12.0% / 0 |
| 2D, 8 convs, divide | `Reduce` | equal | +3.6% / +5% | -22.8% / -34% |
| | | ragged | +3.7% / +5% | -5.3% / 0 |
| 2D, 8 convs, all divide | `Reduce` | equal | +23.5% / +39% | -14.7% / 0 |
| | | ragged | +23.7% / +39% | -1.6% / 0 |
| 2D, 8 convs, all sqrt | `Reduce` | equal | +23.6% / 0 | -16.2% / -26% |
| | | ragged | +23.1% / 0 | +13.8% / 0 |
| | "tiles" | equal | +22.2% / 0 | -16.0% / -26% |
| | | ragged | +22.1% / 0 | +13.1% / 0 |
| | "windows" | equal | +0.8% / 0 | -20.0% / 0 |
| | | ragged | +1.0% / 0 | -4.5% / 0 |
| 3D, 4 convs, divide | `Reduce` | equal | +3.4% / +6% | -3.0% / -9% |
| | | ragged | +4.3% / +6% | +0.8% / 0 |
| | "windows" | equal | +0.4% / 0 | -6.6% / 0 |
| | | ragged | +0.7% / 0 | +0.4% / 0 |
| 3D, 4 convs, all sqrt | `Reduce` | equal | +9.5% / 0 | +2.2% / -10% |
| | | ragged | +9.5% / 0 | +8.8% / 0 |

Compiled `Reduce` (1D 4 convs, 2D 8 convs all divide, 3D 4 convs; equal and ragged): D112 -3.4% to +3.1% and
up to +10% memory, D113 -0.4% to +0.3% and no extra memory. Compiled `sqrt` bodies were not timed.

Left: `sqrt` or `log` after every layer with ragged batches, up to +14%.

## Outputs next to a slice's start (found by fuzzing, D114)

In a tile that starts at or after a sample's end, the first outputs of a padded layer read the slice's
zero padding instead of the real input, are 0, and are cropped off. Only positions past the end were
masked, so `tanh(1 / F.conv1d(x, w, padding=1))` with a kernel of 2 gave NaN in 96 of 288 small cases. Now the
graph also gets each slice's start, and the masks of these operations cover the positions whose windows
begin before it (`_leads`): 0 cases left, at most 1.3% slower ("all divide", "all sqrt"), else nothing.

Left, documented in `docs/limitations.md`: the same at the edges of tiles without masks, and at the far
edge of tiles, if the input is 0 in all channels there but not next to it. With one such run of zeros (kernels
of 2 and 3, tiles of 4-11), 182 of 896 small cases gave NaN (238 before D113 and D114). A full fix
needs masks in every tile of padded bodies, which costs most of what D113 gained.

## Tests

`tests/test_operations.py` (`infinite`, `cost_no_mask`, `masks_only`, `anywhere`, `overflow`, `tiles_start`), `test_in_place.py`, `tests/test_random_bodies.py` (no longer
excuses NaN with `traced=True`), `fuzz_options.py`. Rounds: `../fuzzing/findings.md`, section E.
