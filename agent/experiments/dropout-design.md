# Train-mode dropout in bodies

Status: built, 2026-12-23 (D97, supersedes D16).

## Why it is rejected today

A pool runs the body on the same input position several times: in the halos of neighboring tiles,
in the search and again in the window recompute ("windows"), and again in backward ("tiles",
`Reduce`). `nn.Dropout` draws a new mask every time. So the recompute would return the value of
another random network than the one whose winner was found, and checkpoints (which do not replay the
RNG, D48) would give gradients of another network. Replaying the RNG is not enough: it fixes the
checkpoints, but not the halos or the windows, whose shapes differ from the tiles'.

## Semantics

One call pools one randomly thinned network: the result equals pooling `body(x)` computed whole, with
one mask per dropout layer over the whole input. Values, winners and gradients do not depend on the
tile size, the algorithm, the ranks or compilation. The marginal distribution is torch's.

## Method

- Each call with active dropout draws one 63-bit seed from torch's default CPU generator, so
  `torch.manual_seed` reproduces it. With a process_group, all ranks use rank 0's.
- A mask element is a hash of (seed, call site, sample, channel, global position): no state, so any
  tile or window recomputes the same mask. Channel-wise dropout leaves out the position.
- Global position at a layer with total stride `S`, in a slice starting at input `a`: `a / S + j`
  (slices start on the stride grid, padded or not).
- The hash uses 32-bit words in int64 with multipliers below 2^31, so nothing overflows (signed
  overflow is undefined in compiled CPU code). The last product is int32 on a GPU (see Results).
- Only the traced graph knows each layer's stride and axes, so active dropout needs `traced=True`,
  as padding does. No new option.
- Dropout in opaque parts (`@cmpool.local`, `strict=False`), functional dropout and hooks on an
  active dropout layer raise.
- `p` and train/eval mode are read on every call; `p=0` counts as inactive.

## Tests, before the code (`tests/test_dropout.py`)

The oracle is plain torch: record each layer's mask with hooks around it in a one-tile run, put those
masks in a copy of the body, and run it whole, one sample at a time, with the existing reference.
Every other tile size, algorithm, op and rank count must then match in values, indices and gradients.
Separate tests check the masks' statistics, the RNG contract, compile, autocast, streams, `verify`,
and the errors.

## Results

- Cost on an L40S (256M float32 elements; torch takes 3.8 ms and 1.2x the input in extra memory):

  | Version | Time | Extra memory |
  |---|---|---|
  | Every element hashed in full, int64 | 96 ms | 8x |
  | Positions and channels hashed apart, one int64 product per element | 20 ms | 2.2x |
  | int32 product, mask and scale in one `addcmul` (now) | 7.7 ms | 1.3x |

- The small tensors cost operations, not size: hashing all axes in one batch cut a call from 291 to
  114 operations (1.8 to 0.6 ms per layer and tile).
- Three-conv 2D body with two dropout layers, 8192^2, forward and backward, one run each, without and
  with dropout: "windows" 88 / 124 ms, "tiles" 273 / 373 ms, mean 252 / 354 ms. Compiled, dropout
  added nothing measurable ("windows" 110 / 88 ms, mean 616 / 583 ms; noisy).
- int32 products wrap on the GPU; on the CPU they are done in int64 (compiled C++ may not overflow).
  float64 takes a separate path: `addcmul`'s backward multiplies the bool mask in float32.
- Sixteen faults put in on purpose (position, stride, sample or layer ignored, weaker hash, ...) were
  all found by the tests.
- Looked at and left out: functional dropout (its `training` and `p` are frozen in the traced graph,
  so a changed mode or rate would go unnoticed; `nn.Dropout` is a one-line change for users), hooks on
  active layers (needs calling torch's hook machinery by hand), dropout in opaque parts (no positions).
- Found on the way, not dropout's: a body that modifies in place a tensor that backward needs
  (`Sigmoid` then `Hardswish(inplace=True)`) raises in plain torch, but gives silently wrong gradients
  under the per-tile checkpoints. Fixed since: it raises (D98).
