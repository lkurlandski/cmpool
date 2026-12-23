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
  overflow is undefined in compiled CPU code).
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

- L40S, 256M float32 elements: 20.6 ms per layer against 3.8 ms for torch, extra memory about one
  output. A first version hashed every element in full: 96 ms and 8x the input. Now positions and
  channels are hashed apart (small tensors) and combined by one product per element.
- Three-conv 2D body with two dropout layers, 8192^2, forward and backward, one run each: "windows"
  86 -> 188 ms, "tiles" 295 -> 482 ms, mean 249 -> 460 ms; peak memory up 0.04-0.07 GiB.
- Thirteen faults put in on purpose (position, stride, sample or layer ignored, weaker hash, ...) were
  all found by the tests.
- Found on the way, not dropout's: a body that modifies in place a tensor that backward needs
  (`Sigmoid` then `Hardswish(inplace=True)`) raises in plain torch, but gives silently wrong gradients
  under the per-tile checkpoints. Not fixed.
