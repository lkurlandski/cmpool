# Body validation spec

Status: implemented in M2 (D44, D45). Goal: users can know what a valid body is, and the library
refuses bodies it can't trust instead of returning wrong answers.

## 1. The contract

A body `f: (B, C_in, *N) -> (B, C_out, *M)` is valid iff there exist per-dim receptive field `R` and
stride `S` and a single function `g` such that, for every output position `p`:

```
f(x)[:, :, p] = g(x[:, :, S*p : S*p + R])
```

This implies four properties:

1. **Local**: output depends only on a bounded window.
2. **Position-independent**: same `g` everywhere (no positional encodings or coordinate channels).
3. **Batch-independent**: samples don't interact (no train-mode BatchNorm).
4. **Deterministic**: repeated calls agree (no active dropout or other randomness).

Testable consequence (what the library relies on): **crop commutation**. Running `f` on a tile plus
halo equals the interior of running `f` on the full input.

**v1 restriction (Accepted, D13/D28)**: no internal padding (all convs/pools `padding=0`). A padded
conv run on a tile adds zeros at the tile's edges, which aren't the input's real edges, so outputs
near tile edges come out wrong, and each padded layer spreads the error further inward. Exact
support is possible (overlap tiles, discard outputs near tile edges, and handle the real borders and
per-sample ends separately), but it is deferred until the core is complete. Users who want border
coverage pad the input themselves.

Bodies must be `nn.Module`s (D20). Wrap a plain function in a small module.

## 2. Layer 1: static analysis

Implemented in `src/cmpool/analysis.py` (D44). Trace with `torch.fx`; an untraceable body is
rejected (wrap the untraceable part in a `@cmpool.local` module). Track which tensor axes are
batch, feature or spatial through permutes, transposes, squeezes and flattens. Parameters and
constants are evaluated for real, so a constant that varies along a spatial axis is caught as
positional. Compose geometry per spatial dim, starting from `R=1, S=1`:

```
conv / local pool (kernel k, stride s, dilation d, padding 0):
    R <- R + (k - 1) * d * S
    S <- S * s
constant crop x[..., a : N - b] (D24):
    R <- R + (a + b) * S          # a stride-1 kernel of size a + b + 1
pointwise ops: unchanged
```

Crops matter for residual blocks. With unpadded convs, the skip branch must be cropped to match the
conv branch's output size. A skip cropped by 1 on each side gets `R = 1 + 2 = 3`, the same as a
`k=3` conv branch, so the merge passes the identical-geometry rule.

- **Local, geometry-changing** (Allow; update R, S): `Conv{1,2,3}d`, `MaxPool{1,2,3}d`,
  `AvgPool{1,2,3}d` and their functional forms (padding 0, `ceil_mode=False`); constant spatial
  crops `x[..., a:-b]`
- **Pointwise** (Allow): activations, elementwise arithmetic, casts, `Embedding`; over feature
  axes only: `Linear`, `LayerNorm`, `RMSNorm`, softmax, reductions; eval-mode `BatchNorm`
- **Branch merge** (Allow if all branches have identical geometry; else reject): `a * sigmoid(b)`
  (gated conv), residual add, `chunk`/`split`/`cat`/`stack` along feature axes
- **Layout** (Allow if spatial axes aren't mixed together): `permute`/`transpose`/`squeeze`/
  `unsqueeze`; `flatten`/`unflatten` over feature axes; `Embedding`->transpose to channels-first
- **Global / cross-position** (Reject): `InstanceNorm`, `GroupNorm`, attention, RNNs,
  `Adaptive*Pool`, reductions or softmax along a spatial axis, one-argument `torch.where`,
  indexing the batch axis
- **Position-dependent** (Reject): code that uses the input's spatial size (e.g. `arange` over
  it, size-dependent slicing), constants that vary along a spatial axis (positional embeddings)
- **Stochastic** (Reject (v1)): random ops; functional `F.dropout`/`F.batch_norm` (their mode
  can't be checked; use the modules). `Dropout*`/`BatchNorm*` modules are recorded and must be in
  eval mode at every forward (section 5)
- **Padded** (Reject (v1)): any `padding != 0`, `ceil_mode=True`, `ConvTranspose*`, `Upsample`,
  `F.pad`, `F.interpolate`, padding modules
- **Unknown** (Reject in strict mode; with `strict=False`, warn and defer to probes): ops and
  modules not in the tables, untraceable bodies, `view`/`reshape`

**User escape hatch**: declare an opaque submodule's properties.

```python
@cmpool.local(receptive_field=(7,), stride=(2,))
class MyBlock(nn.Module): ...
```

The analyzer trusts declarations (probes can still check them).

**Error messages** name the module path, the reason and a fix:

```
ValueError: body.1 (GroupNorm) normalizes across spatial positions, so outputs depend on the
whole input. Use LayerNorm over channels, or declare the block with @cmpool.local if you know
it's local.
```

Errors in plain functions and methods (as opposed to modules) also give the user's source line:

```
ValueError: body (Tensor.mean) works along a spatial axis (dim=-1, axes (batch, feature,
spatial 0)), which mixes information across spatial positions, so outputs are not local. Work
along a channel axis instead, or permute so the channels are where it expects them.
  at model.py:14: return y - y.mean(-1, keepdim=True)
```

"Unknown" errors suggest `@cmpool.local` and `strict=False`; known-invalid errors suggest a fix
to the body. Messages don't cite decision IDs.

Static analysis is **sound only for allowlisted ops**. It's the guarantee layer. Known gap: tensor
factories called with no input-derived arguments (e.g. `torch.randn(3, 1)`) run once at trace time
and look like constants to the analysis; the determinism probe covers them.

## 3. Layer 2: empirical probes

Black-box checks that run on the body's real weights (`cmpool.validation.probe`). Inputs are the
first two samples of a real batch, cropped to 6 outputs per dim (a single sample is paired with
a shifted copy); perturbations copy values from other positions, so integer/token inputs stay
valid without a separate input spec. Several random trials, outside autocast, tolerance 1e-3 of
the largest output (D45). They're evidence, not proof: data-dependent control flow can pass the
probes and still fail on real data.

- **Shape** (catches: Wrong geometry, padding): Output size matches the geometry

- **Receptive field** (catches: Wrong geometry, non-locality): Perturb a single input position and
  see which outputs change; compare with declared/inferred R, S. Use multiple trials, because dead
  ReLUs and zero weights can make the field look smaller than it is.
- **Tiling equivalence** (catches: Any crop-commutation failure, incl. positional dependence):
  A random sub-window of the input gives the matching slice of the full output. This also covers
  shift equivariance, so there is no separate shift probe
- **Batch independence** (catches: Cross-sample stats): Changing sample j leaves sample i unchanged
- **Determinism** (catches: Dropout, train-mode randomness): Two identical calls -> identical output

## 4. Layer 3: `cmpool.verify`

Public, opt-in, end-to-end: compares constant-memory outputs, winner indices and gradients (body
params, and input if it requires grad) against the reference semantics on a user-provided
moderate-size input. It's meant for user test suites and returns a report rather than raising.

## 5. When checks run

- **Construction** (`MaxPool`) or first call (`max_pool`): static analysis runs once per body
  and is cached.
  - `strict=True` (default): anything not proven valid -> `ValueError`.
  - `strict=False`: unknown ops (not on the allowlist, untraceable, reshapes) are allowed with a
    warning; known-invalid ops are still rejected. `geometry=` is then required (D45).
  - It also records the **mode-sensitive** submodules (BatchNorm, Dropout).
- **Every forward** (D23): check only the train/eval flags of the recorded mode-sensitive
  submodules. Train-mode BatchNorm or Dropout -> `ValueError`, naming the module. This catches
  `.train()` called after construction while allowing frozen (eval-mode) BatchNorm during training.
  Under `torch.compile` the flags become graph guards, so the check costs nothing.
- **First forward of a body not proven valid** (only with `strict=False`), **or explicit
  `pool.check(x)`**: probes run on crops of the input; passing results are cached per (body,
  geometry, input dtype, device). A proven body is not probed automatically (D45).
- **`verify`**: only when called.
