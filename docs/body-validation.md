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

**Padded bodies need `traced=True` (D59-D62, M9).** A padded conv run on a tile pads at the tile's
edges, which are not the sample's real edges, and in a batch every sample shorter than the input
would be padded at the input's end, not its own. cmpool handles both exactly: tiles start on the
stride grid and drop outputs near artificial edges, and the body runs as its traced graph with a
mask in front of each padded op that sets the op's input past each sample's end to the op's pad
value. That is a different way of running the body, so it is opt-in (section 6). Two principles
bound what is supported:

- **P1 (locality)**: an output may depend on a bounded window and on where that window meets the
  sample's edges, nothing else. Circular padding and padding whose amount depends on the input's
  total size (TensorFlow "SAME") break it and are rejected.
- **P2 (visibility)**: cmpool must see every padded op, so opaque parts (`strict=False` bodies,
  `@cmpool.local` modules) may not pad.

Bodies must be `nn.Module`s (D20). Wrap a plain function in a small module.

## 2. Layer 1: static analysis

Implemented in `src/cmpool/_analysis.py` (D44). Trace with `torch.fx`; an untraceable body is
rejected (wrap the untraceable part in a `@cmpool.local` module). Track which tensor axes are
batch, feature or spatial through permutes, transposes, squeezes and flattens. Parameters and
constants are evaluated for real, so a constant that varies along a spatial axis is caught as
positional. Compose geometry per spatial dim, starting from `R=1, S=1`:

```
conv / local pool (kernel k, stride s, dilation d, padding (pl, pr)):
    R  <- R + (k - 1) * d * S
    PL <- PL + pl * S
    A  <- A + (pl + pr - (k - 1) * d - 1 + s) * S     # A = PL + PR - R + S
    S  <- S * s
    (ceil_mode: pr is replaced by min(k_eff - 1, pr + s - 1), k_eff = (k - 1) * d + 1)
constant pad (pl, pr): as a conv with k = 1, s = 1
constant crop x[..., a : N - b] (D24):
    R <- R + (a + b) * S          # a stride-1 kernel of size a + b + 1
pointwise ops: unchanged
```

Output `j` reads input `[S*j - PL, S*j - PL + R)` (clipped to the sample), and a sample of length
`L` has `floor((L + A) / S)` outputs once it is at least `min_size` long (stored separately: an
unpadded layer before a padded one can need more input than `R - PL - PR`).

Crops matter for residual blocks. With unpadded convs, the skip branch must be cropped to match the
conv branch's output size. A skip cropped by 1 on each side gets `R = 1 + 2 = 3`, the same as a
`k=3` conv branch. Merges are valid when the branches have the same stride `S` and shift `A` (the
same output grid for every input size); the merged window is the hull of the branch windows. So a
padded ResNet block (`3x3 p1 -> 3x3 p1` plus identity, or with a strided `1x1` skip) passes too.

- **Local, geometry-changing** (Allow; update R, S): `Conv{1,2,3}d`, `MaxPool{1,2,3}d`,
  `AvgPool{1,2,3}d` and their functional forms; constant spatial crops `x[..., a:-b]`. With
  `traced=True` also: zero padding (int, tuple, `"same"`), `ceil_mode`, `count_include_pad` either
  way, `divisor_override`, `ConstantPad*d` and constant-mode `F.pad`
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
- **Padded without `traced=True`** (Reject): any of the padded ops above; the error names the flag
- **Padded, out of scope** (Reject): circular padding and size-dependent "SAME" padding (P1);
  reflect and replicate padding (local, but not built: no surveyed classifier uses them); padding
  inside `strict=False` bodies or `@cmpool.local` modules (P2); negative `F.pad`
- **Resampling** (Reject): `ConvTranspose*`, `Upsample`, `F.interpolate`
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

Black-box checks that run on the body's real weights (`cmpool._validation.probe`). Inputs are the
first two samples of a real batch, cropped to 6 outputs per dim (a single sample is paired with
a shifted copy); perturbations copy values from other positions, so integer/token inputs stay
valid without a separate input spec. Several random trials, outside autocast, tolerance 1e-3 of
the largest output (D45). They're evidence, not proof: data-dependent control flow can pass the
probes and still fail on real data.

- **Shape** (catches: Wrong geometry, padding cmpool did not see): Output size matches the geometry

- **Receptive field** (catches: Wrong geometry, non-locality): Perturb a single input position and
  see which outputs change; compare with declared/inferred R, S. Use multiple trials, because dead
  ReLUs and zero weights can make the field look smaller than it is.
- **Tiling equivalence** (catches: Any crop-commutation failure, incl. positional dependence):
  A random sub-window of the input, cut as the pool cuts tiles (`_geometry.input_slice`), gives the
  matching slice of the full output. This also covers
  shift equivariance, so there is no separate shift probe
- **Batch independence** (catches: Cross-sample stats): Changing sample j leaves sample i unchanged
- **Determinism** (catches: Dropout, train-mode randomness): Two identical calls -> identical output

With `traced=True`, the probes (and `check(x)`) run the traced graph, as the pool does.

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
  - `traced=True`: also the train/eval trace comparison and the attribute-write check (section 6).
- **Every forward** (D23): check only the train/eval flags of the recorded mode-sensitive
  submodules. Train-mode BatchNorm or Dropout -> `ValueError`, naming the module. This catches
  `.train()` called after construction while allowing frozen (eval-mode) BatchNorm during training.
  Under `torch.compile` the flags become graph guards, so the check costs nothing. With
  `traced=True` also the hook check and the replaced-module check (section 6).
- **First forward of a body not proven valid** (only with `strict=False`), **or explicit
  `pool.check(x)`**: probes run on crops of the input; passing results are cached per (body,
  geometry, input dtype, device). A proven body is not probed automatically (D45).
- **`verify`**: only when called.

## 6. `traced=True`: running the body as its traced graph (D62)

`traced=True` on `MaxPool`, `Reduce` and the functionals (streams inherit it) runs the graph that
static analysis traced, with the masks for padded ops, instead of calling `forward`. Padded bodies
require it. Other analyzable bodies may use it and get the same results, but there is no reason
to: use it only when cmpool asks for it. It cannot be combined with `strict=False`.

The graph is a snapshot, as with `torch.jit.trace`, which is stricter than `torch.compile` (that
one guards and recompiles). cmpool checks what it can:

- At construction: the body traced in train mode must equal the body traced in eval mode (a branch
  on `self.training` would be frozen), and tracing must not write module attributes (counters or
  caches in `forward` would not be updated later). Both raise.
- On every forward: forward hooks on the body module itself, or global module hooks, raise (they
  would not run; hooks on submodules run as usual). A replaced submodule, parameter or buffer, or a
  reassigned `forward`, makes cmpool trace again; if the geometry changed, the pool raises.

**Rough edges** (cmpool cannot detect these; also listed in the `traced` docstring of
`cmpool.functional.max_pool`; keep the two lists in sync):

- A plain Python setting the body branches on (`self.use_x = False`), changed after construction:
  the traced branch keeps running. Make a new pool after such a change. `cmpool.verify` runs the
  real `forward` as its reference, so it catches this on the inputs it is given.
- Python side effects in `forward` (`print`, logging, counters) run only at tracing.
- Padded max pools: a window that holds only padding (possible with dilation) gives `-inf`, as in
  torch; the reference does the same.
- With max pools, avg pools or constant pads, outputs can tie exactly; tiles and the whole input
  can then pick different (equal) winners through float noise in earlier layers.
