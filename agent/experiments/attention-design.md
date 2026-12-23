# Richer attention pooling: design note

Status: approved by the maintainer and implemented (2026-12-23, D91). Claims marked (checked) were
tested with a CPU prototype in float64 before the implementation.

## Problem

`AttentionPool(C)` scores a position by `query . h_p`: linear in the features, one query. The usual
multiple-instance learning head (Ilse et al. 2018, prior-work [23]) scores with a small network,
optionally gated, and some models pool with several queries. Neither can be built from today's
pieces: a 1x1 conv at the end of the body changes the pooled features too, not only the scores.

## API

Extend `AttentionPool`; no new class, no new `op` strings, no change to `Reduce` or `reduce`.

```python
AttentionPool(channels, *, hidden=None, gated=False, queries=None)
```

- `hidden`: None scores the features directly (today's pool). An int L scores them through a tanh
  layer of that width.
- `gated`: multiply the tanh layer by a sigmoid gate. Requires `hidden`; otherwise `ValueError`.
- `queries`: None is one query, output `(B, C)`. An int Q gives `(B, C, Q)`.

```python
pool = cmpool.Reduce(body, op=cmpool.AttentionPool(512, hidden=128, gated=True))
pool(x)  # (B, 512)

pool = cmpool.Reduce(body, op=cmpool.AttentionPool(512, hidden=128, gated=True, queries=4))
head = nn.Sequential(nn.Flatten(), nn.Linear(512 * 4, classes))
head(pool(x))  # pool(x) is (B, 512, 4)
```

`(B, C, Q)` with None dropping the last dim is what `MaxPool(k=...)` does, so `queries=1` gives
`(B, C, 1)`. PyTorch attention users may expect `(B, Q, C)`; consistency inside cmpool wins.

## Math

For features `h_p` (C channels) at the valid positions p of one sample, and query `w_q`:

    f(h) = h                                        hidden=None      (query size D = C)
    f(h) = tanh(V h + b)                            hidden=L         (D = L)
    f(h) = tanh(V h + b) * sigmoid(U h + c)         gated=True       (D = L, elementwise product)

    s_pq = w_q . f(h_p)
    out_q = sum_p softmax_p(s_pq) h_p

The pooled values are always the raw `h_p`. Ilse et al.'s equations have no biases `b`, `c`; we
include them because plain `nn.Linear` layers have them. The query needs none: a constant added to
every score cancels in the softmax.

**Multi-head: leave out.** Heads that split the channels into groups, one query each, give
`(B, C)`, a special case of what Q queries over all channels already provide. Full multi-head
attention adds key, value and output projections; a value projection is a 1x1 conv in the body and
an output projection belongs in the head.

## Parameters and initialization

- `query`: `(D,)` for `queries=None`, `(Q, D)` otherwise.
- `tanh`, `gate`: `nn.Linear(C, L)`, None when unused (so no state_dict keys).

The default pool keeps the single key `query` of shape `(C,)`, so 0.2.1 state_dicts load, and its
values match 0.2.1 to rounding (checked). A module pickled whole by 0.2.1 lacks the new attributes
and is not supported; the docs should recommend state_dicts.

| Case | Query starts at | Why |
|---|---|---|
| `queries=None` | zero | Starts as mean pooling, as today, with or without `hidden` |
| `queries=Q` | normal, std `D ** -0.5` | Equal queries can stay equal forever |

Linear layers use PyTorch's default init. Checked:

- Zero query with a random hidden layer: the hidden layer's gradient is zero on the first step
  only. The query's is not, so the layer trains from the second step.
- Zero query *and* zero hidden layer: no gradient reaches either, ever. Never do this.
- Several zero queries: under a head that treats them alike (e.g. their mean) they stayed identical
  after 50 steps. Under a flatten + linear head they separated. Random init avoids the trap.

## Per-tile computation

Same online softmax, one more dim. Internally there is always a query dim, Q = 1 for None:

- `tile_partial`: zero invalid positions, compute scores `(B, P, Q)`, set invalid ones to -inf, then
  return `best (B, Q)`, `total (B, Q)`, `weighted (B, C, Q)`. `best` stays detached and clamped to
  the lowest finite value, so a tile with no valid position contributes zero weight, not NaN.
- `merge`: unchanged code; its broadcasting already fits the extra trailing dim.
- `finish`: `weighted / total.unsqueeze(1)`, dropping the query dim for None.

A prototype with uneven tiles, ragged lengths and NaN past each sample's end matched the full
computation for every variant and Q in {None, 1, 3}: largest value or gradient error 1.3e-14,
gradients to input and all parameters (checked).

Compute `weighted` as the matrix product `y @ weights`, `(B, C, P) @ (B, P, Q)`. Multiplying
elementwise would materialize `(B, C, P, Q)`. The current code avoids einsum for Q = 1 because its
bmm left the device idle, so keep the multiply-and-sum when Q = 1 unless a benchmark says the
single path is as fast.

## Memory

- Per tile, during backward: the hidden layer adds a few `(B, L, P)` float32 tensors (tanh, and for
  the gate a sigmoid and the product), plus `(B, P, Q)` scores and weights. Independent of the
  input size.
- Kept across tiles with grad: one `(B, C, Q)` partial per tile, Q times today's. For B=1, C=512,
  Q=8 that is 16 KiB per tile. It grows with the number of tiles, as `reduce` already documents.
- Without grad, `reduce` also collects one partial per tile; streams keep a single running one.

## Interactions

- **Streaming**: nothing to add. Streams call the same three functions, and the state just has
  another dim. The `result()` docstring needs the new shape.
- **Compile**: only the body is compiled; the op runs eagerly, as today. No new recompiles. As a
  plain layer it has no data-dependent shapes and should compile (to test).
- **Autocast**: scores and partials run outside autocast in at least float32, as today. Weights
  are cast to that dtype with `F.linear(y, weight.to(dtype), bias.to(dtype))`, so a float32 op works
  with a float64 body. Calling the layers' tensors directly means forward hooks on `tanh` and
  `gate` do not fire: document it.
- **Ragged lengths, padded bodies**: handled by the `invalid` mask, unchanged.
- **Checkpointing**: the existing limit (parameters changed between forward and backward) covers
  the hidden layers too; widen the docstring wording from "query".
- **Multi-GPU for one input**: the op has parameters, so tiles on another device need a replica of
  it (gradients flowing back) as well as of the body. Partials are small, and merge after a copy to
  one device. True of 0.2.1's `query` too.

## Tests

The reference calls `op(y)`, which would share the scoring code with the pool, so a scoring bug
could hide. Hence the first item.

1. The layer against the formulas above written out by hand in the test, for every variant.
2. `reduce` against the reference, values and gradients (`x`, body, `query`, `tanh`, `gate`): 1D and
   2D, ragged lengths, padded traced body, Q in {None, 1, 3}. Extend the parametrization in
   `test_reductions.py`; use non-zero queries, or the hidden layers' gradients are trivially zero.
3. Tile-size invariance; tiles with no valid position; very large scores stay finite.
4. Streaming equals the pool; `verify` passes.
5. Init: `queries=None` starts as mean pooling; several queries differ; after one SGD step the
   hidden layer gets a gradient.
6. A 0.2.1-style state_dict (`{"query": (C,)}`) loads strictly.
7. Bad arguments raise: `gated` without `hidden`, non-positive or bool `hidden` and `queries`.
8. Autocast, compiled body, and the layer itself compiled. GPU: flat peak memory for gated, Q=4.

## Files

- `src/cmpool/_reductions.py`: everything of substance.
- Docstrings only: `functional.py` (`reduce`), `_modules.py` (`Reduce`), `_streaming.py`.
- `tests/`: `test_reductions.py` mostly; one case each in `test_streaming.py`, `test_modules.py`.
- `docs/guide.md` (pool table, short example); `demos/benchmarks/bench.py` if we benchmark it.

## Steps

1. Constructor, parameters, init and the materialized layer, with tests 1 and 5-7.
2. Query dim in `tile_partial` and `finish`, with tests 2-4 and 8.
3. GPU: time and memory of Q = 1 before and after, then gated and Q = 4.
4. Docstrings, guide, `status.md`, decision entry (extends D47).

## Decisions for the maintainer

1. **Extend `AttentionPool`, or add a class such as `GatedAttentionPool`?** Recommend extending: one
   attention op, one set of partials, and the variants combine freely.
2. **Output for several queries: `(B, C, Q)` or `(B, Q, C)`?** Recommend `(B, C, Q)`, as top-k does.
3. **Leave out multi-head?** Recommend yes.
4. **Biases in the hidden layers?** Recommend yes, always, with no option.
