# Draft GitHub issues (development only)

The roadmap's "Ideas", written as issues to open once the repository is public (D81). One issue
per section; the heading is the title. Label suggestion in brackets. Order: by expected value,
then the on-request items. Not opened yet: the maintainer decides when.

## Select positions by a score (top-k by a score channel) [enhancement]

The body emits a score channel plus features. Return the top-k positions by score, with their
full feature vectors, and gradients through the recompute of those windows. Multiple-instance
learning pipelines pick patches this way. It reuses the max-pool search and window recompute;
open: the API (a `MaxPool` option or a new module) and how the score and feature channels are
named.

## Several pools sharing one body pass [enhancement]

Max plus mean (or attention) over the same features currently runs the body once per pool.
One search over the tiles could feed several pools: the max-pool running winners and the
dense-reduction partials together. Open: the API, and how the dense reductions' per-tile
checkpointing combines with the max pool's no-grad search (tile checkpointing for both is the
simple case).

## Richer attention pooling [enhancement]

`AttentionPool` has one learned query. Candidates: several queries or heads, and gated
attention (Ilse et al. 2018, attention-based deep multiple-instance learning). All combine per
tile like the current online softmax.

## Tile-parallel multi-GPU for one huge input [enhancement]

Split one input's tiles across devices (or ranks), each with a parameter replica; all-gather the
small `(values, indices)` per device, merge, recompute on one device. It also splits the
host-to-device copies. Data parallelism (DDP) already works. Open: the API, e.g. `devices=[...]`
within a process plus a `process_group=` variant.

## Dropout in max-pool bodies [enhancement]

Max-pool bodies reject train-mode dropout: the search and the recompute would see different
masks. A mask seeded per position (e.g. from a hash of the seed and the output position) would
make them agree. Dense reductions could support dropout by letting their checkpoints replay the
RNG state.

## Merge overlapping winner windows in the recompute [performance]

When the receptive field is much larger than the stride (deep 2D bodies), neighboring winners'
windows overlap and the window recompute repeats that work. Merging windows that overlap would
save compute, at the cost of data-dependent shapes (bad for `torch.compile`).
`algorithm="tiles"` avoids the repeat today.

## Streaming in 2D and 3D [enhancement, on request]

Streams are 1D only. A 2D stream would take an image row band by row band (e.g. read from a
file in strips). Open until someone needs it.

## Reflect and replicate padding [enhancement, on request]

Local, so they fit the traced-graph masks, but not built: none of 1436 surveyed timm and
torchvision classifiers use them. Circular and size-dependent ("SAME") padding stay rejected
(not local).

## Fused Triton conv + running-max kernel [performance, on request]

A kernel that runs the body's last conv and keeps the running max without writing the tile's
full output would cut the search pass's memory traffic. Only for common bodies, and only if a
profile shows the search pass is bound by that traffic.
