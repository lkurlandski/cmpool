# How It Works

Standard pooling runs the body over the whole input before reducing its output, so every
intermediate activation has to fit in device memory. `cmpool` runs the body on one tile at a time
and reduces each tile's output before starting the next. The body is local, so this produces the
same result. Computing gradients without storing every tile's activations is a little trickier, and
`cmpool` has two algorithms for it.

## Window Recompute

Only the winning positions of a max pool receive gradients. `cmpool` first finds the winners tile by
tile without gradients, then reruns the body with gradients on just the input windows that produced
them. This is the default for `cmpool.MaxPool` and generalizes the algorithm from Raff et al.
(AAAI 2021).

The winning windows all have to fit in device memory at once. There are `B * C * k` of them, each
the size of the receptive field, which is too many for some wide, deep bodies, e.g., ResNet-18 up to
`layer4`. In that case, use tile checkpointing instead.

## Tile Checkpointing

Every position in a mean, sum, logsumexp, or attention pool receives gradients, so there are no
winners to rerun. Instead, `cmpool` runs each tile under activation checkpointing, which keeps only
a small partial result, and reruns the tiles one at a time during the backward pass. This is the
only algorithm for `cmpool.Reduce`, and `cmpool.MaxPool` will use it if you pass
`algorithm="tiles"`. The tiling approach is similar to that of Pinckaers et al. (TPAMI 2022), but
differs in that we apply pooling tile-by-tile over the stream to keep the memory profile constant.

## Dropout

Both algorithms run the body more than once on the same input: neighboring tiles overlap, winning
windows are rerun, and so are checkpointed tiles. Ordinary dropout would drop different elements
every time, so the gradients would belong to a different network than the output. Instead, `cmpool`
draws one random seed per call and computes whether to drop an element by hashing the seed with the
layer, sample, channel, and position in the whole input. Every run then drops the same elements, and
the result is the same as applying one dropout mask per layer to the whole input at once.
