# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/) (before 1.0, minor versions may break the API).

## [0.1.0] - unreleased

First release. Constant-memory pooling over local bodies in 1D, 2D
and 3D:

- `cmpool.MaxPool` and `cmpool.functional.max_pool`: global, top-k and adaptive-grid max pooling
  by tiled search and winner recompute, with values, winner positions and gradients equal to a
  naive run of the body. Two algorithms: `algorithm="windows"` (default) recomputes only the
  winners' input windows; `"tiles"` checkpoints each tile, for bodies whose windows don't fit.
- `cmpool.Reduce` and `cmpool.functional.reduce`: sum, mean, logsumexp and attention pooling
  (`cmpool.AttentionPool`) by per-tile checkpointing.
- Static analysis of the body's code (torch.fx): receptive field and stride inferred, invalid
  bodies rejected with the offending layer and a fix; `@cmpool.local` for opaque blocks;
  `strict=False` with empirical probes.
- Padded bodies (zero padding, constant pads, `ceil_mode` pools) with `traced=True`, exact at
  each sample's edges.
- Variable lengths per sample (`lengths=`, `pad_value=`), host, pinned and memory-mapped input.
- Streaming inference over 1D inputs that arrive in chunks (`pool.stream()`).
- `cmpool.verify`: compare a pool with the naive reference in user tests.
- `torch.compile` (one compiled body graph per batch size), autocast and DDP.
