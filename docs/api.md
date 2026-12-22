# API Reference

Everything here is imported from `cmpool` itself. Modules whose names start with an underscore are
internal and may change without notice.

## Pooling Layers

```{eval-rst}
.. autoclass:: cmpool.MaxPool
.. autoclass:: cmpool.Reduce
.. autoclass:: cmpool.AttentionPool
```

## Streaming

```{eval-rst}
.. autoclass:: cmpool.Stream()
```

## Bodies

```{eval-rst}
.. autoclass:: cmpool.Geometry
.. autofunction:: cmpool.local
.. autofunction:: cmpool.verify
.. autoclass:: cmpool.VerifyReport()
```

## Functional Interface

The pooling layers call these functions. Their descriptions of the arguments are the most detailed
ones.

```{eval-rst}
.. autofunction:: cmpool.functional.max_pool
.. autofunction:: cmpool.functional.reduce
```
