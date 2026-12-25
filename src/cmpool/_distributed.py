"""
Splitting one input's tiles over the ranks of a process group.

Every rank holds the same body and input, runs its share of the tiles, and
gathers the small per-rank results, so every rank ends up with the full result.
Gradients follow the convention of DistributedDataParallel: averaged over the
group's ranks, they are the gradient of the mean of the ranks' losses.
"""

from __future__ import annotations

import zlib
from collections.abc import Generator
from collections.abc import Iterable
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor
from torch import nn

from cmpool._geometry import Tile
from cmpool._geometry import TilePlan

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

__all__ = [
    "SETTINGS",
    "agreement",
    "gather",
    "resolve_group",
    "signature",
    "tile_share",
]


def resolve_group(process_group: ProcessGroup | None) -> ProcessGroup | None:
    """
    The group to split tiles over, or None to run them all here (no group, or
    a group of one rank).
    """
    if process_group is None:
        return None
    # NOTE: `new_group` returns a placeholder, not a ProcessGroup, to processes outside the group.
    if not dist.is_initialized() or not isinstance(process_group, dist.ProcessGroup):
        raise ValueError(
            f"process_group must be None or a torch.distributed group that this process belongs "
            f"to, got {process_group!r}. Call torch.distributed.init_process_group first."
        )
    return None if dist.get_world_size(process_group) == 1 else process_group


def tile_share(plan: TilePlan, group: ProcessGroup | None) -> tuple[list[Tile], bool]:
    """
    This rank's contiguous share of the tiles, in raster order.

    Returns:
        The tiles to run, and whether the rank is idle: with fewer tiles than
        ranks, some have none and get tile 0, whose outputs the caller must
        treat as invalid. Running it anyway gives the body's parameters (zero)
        gradients, which DistributedDataParallel waits for.
    """
    tiles = list(plan)
    if group is None:
        return tiles, False
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    share = tiles[rank * len(tiles) // size : (rank + 1) * len(tiles) // size]
    return (share, False) if share else (tiles[:1], True)


def gather(t: Tensor, group: ProcessGroup) -> Tensor:
    """
    Stack `t` of every rank, (T, *t.shape) in rank order on every rank.

    Backward sums the gradient over the ranks and gives each its own slice:
    with the same loss on all T ranks, T times the gradient of `t`, which
    averaging over the ranks undoes.
    """
    # At least float32, so that the sum in backward is not done in reduced precision.
    wide = t.to(torch.promote_types(t.dtype, torch.float32)) if t.is_floating_point() else t
    parts = [torch.empty_like(wide) for _ in range(dist.get_world_size(group))]
    dist.all_gather(parts, wide.detach().contiguous(), group=group)
    parts[dist.get_rank(group)] = wide  # the one with autograd history
    stacked = torch.stack(parts)
    if stacked.requires_grad:

        def total(grad: Tensor) -> Tensor:
            if torch.is_grad_enabled():  # the sum over ranks is not recorded
                raise RuntimeError(
                    "Second-order gradients (create_graph=True) are not supported through a pool "
                    "with a process_group. Use process_group=None."
                )
            grad = grad.clone()
            dist.all_reduce(grad, group=group)
            return grad

        stacked.register_hook(total)
    return stacked.to(t.dtype)


################################################################################
# Agreement between ranks
################################################################################

# What must be equal on all ranks, else they would wait for each other or
# combine unrelated results. Fixed, so that any two calls exchange equally many numbers.
SETTINGS = (
    "input shape",
    "input dtype",
    "lengths",
    "geometry",
    "kind of pool",
    "tile size",
    "pad_value",
    "parameters",
    "dropout",
    "grad mode",
    "autocast",
)


def signature(tensors: Iterable[Tensor]) -> list[tuple]:
    """
    What `agreement` compares of parameters: all but their values.
    """
    return [(tuple(t.shape), t.dtype, t.requires_grad) for t in tensors]


@contextmanager
def agreement(
    group: ProcessGroup | None, body: nn.Module, x: Tensor, op: nn.Module | None = None
) -> Generator[dict, None, None]:
    """
    Validate a call on all ranks together: wraps the code that validates it.

    The block fills the yielded dict with one value per name in `SETTINGS`. On
    leaving it, the ranks compare them, so an error on one rank or a setting
    that differs raises on every rank instead of leaving some waiting for the
    others. With `group` None this does nothing.

    Raises:
        RuntimeError: If the block raised on another rank.
        ValueError: If the ranks' settings differ.
    """
    settings: dict[str, object] = {}
    if group is None:
        yield settings
        return
    modules = [body] if op is None else [body, op]
    tensor = next((t for m in modules for t in (*m.parameters(), *m.buffers())), x)
    codes = [0] * (1 + len(SETTINGS))  # (ok, one checksum per setting)
    try:
        yield settings
        # NOTE: not `hash`, which is salted per process.
        codes = [1, *(zlib.crc32(repr(settings[name]).encode()) for name in SETTINGS)]
    finally:
        ranks = gather(torch.tensor(codes, device=tensor.device), group).tolist()
    failed = [r for r, codes in enumerate(ranks) if not codes[0]]
    if failed:
        raise RuntimeError(
            f"The pool's process_group cannot go on: rank(s) {failed} of the group raised an "
            f"error in this call. See their output."
        )
    differ = [n for i, n in enumerate(SETTINGS) if len({codes[1 + i] for codes in ranks}) > 1]
    if differ:
        raise ValueError(
            f"The ranks of the pool's process_group disagree on: {', '.join(differ)}. Every rank "
            f"must call the same pool on the same input. This rank has "
            f"{ {name: settings[name] for name in differ} }."
        )
