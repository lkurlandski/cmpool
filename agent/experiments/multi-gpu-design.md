# Tile-parallel multi-GPU for one huge input: design note

Status: proposal, 2026-12-23, for the maintainer's review. No library code written. The gradient
and tie claims marked (checked) were run on CPU with gloo: 2, 3 and 4 processes, with cmpool's own
code patched to split tiles. No GPU was used, so every speed statement is an estimate.

## 1. Problem

One call on a huge input is slow because one GPU runs every tile. DDP does not help: it splits the
batch, not a sample. Tiles are independent, so T devices can each run 1/T of them and merge a few
small tensors. This is for people with one or a few huge samples per step (genomes, slides, CT) and
several GPUs: lower time per step or per inference. It does not lower memory per GPU, which is
already flat, and with many samples per step plain DDP is simpler and just as fast.

## 2. API: `process_group`, not `devices`

| | `devices=[...]`, one process | `process_group=`, one process per GPU |
|---|---|---|
| Body copies | made by the pool on every call, or kept and synced | the user's, kept equal by DDP |
| Gradients | exact without DDP | exact after averaging over ranks (section 5) |
| Backward | one thread per device; checkpoint reruns share one module | each process runs its own |
| Compile | cache is per body object: new replicas recompile | unchanged |
| Several nodes, DDP | one node; awkward with DDP | natural |
| Host input | one pinned copy serves all GPUs | one copy per process unless shared (section 3) |
| Tests without GPUs | weak | real, with gloo |

Recommendation: `process_group` only. It matches how multi-GPU training is already launched, and
leaves the body, autograd and compile paths alone. `devices` wins on host memory and notebook use,
but needs replica management and thread-safe reruns; add it only if users ask.

```python
dist.init_process_group("nccl")  # torchrun --nproc-per-node 4 train.py
pool = cmpool.MaxPool(body, process_group=dist.group.WORLD)
model = DDP(nn.Sequential(pool, head).cuda())
loss = loss_fn(model(x), y)  # every rank passes the same x and y
loss.backward()  # gradients equal those of one GPU
```

`process_group: ProcessGroup | None = None` goes on `MaxPool`, `Reduce`, `max_pool` and `reduce`.
None means no splitting, even when `torch.distributed` is initialized: under plain DDP the ranks
hold different samples, so guessing would be silently wrong. A group of size 1 behaves as None.
Every rank returns the full result, so the head and the loss run unchanged everywhere.

A pool holding a group cannot be deep-copied or pickled whole (checked: `TypeError`);
`state_dict` is unaffected. Document it.

## 3. Input

Every rank passes the same full `x`, `lengths` and settings, and reads only its own tiles plus, for
"windows", the winners' windows. No sharded input in the first version: shards need halos, global
offsets and a way to fetch winner windows from other ranks.

- **Memory-mapped file**: one copy in the page cache for all ranks on a node; each rank faults in
  only what it reads. It is not pinned, so tiles take the slower copy path and warn.
  `torchrun` sets `OMP_NUM_THREADS=1` by default, which slows that path further; document it.
- **Pinned tensor**: fastest, but each process pinning its own copy costs T times the host memory.
  Shared memory registered with CUDA in each process should avoid this; untested, and it is data
  loading, so at most a documentation recipe.
- **On the GPU**: works, but each GPU then holds all of `x`.

## 4. Search and merge

**Assignment.** With n tiles, rank r runs tiles `r*n//T` to `(r+1)*n//T` in raster order. Counts
differ by at most one, and each rank reads one contiguous slab. No scheduling: tiles cost the same.

**Idle ranks** (n < T). A rank with no tile would leave the body's parameters without gradients,
which DDP rejects or waits on. So it runs tile 0 with every position marked invalid. Existing code
already ranks invalid candidates last and gives them zero gradient (checked for all ops).

**Max.** Each rank merges its own tiles as today, then all ranks gather `(values, flat positions)`,
each `(B, C_out, K)`, and run the existing `_merge_topk` or `_merge_bin_winners` over the T lists.
Winners are ordered by value, then by global raster position. That order is total, since each
position belongs to one tile, so the result does not depend on how tiles are grouped. Indices match
one GPU exactly (checked: 2D top-5 on integer inputs full of ties, 400 cases each for T = 2 and 3),
provided the devices compute equal values; different GPU models may round differently.

**Reduce.** Each rank merges its partials into one, gathers that tuple, then calls `merge` and
`finish` as today. Nothing depends on the op, so new attention partials work if they stay a tuple of
tensors that `merge` accepts. Sums are regrouped, so values match up to rounding, not bitwise.

Traffic per call is a few `(T, B, C_out, K)` tensors: kilobytes to a few megabytes.

## 5. Gradients

**The rule: averaging gradients over the group gives the gradient of the mean of the ranks'
losses.** This is what DDP already does and means. With the same loss on every rank, the average is
exactly the one-GPU gradient. Without DDP the user must average every gradient over the group.

Let G be the one-GPU gradient of the body's parameters and G_r the part from rank r's tiles, so
G = G_0 + ... + G_(T-1).

- **Head**: runs whole on each rank, so each holds the full gradient; the average is right.
- **"windows"**: the search has no gradient. Each rank recomputes all winner windows, so each holds
  G, and the average is G. Backward needs no communication from the pool.
- **"tiles" and Reduce**: rank r reruns only its own tiles. A gather that passes back just the local
  slice would give G_r, and DDP would average that to G / T: silently T times too small. So the
  gather's backward sums the incoming gradient over ranks and then takes the local slice. Rank r
  gets T * G_r, and the average is G. An `AttentionPool` query works the same way.
- **Losses that differ between ranks** (dropout in the head): also exact for the mean loss, because
  the gather sums the real gradients instead of multiplying the local one by T (checked with a
  different loss scale per rank).
- **Gradients to `x`**: the same rule. Layers before the pool are right under DDP (checked). A leaf
  `x` holds the full gradient for "windows", but only T times its own tiles' part for the others;
  DDP does not average `x.grad`, so the user must. Document it.

Checked against one process for "windows", "tiles", grids and all four reductions, with ragged
lengths, idle ranks and a layer before the pool: the largest error was 1e-13 in float64.

**Implementation.** Gather detached tensors, put the local one (with its history) back in its slot,
stack, and register a gradient hook that all-reduces. This is plain autograd, no custom `Function`.
Torch's own differentiable `all_gather` has the same backward but is deprecated in torch 2.15.

**Where the recompute runs.** On every rank, unsplit. Splitting it would divide its memory and time
by T, but needs uneven gathers and communication in backward. In the benchmark bodies the windows
hold about 1% of the input elements in 3D and far less in 1D and 2D. For wide bodies with large
receptive fields, "tiles" already splits everything.

## 6. Combining with other features

- **Data parallelism**: D * T ranks form D tile groups. The pool gets the tile group; DDP gets all
  ranks. The average over all ranks is then the usual DDP gradient (checked, D = T = 2). Ranks in a
  tile group must load the same samples: `DistributedSampler(num_replicas=D, rank=rank // T)`.
- **Parameters**: must be equal within a group. DDP ensures it for training. For inference without
  DDP, load the same checkpoint on each rank. NOT DETECTED if they differ.
- **FSDP**: not supported with a group. It communicates inside each body call, and ranks can run
  different numbers of tiles, so it could hang. Document it.
- **Compile**: bodies compile per rank with the same shapes as today. Communication happens in the
  pool's eager code, outside compiled bodies and outside checkpoints.
- **Autocast**: partials are already float32. Max candidates are gathered in at least float32 and
  cast back, which is lossless and makes the backward sum run in float32.
- **Streaming**: `pool.stream()` raises if the pool has a group.
- **`check` and `verify`**: `check` stays local. `verify` runs the pool, so all ranks must call it;
  its gradient comparison must average first, or reject pools with a group (simplest at first).

## 7. Failure modes

A rank that skips a collective makes the others wait until the group's timeout. So each call begins
with one small fixed-size gather, sent after argument validation: an ok flag and a hash of the
shape and dtype of `x`, lengths, geometry, op or algorithm, k, grid, tile size, pad value, grad mode
and whether `x` and the body need gradients.

- A rank whose validation fails sends "not ok", then raises its own error; the others raise
  "rank 2 failed". If hashes differ, every rank raises. This costs one device sync per call.
- The hash must be stable across processes (`zlib.crc32` of a repr; Python's `hash` is salted).
- NOT DETECTED: different contents of `x` with equal shapes (wrong results), different parameters,
  and a rank that never calls the pool or skips backward (hang).
- Out of memory in one rank mid-call: the others wait until `torchrun` stops them or the timeout.

## 8. Expected speedup

Time is about `search / T + recompute + merge`. The merge should be negligible for huge inputs, and
the recompute is small on the benchmark bodies, so the real limit is the host. The 2D benchmark
moves about 6.4 GB in 287 ms (22 GB/s), close to the 25 GiB/s this machine copies at, so one GPU is
probably already transfer-bound. T GPUs need T times that from host memory, across PCIe links and
NUMA nodes. Expect near-linear gains while the host keeps up, less for unpinned input, and none when
`x` spans only a few tiles. Tiles must outnumber GPUs clearly: 16384^2 has 64 or more at the default
size.

## 9. Tests

On CPU with gloo, 2 and 3 processes: values, indices and averaged gradients against one process for
every op and algorithm; ragged lengths; ties; fewer tiles than ranks; D = T = 2; losses that differ
by rank; float16 candidates; a compiled body; mismatched arguments and one rank's validation error
raise on all ranks. Spawn once per group size and run many cases inside, to keep the suite fast.

Needs two GPUs: NCCL (async collectives, bf16, collective order next to DDP's), flat memory per GPU,
compile with DDP, and the speedup itself. One GPU is enough for memory with a group of size 1 and
for trying shared memory registered with CUDA.

## 10. Files and steps

`_distributed.py` (new, about 100 lines: agreement check, tile share, gather); `functional.py` (tile
loops and merges in `_search` and `_reduce`, arguments, docstrings); `_modules.py`; `_validation.py`
(`verify`); `tests/test_distributed.py`; guide, limitations, `design.md` section 8, `decisions.md`.

1. `_distributed.py` with its tests.
2. Max: search, both algorithms, then `MaxPool`.
3. `Reduce`, all ops.
4. Failure handling, compile and autocast tests, documentation.
5. With permission: two-GPU checks, then a scaling benchmark on 1, 2 and 4 GPUs.

Steps 1-4 need no GPU beyond the usual single-GPU suite.

## 11. Decisions for the maintainer

1. **API**: `process_group=` only, no `devices=`? Recommended: yes.
2. **Gradient rule**: exact after averaging over ranks, as DDP does? Recommended: yes. The
   alternative, exact after summing, breaks under DDP.
3. **Recompute**: every rank recomputes all winner windows? Recommended: yes; split only if a
   measurement shows it matters.
4. **Input**: every rank passes the full `x`, no shards? Recommended: yes.
5. **GPUs**: allow two GPUs for step 5's checks, and up to four for one benchmark? Recommended: two
   before merging; four can wait until before the release.

## 12. Results (2026-12-23)

Steps 1-5 are built. `demos/benchmarks/multi_gpu.py`, batch 1, bf16, L40S GPUs 2 and 3 (one NUMA
node), 8 CPU threads per process, median of 10 training steps. Other users kept the CPUs busy
(load about 40), so treat these as rough. Raw data: `demos/benchmarks/results/multi-gpu.jsonl`.

| Case | Pinned: 1 GPU, 2 GPUs | Memory-mapped: 1 GPU, 2 GPUs |
|---|---|---|
| 2D max, 16384^2 | 121, 70 ms (1.72x) | 144, 115 ms (1.26x) |
| 2D mean, 16384^2 | 198, 99 ms (2.00x) | 319, 199 ms (1.60x) |
| 2D max, 32768^2 | 629, 344 ms (1.83x) | 848, 499 ms (1.70x) |
| 2D mean, 32768^2 | 1287, 656 ms (1.96x) | 1898, 939 ms (2.02x) |
| 1D max, 2^30 | 634, 427 ms (1.48x) | 717, 451 ms (1.59x) |
| 3D max, 1024^3 | 121, 82 ms (1.48x) | 132, 107 ms (1.22x) |

Peak memory per GPU is the same with one and two GPUs, and flat from 2^20 to 2^25 positions. Host
copies did not cap the speedup at two GPUs; four are untested, and GPUs 0-1 sit on another node.
