# CLAUDE.md

## Project

`cmpool` (working name, may change) is an open-source PyTorch library for **constant-memory pooling
over convolutional feature extractors**, generalizing the fixed-memory temporal max pooling from
Raff et al., "Classifying Sequences of Extreme Length with Constant Memory Applied to Malware
Detection" (AAAI 2021, a.k.a. MalConv2).

Core idea: a user-supplied local "body" (e.g. a conv stack) is run over a huge input in tiles
*without* gradients to find the max-pooling winners, then re-run *with* gradients only on the small
input windows around those winners. Peak memory is independent of input length/size.

## Status: early, and everything is revisable

This repo is at the design/early-implementation stage. The docs below are **proposals, not
contracts**. If something in them turns out to be wrong, awkward, or worse than an alternative:

1. Say so explicitly and explain why (don't silently diverge from the spec).
2. Propose the alternative.
3. Once agreed, update the relevant doc and add an entry to `agent/decisions.md`.

Decisions marked **Accepted** in `agent/decisions.md` were discussed by the maintainer; ones marked
**Proposed** were filled in while writing the spec and deserve a second look.

## Read before working

Start with `agent/status.md` (where we are, what's next). Then read only what the task needs:

- `agent/design.md`: algorithm, public API, semantics, memory model, testing.
- `agent/body-validation.md`: what makes a valid body and how we check it.
- `agent/scope-and-roadmap.md`: what's in/out of scope, milestones.
- `agent/prior-work.md`: related work, credit, name check.
- `agent/decisions.md`: decision log (append to it; don't rewrite history).
- `agent/style.md`: how code is structured and written. Read before writing code.
- `agent/workflow.md`: sessions, commits, review, server resource limits, changing plans.

## Out of scope: do not add

- Global Channel Gating (GCG) or other model-architecture components.
- Data-loading utilities (datasets, samplers, collate fns, file readers). Exception: core ops must
  *accept* CPU / pinned / memory-mapped input tensors and move tiles to the compute device
  themselves.
- Interpretability tooling (heatmaps, attribution, diagnostics). Exception: `return_indices=True`
  stays; it's cheap and lets users build their own.
- Support for frameworks other than PyTorch.
- Model export (ONNX etc.) for now; `torch.compile` compatibility matters more.

Real-data demos (1D genomes, 2D mammograms, 3D CT; D70, D73) and benchmarks live in `demos/`,
never in the installed package.

## Engineering principles

- **Correctness first.** Every pooling op must have tests showing equivalence (values, winner
  indices, gradients) to a naive full-materialization reference.
- **Constant memory is a tested property**, not a claim: peak device memory must stay flat as input
  length grows (see `agent/design.md` -> Testing).
- **Reject rather than guess.** If we can't establish a body is valid, raise a clear error naming
  the offending layer and a fix. Never return silently wrong results.
- **N-d internals from day one.** Ship 1D first, but geometry, tiling and indices are tuples over
  spatial dims everywhere. No 1D-only shortcuts in core.
- **Framework-free geometry.** `src/cmpool/_geometry.py` (receptive field, stride, tiling, halo
  math) must not import torch.
- **Plain autograd where possible.** The max-pooling recompute uses ordinary autograd (no custom
  `autograd.Function`), to keep AMP, `torch.compile` and DDP working. Dense reductions likewise use
  per-tile `torch.utils.checkpoint` rather than a custom Function (D19).

## Layout (tentative)

Module boundaries follow `agent/style.md` (few, loosely coupled modules that are useful on their
own). Implementation modules are private; users import only top-level names and `functional`
(D64).

```
src/cmpool/
  __init__.py         # the public API: top-level names plus `functional`
  functional.py       # max_pool / reduce functional core
  _geometry.py        # pure-Python RF/stride/tiling math (no torch)
  _reference.py       # naive reference semantics (test oracle, used by verify)
  _tiling.py          # setup, tile runs, host->device transfer, body runner
  _modules.py         # MaxPool, Reduce nn.Module wrappers
  _dropout.py         # position-seeded dropout masks
  _reductions.py      # dense reduction ops, AttentionPool
  _streaming.py       # streaming inference
  _analysis.py        # static analysis (fx), @cmpool.local
  _validation.py      # probes, verify
tests/
agent/                # development notes: status, decisions, design (dev branch only)
demos/
  common.py           # shared by the real-data demos: data, methods, training
  genome1d/ mammogram2d/ ct3d/   # prepare.sh, convert.py, train.py each
  benchmarks/
docs/                 # the public documentation site (D89)
```

## Commands

```
uv sync                   # install
scripts/check.sh          # ruff lint + format check, ty, CPU tests
scripts/check.sh --gpu    # ... plus GPU tests
scripts/check.sh --all    # ... plus slow tests, thorough hypothesis profile
uv run --group docs sphinx-build -W docs docs/_build   # documentation site
```

## Conventions

- Python >= 3.10, torch >= 2.11; keep supporting a torch version while the tests pass (D109, D110).
- Channels-first tensors `(B, C, *spatial)` always (D18).
- `torch.compile` (D25) and autocast (D41) are first-class. No data-dependent shapes or `.item()`
  in hot paths without a reason.
- Code style: `agent/style.md`. Code and docs wrap at 100 columns; ASCII only.
- Tests: CPU by default and fast; mark GPU-only tests `@pytest.mark.gpu`, slow ones
  `@pytest.mark.slow`. Use double precision for gradient checks and continuous random inputs in
  equivalence tests to avoid ties.
- Work in small chunks, each ending with `scripts/check.sh` passing and a local commit
  (`agent/workflow.md`). No `Co-Authored-By` lines.
- Two branches (D88): work happens on `dev`, which holds everything, including this file and
  `agent/`. `main` gets one squashed commit per release, or per update of the README, docs or
  demos (`release/publish.sh --update`), without the agent material. Never commit to `main` by
  hand, and never merge the two. Public files (`src/`, `tests/`, `demos/`, `docs/`,
  README, CI) must not mention agents, plans or decision numbers.
- **Use one GPU at a time**, never more, unless the maintainer explicitly allows it for a
  specific task. Pick a free one (`nvidia-smi`) and stay on it for the session.
