# AI workflow

How work on this repo is organized across sessions.

## Continuity

- The repo is the memory. `docs/status.md` holds the current milestone, what's done, what's next and
  known issues. Update it at the end of every work chunk.
- Start a session by reading `CLAUDE.md` and `docs/status.md`, then only the docs relevant to the
  task (not all of them).

## Work units, commits and review

- Work in chunks of roughly one sub-task. Each chunk ends with `scripts/check.sh` passing and a
  local commit (no permission needed).
- Never push without asking.
- The maintainer reviews at milestone ends. Ask for review earlier only for very large chunks or
  chunks that deviated from the plan.

## Changing plans

- Internal choices that don't touch the specs: decide, and mention in the commit message.
- Anything touching the public API, semantics, scope, an Accepted decision or the resource limits:
  stop and ask with a short note (problem, recommendation, impact).
- An experiment that disproves an assumption: write up the result and wait for approval before
  building on it.
- Changed decisions get a new superseding entry in `decisions.md`.

## Server resources (shared server)

Ask before exceeding any of these.

| Resource | Limit |
|---|---|
| CPU | 16 threads |
| Single-GPU tests | GPU 0, after checking `nvidia-smi` that it's free |
| Multi-GPU tests | Only with the maintainer's explicit permission; otherwise one GPU at a time |
| Benchmarks | One free GPU: no other process, no load; others may be busy (D55) |
| Large temporary files | `/scratch` only, <= 200 GB, deleted afterwards |
| Runs over ~10 minutes | Background, and say so first |

## Oldest supported versions

Before a release, run the suite on the oldest pair D26 promises, in a throwaway venv outside the
project (the lock stays on the newest torch):

```
uv venv --python 3.10 /scratch/$USER/cmpool-oldest
uv pip install --python /scratch/$USER/cmpool-oldest/bin/python -e . 'torch==2.14.*' \
    pytest hypothesis numpy
HYPOTHESIS_PROFILE=thorough OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=0 \
    /scratch/$USER/cmpool-oldest/bin/python -m pytest -q -m ""
uv run ty check --python-version 3.10 src tests
```

Delete the venv afterwards.

## Token efficiency

- Keep `CLAUDE.md` short; it is loaded every session. Details live in modular docs that are read
  only when needed.
- Match the model to the task: the strongest model for design and the core algorithms, cheaper
  models (switch with `/model`) for routine implementation, tests and mechanical edits.
- Subagents are off by default; use one only with the maintainer's OK.
- Read files in parts, and keep command output short (`pytest -q`, `tail`).
- Ask few questions; give one recommendation rather than surveys.
