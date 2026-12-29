# AI workflow

How work on this repo is organized across sessions.

## Continuity

- The repo is the memory. `agent/status.md` holds the current milestone, what's done, what's next and
  known issues. Update it at the end of every work chunk.
- Start a session by reading `CLAUDE.md` and `agent/status.md`, then only the docs relevant to the
  task (not all of them).

## Work units, commits and review

- Work in chunks of roughly one sub-task. Each chunk ends with `scripts/check.sh` passing and a
  local commit (no permission needed).
- Never push without asking.
- Git layout (D88): all work is committed on `dev`, which holds everything including `CLAUDE.md`
  and `agent/`, and is public. `main` gets one squashed commit per release with the public files
  only; never commit to it by hand or merge the two. Its history up to f4491da (just after
  0.2.0) is the old full history. Create other branches only when the maintainer says to.
- Release: update the version in `pyproject.toml`, `src/cmpool/__init__.py` and `CITATION.cff`,
  run `uv lock`, commit, then `release/publish.sh X.Y.Z` (ask first): it runs the guard, then switches to
  `main` for about a second to make the commit and tag. Push `main`, `dev` and the tag (ask
  first), build from the tag (`git archive vX.Y.Z | tar -x -C DIR`, `uv build DIR`), upload to
  PyPI, and write the release notes on the GitHub Release for the tag (there is no CHANGELOG, D84).
- README, docs or demos without a release (D111): `release/publish.sh --update "MESSAGE"` on `dev`,
  then push `main` (ask first). No version, tag or PyPI upload; it refuses if the package changed.
  PyPI's page loads its images from `main`, so a figure that no longer fits an older README gets a
  new file name.
- Commits carry no `Co-Authored-By` lines or other AI indicators.
- `demos/run_all.sbatch` names a cluster account and is never committed (`.git/info/exclude`).
- The maintainer reviews at milestone ends. Ask for review earlier only for very large chunks or
  chunks that deviated from the plan.

## Running the tests quickly

`scripts/check.sh` runs the test files one after another (2.5 minutes). Side by side they take about
40 s on 8 cores, with the same tests:

    ls -S tests/test_*.py | OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= taskset -c 0-7 xargs -P 8 -I{} \
      .venv/bin/python -m pytest -q -p no:cacheprovider {}

Pick idle cores for `taskset`. Lint and types: `ruff check .`, `ruff format --check .`,
`ty check src tests`.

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

## tigris (SLURM cluster, demos)

The demos run on tigris (RIT's ARM cluster: GH200, 96 GB HBM, 72 CPUs per node) since
2026-12-08, because the main server was contended. An interactive session is for tests; the
demo runs go through SLURM. The repo and venv live in the home directory (`uv sync --group
demos`; the lock has aarch64 wheels), the demo data in `/scratch/$USER/cmpool-demos/`
(`CMPOOL_DEMOS_DIR`, set by `run_all.sbatch`; export it on the main server too), copied
from the main server over SSH.

The system `gcc` is hidden behind a "blindfold" wrapper, and Triton needs a C compiler, so
`torch.compile` fails until the compilers are loaded through spack (the `gcc` modules are
broken; don't use them). In every shell and job script:

```
source /tools/spack/share/spack/setup-env.sh
eval "$(spack load --sh /wmxcv23 /i3qekam)"   # gcc 12.3.1, cuda 12.8.0
```

torch and Triton use their own CUDA 13.2; the spack CUDA is only for nvcc. With these loaded,
`scripts/check.sh --gpu` passes.

## Working without the maintainer

When asked to work unattended (e.g. overnight):

- Keep going instead of waiting. Where you would normally ask, pick the option you would
  recommend, log it in `decisions.md` as **Proposed** with the alternative, and continue.
- Don't build on a choice that touches the public API, semantics or scope: write the proposal,
  then move to other work. Docs, tests, internal refactors and local packaging are fine.
- Nothing irreversible or outward-facing: no push, remote, upload or history rewrite.
- Same resource limits; check `nvidia-smi` before GPU work and use one free GPU.
- Commit each chunk with `scripts/check.sh` passing; keep `status.md` current, so a cleared
  session can resume from it.

## Oldest supported versions

Before a release, run the suite on the oldest pair we support (D109), in a throwaway venv outside the
project (the lock stays on the newest torch):

```
uv venv --python 3.10 /scratch/$USER/cmpool-oldest
uv pip install --python /scratch/$USER/cmpool-oldest/bin/python -e . 'torch==2.11.*' \
    pytest pytest-xdist hypothesis numpy
export PYTHONHASHSEED=0 HYPOTHESIS_PROFILE=thorough OMP_NUM_THREADS=1
PYTEST="/scratch/$USER/cmpool-oldest/bin/python -m pytest -q -p no:cacheprovider --dist worksteal"
CUDA_VISIBLE_DEVICES=0 taskset -c 0-3 $PYTEST -n 4 -m gpu            # 40 s
CUDA_VISIBLE_DEVICES= taskset -c 0-15 $PYTEST -n 16 -m "not gpu"     # 5 min
uv run ty check --python-version 3.10 src tests
```

The fixed hash seed matters: some test parameters come from a set, and the workers must agree on their
order. Delete the venv afterwards. `agent/experiments/versions/grid.sh` runs the CPU suite on any pair; rerun
the grid, and update the table in `docs/limitations.md`, when a new torch comes out.

## Token efficiency

- Keep `CLAUDE.md` short; it is loaded every session. Details live in modular docs that are read
  only when needed.
- Match the model to the task: the strongest model for design and the core algorithms, cheaper
  models (switch with `/model`) for routine implementation, tests and mechanical edits.
- Subagents are off by default; use one only with the maintainer's OK.
- Read files in parts, and keep command output short (`pytest -q`, `tail`).
- Ask few questions; give one recommendation rather than surveys.
