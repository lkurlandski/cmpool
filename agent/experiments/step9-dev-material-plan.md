# Step 9: the release branch (plan)

Written 2026-12-07, revised 2026-12-09 (D81): development continues on `dev`, which keeps all
history and notes and may be pushed to GitHub. `main` becomes a release branch with no shared
history, holding only cleaned-up public files.

## What leaves, what stays

Public (stays on `main`; the sdist ships only what `pyproject.toml` lists, which already
excludes `demos/` and the development docs):

- `src/`, `tests/`, `scripts/check.sh`, `pyproject.toml`, `uv.lock`, `LICENSE`, `README.md`,
  `CHANGELOG.md`, `CITATION.cff`, `CONTRIBUTING.md`.
- No `docs/` (D82): the README is the user documentation (features, API, usage, algorithms,
  limitations) and the docstrings the reference. `agent/design.md`, `agent/body-validation.md`
  and `agent/prior-work.md` stay on `dev` as development notes.
- `demos/`: `README.md`, `common.py`, `scaling.py`, `summarize.py`, `tcia.sh`, `run_all.sh`,
  `genome1d/`, `mammogram2d/`, `ct3d/`, `benchmarks/` (code, README, results of the current
  run).
- The demo results: the public part of `agent/experiments/demos.md` (data, models, results,
  figures) becomes a "Results" section of `demos/README.md` once the tigris runs are in. The
  setup notes, light-test findings and time estimates stay in the experiments.

Development material (stays on `dev` only):

- `CLAUDE.md`, `agent/status.md`, `agent/decisions.md`, `agent/workflow.md`.
- `agent/experiments/` (profiles, proposals, test analysis, the demo plan, these plans).
- `demos/experiments/` (the early compile experiments).
- `demos/run_all.sbatch`: specific to tigris (account, partition, spack package hashes).
- `agent/style.md` and `agent/scope-and-roadmap.md`: open question. Proposal: style becomes a
  short public `CONTRIBUTING.md` (style, `scripts/check.sh`, test rules); the roadmap's "Ideas"
  become issues once the repository is public; both files then leave.

References: done (commit 5589723). Public docs, code comments and tests no longer cite decision
IDs, milestones or `agent/experiments/`. Left: `demos/run_all.sh` cites
`agent/experiments/demos.md` for its plan; it points to `demos/README.md` once the results
section exists. Re-grep before the move: `\bD[0-9]{1,2}\b`, `\bM[0-9]{1,2}[ab]?\b`,
`experiments/`, `status.md`, `decisions.md`, `workflow.md`, `CLAUDE.md`.

## How

1. Done (2026-12-09): the local `main` was renamed `dev` (upstream unset; `origin/main` still
   holds the old history until it is replaced).
2. Clean up the public files on `dev`, in small commits (list below and "Cleanup" further on).
3. Create `main` with `git switch --orphan main`, `git rm -rf .`, then fill it with
   `scripts/release-tree.sh` (an allowlist of public paths; export to a scratch directory and
   copy in), one commit. Rebuild the sdist and check it holds no development material.
4. Each later release: the same export from `dev` onto `main`, one commit per release (files
   deleted on `dev` must be deleted on `main` too: replace the tree, don't overlay). The
   branches never merge.

Dry run (2026-12-09, `dev` at c777a72): 92 files exported; no broken links or references to
development files in them; `scripts/check.sh` passes in the exported tree (542); the sdist
holds the package, tests and public docs only.
5. GitHub: push `dev`; replace `origin/main` with the new `main` (force push, maintainer's
   call); make `main` the default branch. The tigris clone then tracks `dev`.

## Cleanup before the first `main` commit

Public files must read as user documentation, not development notes:

- `demos/README.md`: no tigris, `agent/workflow.md` or `run_all.sbatch` references.
- Data paths: no `/scratch/$USER` defaults (`demos/common.py`, `run_all.sh`, `prepare.sh`).
- `demos/benchmarks/README.md`: setup, tables, figures, findings; no development history.
- `bench.py`: the any-GPU-busy check is our shared-server policy; simplify for users.
- `agent/design.md`: drop open questions and unbuilt plans (they become issues).
- `agent/body-validation.md`: fold into `design.md` / `guide.md` / `limits.md`, or rewrite for users.
- `agent/prior-work.md`: no `CLAUDE.md` reference.
- `src/`, `tests/`: comments that only make sense with the notes.
