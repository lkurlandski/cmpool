# Step 9: moving development material out of the public tree (plan only)

Written 2026-12-07, refreshed 2026-12-08 (demos replaced, GitHub remote, references done). Not
executed: it changes how the repository is organized, which is the maintainer's call. History
is kept and nothing is squashed.

## What leaves, what stays

Public (stays on `main`; the sdist ships only what `pyproject.toml` lists, which already
excludes `demos/` and the development docs):

- `src/`, `tests/`, `scripts/check.sh`, `pyproject.toml`, `uv.lock`, `LICENSE`, `README.md`,
  `CHANGELOG.md`, `CITATION.cff`.
- `docs/guide.md`, `docs/limits.md`, `docs/design.md`, `docs/body-validation.md`,
  `docs/prior-work.md`.
- `demos/`: `README.md`, `common.py`, `scaling.py`, `summarize.py`, `tcia.sh`, `run_all.sh`,
  `genome1d/`, `mammogram2d/`, `ct3d/`, `benchmarks/` (code, README, results of the current
  run).
- The demo results: the public part of `docs/experiments/demos.md` (data, models, results,
  figures) becomes a "Results" section of `demos/README.md` once the tigris runs are in. The
  setup notes, light-test findings and time estimates stay in the experiments.

Development material (leaves `main`):

- `CLAUDE.md`, `docs/status.md`, `docs/decisions.md`, `docs/workflow.md`.
- `docs/experiments/` (profiles, proposals, test analysis, the demo plan, these plans).
- `demos/experiments/` (the early compile experiments).
- `demos/run_all.sbatch`: specific to tigris (account, partition, spack package hashes).
- `docs/style.md` and `docs/scope-and-roadmap.md`: open question. Proposal: style becomes a
  short public `CONTRIBUTING.md` (style, `scripts/check.sh`, test rules); the roadmap's "Ideas"
  become issues once the repository is public; both files then leave.

References: done (commit 5589723). Public docs, code comments and tests no longer cite decision
IDs, milestones or `docs/experiments/`. Left: `demos/run_all.sh` cites
`docs/experiments/demos.md` for its plan; it points to `demos/README.md` once the results
section exists. Re-grep before the move: `\bD[0-9]{1,2}\b`, `\bM[0-9]{1,2}[ab]?\b`,
`experiments/`, `status.md`, `decisions.md`, `workflow.md`, `CLAUDE.md`.

## Visibility of the notes

`main` is already pushed to GitHub (`origin`, used to reach tigris). Keeping history means every
development file stays reachable in `main`'s history: making the repository public publishes the
notes as they were at the move, whether or not `dev-notes` is pushed. Pushing `dev-notes` only
decides whether *later* notes are public. Alternatives, if the notes should stay private:

- A fresh public repository with history rewritten to drop the development files (`git
  filter-repo --path ... --invert-paths`). The private repository keeps the full history. This
  contradicts "keep the git history" for JOSS, which wants real public development history.
- Accept that the history is public. It is the project's design record, which also answers
  JOSS's question about the development process.

Maintainer's call; the steps below work either way.

## How (recommended: a notes branch checked out as a worktree)

1. On `main`, tag the last commit before the move (`pre-split`), so the full tree stays one
   checkout away.
2. Create `dev-notes` from `main` at that point: it has all history. On it, delete everything
   except the development material (one commit), so it is small to check out.
3. On `main`, one commit removes the development material (`git rm`), with a message pointing
   to `dev-notes`. History before it still has the files.
4. Check `dev-notes` out next to the code: `git worktree add ../cmpool-dev dev-notes`. Notes are
   committed there; code on `main` (or feature branches). The two never merge, so no
   modify/delete conflicts.
5. Claude Code still needs its instructions in the code checkout: a git-ignored
   `CLAUDE.local.md` with `@../cmpool-dev/CLAUDE.md` (Claude Code reads `CLAUDE.local.md` and
   follows `@` imports). The docs it references move with it; paths in it change to
   `../cmpool-dev/docs/...`.
6. tigris: the clone there needs `dev-notes` too if the job script lives only there (step 5's
   layout, or keep `run_all.sbatch` untracked on tigris).

Rejected alternative: a long-lived `dev` branch holding code and notes, merged into `main` for
releases. Every merge would raise modify/delete conflicts on the notes (deleted on `main`,
edited on `dev`), and code reviews would mix the two.

## Order

After the demo results are written up and the user docs pass (step 8): re-grep the references,
run `scripts/check.sh --all`, then steps 1-6 in one sitting, then rebuild the sdist and check it
holds no development material (`tar tzf dist/*.tar.gz`). Do not move while tigris jobs run from
the current checkout.
