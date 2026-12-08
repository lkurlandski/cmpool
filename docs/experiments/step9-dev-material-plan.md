# Step 9: moving development material out of the public tree (plan only)

Written during the unattended run of 2026-12-07. Not executed: it changes how the repository
is organized, which is the maintainer's call. History is kept and nothing is squashed.

## What leaves, what stays

Public (stays on `main`, ships in the sdist where listed in `pyproject.toml`):

- `src/`, `tests/`, `scripts/check.sh`, `pyproject.toml`, `uv.lock`, `LICENSE`, `README.md`,
  `CHANGELOG.md`, `CITATION.cff`.
- `docs/guide.md`, `docs/limits.md`, `docs/design.md`, `docs/body-validation.md`,
  `docs/prior-work.md`.
- `demos/seq1d`, `demos/image2d`, `demos/benchmarks` (code, README, results of the current
  run).

Development material (leaves `main`):

- `CLAUDE.md`, `docs/status.md`, `docs/decisions.md`, `docs/workflow.md`.
- `docs/experiments/` (profiles, proposals, test analysis, these plans).
- `demos/experiments/` (the M0 compile experiments).
- `docs/style.md` and `docs/scope-and-roadmap.md`: open question. Proposal: style becomes a
  short public `CONTRIBUTING.md` (style, `scripts/check.sh`, test rules); the roadmap's "Ideas"
  become issues once the repository is hosted; both files then leave.

Public docs link to `decisions.md` and the experiments in a few places (e.g. "D56" in the
benchmark README, `docs/experiments/m9-padded-bodies.md` in `design.md`). Those references get
rewritten to stand alone before the move (a grep for `D[0-9][0-9]` and `experiments/`).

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
6. Pushing `dev-notes` to the public remote or keeping it local only is the maintainer's
   choice: it is the project's design record (useful for the paper), but also AI-workflow
   notes.

Rejected alternative: a long-lived `dev` branch holding code and notes, merged into `main` for
releases. Every merge would raise modify/delete conflicts on the notes (deleted on `main`,
edited on `dev`), and code reviews would mix the two.

## Order

After the user docs (step 8) and before the first push: rewrite the public docs' references
(above), run `scripts/check.sh --all`, then steps 1-5 in one sitting, then rebuild the sdist
and check it holds no development material (`tar tzf dist/*.tar.gz`).
