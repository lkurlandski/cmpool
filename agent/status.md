# Status

Updated at the end of every work chunk. Keep it short.

## Now (2026-12-24): tests checked with faults; next, what cmpool promises

- **0.5.0 is still on hold.** The maintainer agreed on the bar for it: no fault put into the code may
  give silently wrong results without a test noticing. Done for the CPU, GPU and distributed code, by
  running every fault and reading those missed (`agent/experiments/mutation/findings.md`). No bug in
  cmpool was found; about 800 tests were added, most of them generated (`tests/test_rejections.py`).
- **Next: write the list of what cmpool promises, as a proposal for the maintainer to review.** Asked at
  the end of the last session, not answered yet: confirm before starting. Faults cannot find missing
  checks, so this list is what remains of the rethink. See "The proposal" below.
- Also unanswered: whether to reword the messages of the unpushed commits that mention faults (40fdb0f,
  93f3036, 5a6604c) before pushing `dev`. That rewrites local history, so only with an OK.
- After that: the checks not rerun (below), then the release of 0.5.0. Ask before pushing or publishing.
- The testing method is not to be emphasized publicly: not in the README, docs or release notes. `agent/`
  on `dev` is public, though, once pushed.
- Resources for this work: at most 8 CPUs (`taskset`), one GPU.
- State: `dev`, not pushed. `src/` has not changed since `312c8e0`. With the new tests, the CPU, GPU and
  slow tests pass on torch 2.15 / Python 3.13 and torch 2.14 / Python 3.10. Not rerun: two-GPU tests
  (need permission), the thorough profile, the guard.
- 0.4.0 on PyPI has the silent bugs of `agent/experiments/fuzzing/findings.md` (section B), so the hold
  has a cost, too.

What led to this:

- The fuzzers compare a valid body on valid input with plain torch, and draw only what we thought of.
  D100 fixed that for operations, by generating from the analysis' tables. Nothing does so for the rest:
  arguments, dtypes, what users do to a body or pool between calls, and the state of the process
  (threads, default device, inference mode, functional_call).
- Many findings of the second round lie in that rest: B2-B5, B7, B9-B12, B14, B17, B18, B22.
- B22 (a replaced `forward` ignored, silent, in 0.4.0) was found by luck: a new test of an error
  message failed once in several runs. `fuzz_structure.py` changes bodies between calls, but never
  assigns a `forward`.
- That bug needed a coincidence (a reused `id`), so one passing run says little; it failed in 180 of 300.
- Clean seeds were counted as evidence, but nobody measured what the fuzzers can miss. `undo.py` takes
  back known fixes only; faults put in on purpose were tried once, for 0.3.0.
- Several bugs came from promises cmpool makes about hostile use (noticing changed bodies, hooks,
  replaced forwards). A smaller promise may be worth more than more tests.

### The proposal (recommended by Claude, nothing decided)

- One rule: **the body is fixed once the pool exists.** Parameter and buffer values may change
  (training, `load_state_dict`); replacing layers or `forward`, or changing flags, is unsupported.
- Why: several silent bugs (B22, B23) came from trying to notice such changes, and the promise is already
  uneven: `traced=False` documents them as not detected, `traced=True` notices some and traces again.
- Cost: with `traced=True`, a replaced layer is no longer picked up. It is a change of behavior, so it
  needs a decision entry, `docs/limitations.md` and the docstrings.
- Code concerned: `refresh`, `_reanalyze`, `_forward_of` and `Analysis.refs` in `_analysis.py`. Look first
  at what else relies on `refresh`: it also rejects hooks on the body, and traces again when a parameter
  or buffer object is replaced (`functional_call`, pruning, parametrizations), which must keep working.
- For the rest of the list, go through the public arguments, docstrings and `docs/limitations.md`: for each
  promise, say how it is tested, or propose to drop it. The areas that fuzzing did not draw from are
  arguments, dtypes, changes between calls, and the state of the process.

## Before (2026-12-23): fuzzing after 0.4.0, on `dev`, not released

- `tests/test_operations.py` runs every operation the analysis allows against the reference (D100);
  `tests/test_random_bodies.py` draws from the same templates, plus in-place operators, activations,
  aliases, buffers, empty dims and input-derived biases.
- Found and fixed, all in 0.4.0. Silently wrong: `**=`, `%=`, `//=` (and `&=`, `|=`, `^=`) with
  `traced=True`; writes to buffers in `forward` (D99); reductions with `dim=()`; `F.linear` with a
  bias from the input (geometry ignored). Loud: `n = h.shape[1]; n += 1` was rejected; tensor
  constants made in `forward` crashed with `traced=True`; so did `chunk(chunks=)`, `axis=`, `input=`.
- Open, documented: NaN gradients where the body has an infinite derivative at the zeros past a
  sample's end (`docs/limitations.md`); also for padded bodies on equal sizes, where plain torch is
  finite. Filling with real input values instead of zeros might fix it. The in-place check (D98) also
  raises if no gradient passes through the overwritten tensor.
- Checks at `21c82be`: CPU tests on torch 2.15 and 2.14 / Python 3.10, single-GPU and slow tests,
  guard, docs; 130k random bodies (seeds 308-320) clean. Two-GPU tests not rerun since 0.4.0. Not
  pushed.
- (Done since: a more extensive round of fuzzing.) The release is 0.5.0,
  not 0.4.1, because behavior changes (bodies that write to buffers or reduce over an empty dim now
  raise). Ask before pushing or publishing.
- Not fuzzed yet, in the suggested order: compiled bodies; autocast (bf16/float16) and float32;
  GPU against CPU; `k` > 1, `output_size`, `return_indices`, attention and the other `Reduce` ops on
  random bodies; `@cmpool.local` layers, nested and reused submodules, hooks, frozen parameters;
  bodies changed between calls (`refresh`); 3D; `process_group` (gloo on the CPU; two GPUs need
  permission).
- Tools in `agent/experiments/fuzzing/`: `deep.sh` (many seeds in parallel), `triage.py` (minimized
  failures from the logs), `undo.py` (takes back each fix in a copy, to see that the tests notice).
- For the maintainer to decide: D99 and D100 are Proposed; whether to fix the NaN gradients.

## Before (2026-12-23): 0.4.0 released (PyPI, GitHub, documentation site)

- Train-mode dropout works with `traced=True` (D97). Code in `src/cmpool/_dropout.py`, tests in
  `tests/test_dropout.py`, design and costs in `agent/experiments/dropout-design.md`. The two-GPU
  (NCCL) tests pass, dropout included.
- Fixed: in-place layers that break backward raised in plain torch, but gave silently wrong gradients
  with "tiles" and `Reduce` (present in 0.3.0). They raise now (D98, `tests/test_in_place.py`).
- Fixed, found by the thorough random bodies before the release: `h.mT += y` (in place through an
  attribute that is a view) was traced as out of place, so `traced=True` gave silently wrong results
  (present in 0.3.0). Now seen, and rejected if `h` is used later.
- Checks: thorough profile, GPU, two-GPU NCCL, guard; torch 2.14 / Python 3.10 on the wheel.

## Before (2026-12-23): 0.3.0, three features

Checks before the release: 864 tests pass on Python 3.13 / torch 2.15 and on 3.10 / 2.14
(thorough profile, GPU, two-GPU NCCL, slow).

- **Attention** (D91): `AttentionPool(C, hidden=, gated=, queries=)`.
- **Multi-GPU for one input** (D92, D93): `process_group=` on the pools and functionals. 1 to 2
  GPUs: 1.2-2.0x (`demos/benchmarks/results/multi-gpu.jsonl`; single runs, busy machine).
- **Streaming in 2D/3D** (D94, D95), with `lengths` for grids and ragged batches.
- **Decided (maintainer)**: no defenses in cmpool against torch's own bugs, here padded, dilated
  max pools whose windows can hold only padding (CPU backward writes out of bounds, may crash).
  If torch crashes, so may we. The fuzz test keeps leaving them out.
- Extra check before pushing: a separate random test with its own plain-torch reference (values,
  indices, parameter and input gradients, streams and their mid-input results). 15,000 cases on
  the CPU, 1,200 on a GPU, 2,400 on 2-4 gloo ranks and 600 on two GPUs all matched; four faults
  put in on purpose were all found. Two-GPU float32 training (15 steps) matched one GPU to 7e-6.
- Not done: 4-GPU benchmark; FSDP bodies are documented as unsupported, not detected.
- Next: nothing decided. Score-based selection was passed over for now.

## Before (2026-12-22): hardening, then a documentation site

On `dev` (D88). Order: CI (D87), fuzzing the body analysis, documentation site (D89); new
features after that (score-based selection first, then gated attention).

- CI: `.github/workflows/ci.yml`; its steps were rehearsed locally on Python 3.10 / torch 2.14 and
  3.14 / 2.15 (541 passed on each). Not pushed yet.
- Fuzzing: `tests/test_random_bodies.py` draws random programs over the analysis' allowlist;
  a body must be rejected with a ValueError or pool like the reference (values, gradients,
  streams). Found and fixed, all in 0.2.0: in-place ops through views or other names of a tensor
  (silently wrong), the batch size used as a number (silently wrong), `x.mT @ w` with a stack of
  matrices along the batch or a spatial axis, streams of bodies that write to their input, NaN
  gradients of a padded conv after a padded max pool on ragged batches, and raw TypeError /
  AssertionError for `cat(x.chunk(...))` and index lists. Afterwards about 27k accepted bodies
  matched; the 80 torchvision classifiers are accepted or rejected exactly as before.
- Documentation site (D89): `docs/` (guide, how it works, limitations, benchmarks, API), built with
  `uv run --group docs sphinx-build -W docs docs/_build`; `.github/workflows/docs.yml` publishes it
  from `main`. The README is down to 126 lines; its links to the site work once it is published
  (maintainer: set the repository's Pages source to "GitHub Actions").
- Release tooling from blobhoard: `release/` (export, guard, publish), `.claude/` and
  `release-guard.yml`. The guard checks `main` only after f4491da, and runs the tests in the
  current environment instead of installing torch again.
- `dev` pushed 2026-12-23; first CI, docs and guard runs green on every Python (3.10-3.14).
- 0.2.1 (2026-12-23): the fuzzing fixes and the documentation site. Checks before it: 560 CPU
  tests with the thorough profile, 61 GPU and slow tests.
- Released: on PyPI, GitHub Release, site live at https://lukekurlandski.com/cmpool/.
- Releases now use `release/publish.sh` (D90).
- **Attention pooling extended** (D91, 2026-12-23): `AttentionPool(C, hidden=, gated=, queries=)`,
  for 0.3.0 (version not bumped). One query costs the same as before (L40S). 1D at 16M positions,
  `hidden=128, gated=True`: training 1.6x slower, peak memory 1.5x, since that body is tiny; 2D
  8192^2: about 10% slower.
- Being built next to it: 2D/3D streaming and one input over several GPUs (`process_group`). They
  come before score-based selection, which the maintainer put off.
- **Later: score-based selection** (formerly planned for 0.3.0). Start with a short design note for
  the maintainer to review before any code: the API (a `MaxPool` option or a new module), how the
  score and feature channels are named, and how scores get a gradient (proposal: return them with
  the features and let the head weight by them). See `agent/experiments/issues-draft.md`.
- Optional, not decided: PyPI trusted publishing (retires `~/.pypi-token`), opening the drafted
  roadmap issues, a comparison with Streaming CNN for a paper.
- Known, documented: a padded max pool with kernel 2 and dilation > 1 can give NaN gradients on
  ragged batches (a window can hold only padding; the traced graph would need the slice start).
- Known, not fixed: `h + torch.arange(h.shape[1])` (a channel count lined up with a spatial axis)
  is accepted, though torch only runs it if the two sizes are equal.

## Released 0.2.0 (2026-12-13)

Merged `fast-h2d` into `main` (bc725ed direct tile copies, D85; 96ef1b2 results and READMEs),
version 0.2.0 (b0f403f), tag `v0.2.0`; `scripts/check.sh --all` passed (602), wheel
tested in a fresh venv. Pushed, on PyPI (`pip install cmpool==0.2.0` checked), GitHub
Release with the maintainer's one-line note.

All benchmarks and the demos' scaling were rerun on GPU 3 (L40S) on an idle machine with the new
code, no CPU pinning (pinning made 1D `Reduce` up to 2x slower). `Reduce` is 1.3-1.6x faster
than in 0.1.0; max unchanged; memory unchanged. Open follow-up: copies from 2D input with rows
over 32 KiB run at ~half speed on this machine (11-16 vs 25 GiB/s; address translation, best
guess); splitting each tile over two streams recovered 14 -> 19 GiB/s in a test; left out for now
(maintainer), worth an issue. Demo training (GH200/L40S mix) not rerun: AUC is not published.

## Released 0.1.0 (2026-12-11)

v0.1.0 tagged (b21e4a8), pushed, repo public at github.com/lkurlandski/cmpool, on PyPI
(`pip install cmpool` checked in a fresh venv), GitHub Release with a one-line note. Next
release: bump version in pyproject.toml, __init__.py, CITATION.cff (+ date-released), tag, push,
`UV_PUBLISH_TOKEN=$(cat ~/.pypi-token) uv publish`, `gh release create`. Maintainer should swap
the account-wide PyPI token for a cmpool-scoped one. Open: 1D inference benchmark; Python 3.14.

## Release prep (2026-12-11)

Maintainer decisions: GitHub repo renamed to `lkurlandski/cmpool` (maintainer renames it on
GitHub; then `git remote set-url origin git@github.com:lkurlandski/cmpool.git`); upload with
`uv publish` from this machine, TestPyPI first; `functional.merge_topk` made private (streaming
calls `_tile_topk`/`_merge_topk`), dead `_merge_bins` removed. Pre-release review done: README
(performance tables with 1D, `pip install cmpool`, absolute reference links for PyPI, Raff et al.
reference under Citing, typos), `pyproject.toml` URLs, `CITATION.cff` date/URL (date-released
2026-12-11: update if the release is later). Open: 1D inference benchmark not run (README shows
"-"); Python 3.14 classifier untested.

## README review (2026-12-11)

The maintainer is reviewing `README.md`. Everything through "Limitations" is
reviewed and revised. Inference results filled in (bc9ed2c, `bench.py --inference`, GPU 3).
**Fixed (2026-12-11):** host RSS grew per step at 2D 32768^2: torch's caching host allocator
gained a pinned block per call (~64 MiB) when the host ran ahead of the device, with one staging
buffer per tile (no_grad prefetch and Reduce with grad). Now `_tiling.Staging` owns two pinned
buffers per call, used in turn; pinned blocks and RSS stay flat over steps (all four paths at
16384^2, max no_grad at 32768^2). Not reproducible at test sizes, so the tests pin the two-buffer
bound instead. The stalled 2D mean run was likely the same host memory pressure. Step times not
re-measured (server too loaded; maintainer: don't bother). demos/README.md restructured in the
main README's style, awaiting review. README code: avoid comments, use `pycon` fences to show results.

## Now (2026-12-10): all three demos ran; accuracy results need a decision

Results: genome1d and mammogram2d in `/scratch/$USER/cmpool-demos/results-tigris/` (GH200), ct3d
in `results-l40s/` (L40S; it crashed on tigris from a host memory leak in `common.collate`, fixed
in 56210e6). All runs are to be repeated on one device before publishing; until then don't compare
times, or which runs OOM, across the two. `demos/README.md` Results is still pending.

- Memory: flat as designed on all three. genome1d is a clean win (AUC 0.903 vs 0.816 for naive on
  2 Mb; faster than naive at full size).
- Accuracy in 2D/3D is weak. The final attention models predict one class (accuracy equals the
  majority share: 0.583 mammogram2d, 0.578 ct3d). ct3d's AUCs (0.61-0.63, 161 test scans) are
  indistinguishable, the 2x downscaled naive run included. mammogram2d's max (0.683) vs naive
  half (0.632) mixes pool and resolution.
- **Decided (maintainer)**: present memory and time, not AUC. `demos/README.md` Results now has
  one figure and one table (max pooling, L40S, from `demos/scaling.py`; data in
  `demos/results/`), awaiting the maintainer's feedback. No full rerun of training needed.

The section below predates this.

## Before (2026-12-08): waiting for the demo runs on tigris

Release steps 1-6 and 8 are done; step 7 (demos) is running; step 9 is planned. Details of
finished work are in git history (commits up to ca8fdd0) and the sections below.

**Waiting on**: the three demo jobs on tigris (`demos/run_all.sbatch`, one GH200 each; the
maintainer submitted them). Results land in tigris's `/scratch/$USER/cmpool-demos/results/`
(`<demo>.jsonl`, `<demo>-<run>.log`, `scaling/<demo>.json`, `slurm-<job>.out`). Setup and
plan: `agent/workflow.md` (tigris), `agent/experiments/demos.md` (runs, estimates: genome1d
~6.6 h, mammogram2d ~4.2 h, ct3d ~8.2 h on an L40S). The main server holds no results (the
preliminary ones were deleted); datasets and `test-*` subsets in `/scratch/$USER/cmpool-demos/`
are kept.

**Next, when the jobs finish** (ask the maintainer to confirm they did, or check the logs):

1. Check each job ended cleanly (`slurm-*.out`, any `FAILED` in `run_all.sh` output, OOM
   records that were not expected: naive/checkpoint at full size may OOM by design).
2. Copy the results to the main server, e.g. `/scratch/$USER/cmpool-demos/results-tigris/`.
   Summarize with the current `demos/summarize.py` (the tigris checkout may predate ca8fdd0,
   which added accuracy, AUC by epoch, eval memory): `uv run --group demos python -m
   demos.summarize DIR`; plot with `uv run --with matplotlib python demos/benchmarks/plot.py
   DIR/scaling` (if the job's own plotting failed, e.g. no network on the node).
3. Write up: the pending Results section in `demos/README.md` (its HTML comment lists what
   goes in: table, scaling figure, findings on memory, max vs attention, the cost of
   cropping/downscaling for naive). Setup notes and estimates vs actual in
   `agent/experiments/demos.md`. Then point `demos/run_all.sh`'s comment to `demos/README.md`
   instead of `agent/experiments/demos.md`.
4. Review with the maintainer; then step 9 (dev-material move, plan in
   `agent/experiments/step9-dev-material-plan.md`), then hosting items.

**Release cleanup done** (2026-12-09, work list worked through without oversight, commits
2-12 after 47af757): benchmarks README without development history; demo data under
`CMPOOL_DEMOS_DIR` (set by `run_all.sbatch` to `/scratch/$USER/cmpool-demos`; export it on the
main server); `design.md` without unbuilt plans, open questions or the API listing;
`body-validation.md` as a reference; no development references in public files (src/tests
were already clean); stale `algorithm="auto"` removed from `limits.md`; README and guide
snippets run from a clean venv with the wheel; `CONTRIBUTING.md` drafted (needs the
maintainer's review); `scripts/release-tree.sh` (allowlist export, dev only) with a passing
dry run; roadmap ideas drafted as issues (`agent/experiments/issues-draft.md`).

Then (D82, maintainer's review): docs cut down to a skimmable README (features, API, usage,
algorithms, limitations) plus docstrings; `docs/guide.md` and `docs/limits.md` removed;
`design.md`, `body-validation.md`, `prior-work.md` dev-only; `CONTRIBUTING.md` only how to run
checks, benchmarks, demos; `CITATION.cff` without Raff et al. (credited in docstrings).

**Docs** (D84, 2026-12-09): README restructured; `CHANGELOG.md` and `CONTRIBUTING.md` removed
(release notes on GitHub Releases, release steps in `agent/workflow.md`). The README leads with
CNNs "or any network that slides over its input"; the exact rule is in "Bodies". Pending: a
hero graphic (the maintainer is making it).

**Layout** (D83, 2026-12-09): one branch `main` with the full history; development material
untracked (`.git/info/exclude`); features on branches merged into `main`; releases are tags.
No release yet: `v0.1.0` is tagged at the first public release.

**Open decisions for the maintainer**:

- Review the issue drafts; when to open them.
- Hosting: project URLs in `pyproject.toml`, `CITATION.cff` date and URL, README links made
  absolute (PyPI breaks the 9 relative ones), hosted CI or not.
- Paper venue: after the release (D80).

## Current milestone: release work (D63)

Reassessment done (2026-12-07): no Proposed decisions remain; M6 and other features became
"Ideas" (`agent/scope-and-roadmap.md`), not milestones. The release work list is in the same
file. Planned order (correctness and structure first, then docs, packaging last):

1. Done: `-inf` winners. Masked positions used to be `-inf` too, so a valid `-inf` could lose to
   one: grid bins of `-inf` returned a position outside the bin (even in 1D), and in 2D/3D a
   global or top-k winner could land past the sample's edge, where the recompute read junk (wrong
   value, not only index). Fixed exactly: `_first_max` takes the max over valid positions only,
   top-k sorts valid positions first, and invalid candidates get their flat position offset by
   2^62 so merges rank them last. Regression tests fail without the fix (7/15). Cost (L40S, one
   GPU): memory unchanged; 1D and 3D within noise; 2D max +~2%, top-4 +~4%.
2. Done: test analysis (`agent/experiments/test-analysis.md`). Coverage (91% overall; `analysis.py`
   84% -> 98%), a mutmut pass (no real hole beyond special values), a matrix of ops x axes with
   every gap filled. Special-value probes found two bugs, fixed with regression tests: grid bins
   dropped NaN across tiles; NaN/inf junk past a sample's end gave NaN gradients (it now reads as
   `pad_value`, 0, whenever gradients flow; +1% on seq1d mean at 2^26). Lesson: continuous random
   inputs through Tanh bodies never reach the merges with special values.
3. Done: organization, simplification, API audit (`agent/experiments/step3-proposal.md`,
   approved 2026-12-07). Implementation modules are private (D64); the shared runtime lives in
   `_tiling.py`; `Geometry`'s public surface is trimmed and the functionals lost `device=`
   (D65); streams resolve the body once per call; the grid merge lost a copy (2D, B=4, 4096^2,
   L40S: grid 4/8/16 from 20/45/90 ms to 15/31/62 ms, peak memory equal or lower); a dead
   check in the analysis is gone. `normalize_lengths` stays in `_reference.py` (moving it
   would make `_tiling` -> `_validation` -> `_reference` import in a cycle).
4. Done: oldest supported versions. torch 2.14.1 / Python 3.10.19 in a separate venv (recipe in
   `agent/workflow.md`): full suite with `--all` settings passes (520, GPU and slow included);
   ty with `--python-version 3.10` passes; both demos (eager, compile, padded, attention,
   streaming) run. No code changes needed. Older torch (default suite, Python 3.10): 2.13 passes.
   2.11-2.12: 2 fail, a torch bug (inductor's on-disk cache ignores the autocast dtype, so a
   body compiled under fp16 runs fp16 under bf16 too; passes with the cache off). <= 2.10: also
   no body gradients under autocast (likely autocast's weight-cast cache filled during the
   no-grad search and reused by the recompute; `torch.clear_autocast_cache()` after the search
   would probably fix it, unverified); 2.8 and older also fx tracing differences (3 analysis
   tests); 2.4-2.6: also compile failures (no working Triton in that env); <= 2.3: import fails
   (`F.rms_norm`). Support stays 2.14+ (D26); 2.13 is known to work.
5. Done, pending review: `agent/prior-work.md` (26 references, one section per part of cmpool;
   Raff et al. credited for the recompute). No packaged library does the generic winner
   recompute; closest are Streaming CNN (whole-network tiling, output map kept) and IPS (top-M
   fixed patches by a separate scorer). Name: `cmpool` is free on PyPI; GitHub has only trivial
   repos of that name (one a C memory allocator). Maintainer: keep `cmpool` (D66).
   Maintainer is considering a paper (MLSys or JOSS); see "Paper" in the roadmap's release
   work: it shapes steps 7-9.
6. Done: rough edges, `docs/limits.md` (see the overnight run above).
7. Real-world demos: proposal of tasks/datasets first (size, licence, server limits). Review the
   current benchmarks before release too (maintainer, 2026-12-07): they should be synthetic and
   test the library alone, but their bodies are the demo bodies (D52), e.g. `seq1d-*` start with
   a byte `nn.Embedding`, whose backward speed depends on the data (many equal ids are slow), so
   timings partly measure the model. Practical-task benchmarks become a separate line later.
8. User docs: README and user guide; tighten the rest for the public.
9. Dev material to a `dev` branch, packaging, CHANGELOG, `CITATION.cff`; hosting and CI are the
   maintainer's call.

M9 (padded bodies) is done and approved; its summary follows.

M9 so far:

- Design note `agent/experiments/m9-padded-bodies.md` (D59-D62, Accepted), revised after the
  maintainer's review: principles P1 (locality) and P2 (cmpool sees every padded op), explicit
  `traced=True` with traced-graph checks, `ceil_mode` and `count_include_pad=False` now
  supported (survey of 1436 timm/torchvision models). Approved by the maintainer.
- Chunk 1 done. `Geometry` has `padding` ((left, right) per dim) and `min_size`; `conv(padding=,
  ceil_mode=)` (ceil_mode stored as right padding; raises past torch's half-kernel bound),
  `merge` (same stride and output count, hull window), `input_range` unclipped, `input_window`
  clipped at 0, `input_slice` (hull, start on the stride grid, clipped at 0), `input_extent` (one
  slice size), `Tile.out_offset`. Unpadded geometry unchanged. Tests: a token simulation tracks
  each padding position, with masks at the sample's end and junk past `x`; tiles (and one-output
  windows) match the whole sample for random stacks with pads, crops, ceil_mode and residual
  merges; output sizes match torch's conv/max/avg pools.
- Chunk 2 done (`analysis.py`). `analyze(traced=)`: padded convs (int, tuple, "same",
  functional), padded/ceil_mode max and avg pools (count_include_pad either way, divisor_override),
  constant pads (modules, `F.pad`) are inferred; without `traced=True` the first padded layer is
  rejected with a message naming the flag. Merges use `Geometry.merge`. Rejected with their own
  reasons: reflect/replicate (not yet), circular (not local), resampling, negative `F.pad`;
  padding seen with strict=False (modules, layers before the unknown op, or a padded geometry)
  and padded `@local` modules (P2). `Analysis.graph`: traced copy called as `(x, ends)` with
  `_mask_end` before each padded op and `_avg_divisor` after padded avg pools (masks are inserted
  before divisor fixes; the reverse hid pools from later masks). Contract checks: train vs eval
  trace, attribute writes during tracing (once per body); `refresh(body, analysis)` raises on
  body/global hooks and re-analyzes after replaced modules, tensors or forwards (for chunk 3).
  Masks count positions from the slice start without a min_size gate (samples are at least
  min_size long). Tests: hypothesis over random padded 1D/2D stacks incl. residual blocks
  (masked graph on ragged batches with junk equals per-sample torch on the whole input and on
  stride-aligned slices; thorough profile passes; disabling masks or the divisor fix fails it).
- Chunk 3 done (pool code). `traced=` on `max_pool`, `reduce`, `MaxPool`, `Reduce`: the pool
  runs `Analysis.graph(x, ends)` (ends relative to each slice start, no host-device copy per
  tile); with `traced=True` each call refreshes the analysis first, then compares the pool's
  geometry ("body changed since its pool was made"). Tiles crop `out_offset` and the output
  shape is checked against `num_outputs(slice)`; slices may start past the end of `x`. Recompute
  windows per the design note (padded: clamped gather). Short samples use `min_size` (pool,
  tile plan, default tile size, reference). Masked graph: a padded max pool's outputs past the
  sample's end are zeroed (else NaN weight gradients); avg divisor computed in >= float32 (it
  was cast to the input dtype, off by 1e-9 in float64). Streams raise NotImplementedError with
  traced=True (chunk 4). Tests (`tests/test_padded.py`): hypothesis over random padded 1D/2D
  bodies (convs, "same", residual blocks; avg/max pools and constant pads in a values-only test
  because they tie): max/top-k/grid values, indices and gradients, mean/attention reduce, ragged
  lengths, random tiles; ResNet-style 2D stem and blocks; outputs reading only padding;
  pad_value to min_size; the flag; refresh after replaced submodules and hooks; compile (2
  graphs over 6 input sizes), CPU autocast, GPU constant memory. Full `--all` passes (329).
- Chunk 4a done (streams, probes). Streams take `traced` from their pool: tile starts follow
  `input_slice` (the step between tiles is no longer constant), outputs are cropped by the
  offset, full tiles pass their own end as the sample end (their outputs never read past it),
  and `result` folds as many trailing tiles as the end padding needs. Probes and `check(x)` run
  the refreshed traced graph for traced pools; the tiling probe cuts slices as tiles do
  (`input_slice`, at least `min_size` of real input). Tests: random padded bodies and chunkings
  (thorough profile passes; fixed-step tiles or one trailing tile fail them), wide end padding
  with pad_value, probes pass on random padded bodies and catch a misdeclared `@local` module,
  `verify` on traced pools.
- Chunk 4b done. `demos/image2d/train.py --padded` (padding=1 convs, traced=True). Benchmark
  case `image2d-padded` and `--traced` (`demos/benchmarks/README.md`, "Padded bodies"): the
  traced graph alone costs nothing measurable; padding costs 6-9% on large 2D inputs, same peak
  memory. The first run was 1.3-1.6x slower: `_valid` built its constants with `torch.tensor(...,
  device=)`, a host copy that synced the stream per padded op per tile; now Python scalars, and a
  GPU test checks that cmpool's syncs do not grow with the number of tiles. Docs: design.md
  (geometry, tiles, recompute, lengths, API, streams), body-validation.md (P1/P2, padded
  composition and merges, support table, section 6 on the `traced=True` contract and rough
  edges), README ("Bodies"), roadmap.
- Maintainer review (2026-12-07): approved. Rough edges must be documented very explicitly, in
  code or docs: the `traced` docstring (`functional.max_pool`) now lists them, numbered, matching
  body-validation.md section 6. Doc fine-tuning can wait.

Milestone order from here (D50, D57): M8a (done) -> M8b
(profile-driven optimizations) -> M9 (padded bodies; design note first) -> reassess before
release. M6 and the Triton kernel come after release.

M8a plan: (1) benchmark harness (memory and time vs input size; cmpool vs naive vs plain
checkpointing; GPU idle check); (2) profile the baseline (host slicing, copies, body, merge,
recompute): transfer- or compute-bound?; (3) prefetch: maintainer is unsure it is needed. Try it
only if simple and reliable, and keep it only if the benchmark shows a gain; (4) default tile size
from a sweep, docs.

M8a so far:

- Chunk 1 done. `demos/benchmarks/bench.py`: cases `seq1d-gated` (demo body), `seq1d-deep`
  (4 strided convs, R=1020, S=256), `image2d` (demo body); ops max/mean; methods cmpool, naive,
  `checkpoint_sequential` per layer; pinned host input for all; median step time and peak memory
  above the pre-step baseline; OOM recorded and larger sizes skipped; table plus `--out` JSON.
  Idle check (D33) via `nvidia-smi`: refuses if any GPU is above 5% utilization or the
  benchmark GPU holds > 1 GiB; re-checked at the end (warning, recorded in the JSON).
  `--skip-idle-check` for smoke tests only.
- Chunk 2 done (profile): `agent/experiments/m8a-profile.md`. Fixed: host tile slices and
  recompute windows are staged in pinned memory and copied asynchronously (`_to_device`); no
  per-tile device syncs (tile starts as Python ints, `_unravel` instead of `unravel_index`);
  attention partial uses multiply-and-sum instead of einsum. Bench gained `volume3d` and
  `--op attention`. With tuned tiles: 1D max 3-4x faster than naive, 2D max on par; dense
  reductions ~1.3x naive in 1D and slower in 2D/3D (two passes per tile, padding/halo waste,
  copies serialized with compute). The 2^16 default tile is far too small (3D: one output per
  tile).

- Chunk 3 done (prefetch): `_prefetch` copies the next tile on a side CUDA stream in the search
  pass and in dense reductions under `no_grad` (not with grad: the checkpoint would keep every
  prefetched input). 3D max training 141 -> 111 ms, 3D mean inference 109 -> 70 ms; neutral in
  1D/2D (host staging of strided slices is now the limit). Tests: 2D host input (pinned and
  pageable) over many tiles, reductions under no_grad, and a CUDA sanitizer run (subprocess)
  that fails if the stream wait is removed. Results in `agent/experiments/m8a-profile.md`.

Scope of the benchmarks (D52): max, mean and attention, each in 1D, 2D and 3D, memory and time;
the full suite comes after the tile-size default.

- Chunk 4 step 1 done (experiment, no code kept): a smaller last tile gives no gain in 1D/2D
  and 5-10% (max) / 18-29% (mean) in 3D at 188^3 tiles (`agent/experiments/m8a-profile.md`).
  Maintainer: keep it simple. D53: eager bodies get the last tile cut to its outputs; compiled
  bodies keep full padded tiles. Implemented in `_run_tile`; a verify test switched from sum to
  logsumexp (its invalid body only showed through padding).

- Chunk 4 step 2 done: tile-size sweep (idle GPUs; `bench.py --tile-sizes`). D54 (Proposed):
  default tile 2^19 in 1D, 1024^2 in 2D, 256^3 in 3D, each side at least 4 halos and R. Old
  default was 2-250x slower than the best tile. Results in `agent/experiments/m8a-profile.md`.

- Full benchmark run (D52 plus top-4): 1D/2D/3D x max/top-4/mean/attention vs naive and
  per-layer checkpointing. Results, figures (stacked memory/time panels, log scales) and
  findings in `demos/benchmarks/README.md`; raw JSON in `demos/benchmarks/results/`;
  `plot.py` draws the figures. D55 (Accepted, supersedes D33): benchmarks need one free GPU.

Maintainer review of M8a: default tile = fastest measured (D56, supersedes D54: 2^19,
2048^2, 352^3); time cost stated plainly in `README.md` ("What it costs"). D52, D53, D55
Accepted. M8a done.

## Next session: M8b (profile-driven optimizations), before M9

Maintainer: light optimization; keep the balance between simplicity and performance; no
fragile or complex machinery likely to break with future changes. Each change must show a
measured gain in the benchmark, or it is dropped.

1. Rerun the 2D and 3D benchmarks with the D56 tiles (> 10 min: ask, run in the background on
   one free GPU), regenerate figures, update the numbers in both READMEs.
2. Candidates, from the M8a profile (`agent/experiments/m8a-profile.md`):
   - Winner deduplication in the recompute (D31): 3D top-4 holds B*C_out*k = 1024 windows of
     60^3 (1.9 GiB); distinct windows are fewer.
   - Host staging: 2D/3D are bound by copying strided host slices into pinned memory on the
     CPU (3D: 1.7 GB per step at ~17 GB/s). Cheap options first (e.g. fewer, larger copies).
   - Dense reductions run each tile's forward twice (D47); look only for simple savings.
   Profile first, pick the largest simple win, measure, keep or drop.

M8b so far (2026-12-07; details in `agent/experiments/m8b-profile.md`):

- Winner deduplication: dropped (D58, Proposed). 97-100% of winner windows are distinct on the
  benchmark inputs (measured on the CPU; device-independent).
- Host staging: no change. Strided slices copy near memcpy speed; the GPU profile shows no
  pinned-allocation cost; transfers are about half the 3D device time (halo volume).
- Dense reductions: nothing simple to save.
- Kept: recompute windows gathered through an `unfold` view (one index per window, not per
  element). 3D max 69 -> 54 ms, 3D top-4 144 -> 94 ms; 1D/2D within noise.
- Item 1 done: 2D/3D cmpool rows rerun (D56 tiles + gather), merged into the results JSON
  (naive/checkpoint rows unchanged), figures and both READMEs updated. At the largest size naive
  fits, cmpool time / naive: 2D max 0.66 -> 0.38x, top-4 0.56 -> 0.43x, mean 1.85 -> 1.64x,
  attention 2.08 -> 1.59x; 3D max 1.03 -> 0.70x, top-4 1.10 -> 0.81x, mean/attention 2.8 ->
  2.6x. Memory still flat (2D 432-544 MiB, 3D 1.4-1.9 GiB).

M8b approved by the maintainer (D58 stays Proposed). Next session: M9 (padded bodies; design
note first).

## M7 (adaptive grid): done and approved by the maintainer

M7 plan (D51): (1) `functional.max_pool(output_size=)` and the reference, with
equivalence tests; (2) `MaxPool(output_size=)`, `verify`, streams reject a grid, compile,
autocast and constant-memory tests; (3) demo option and docs (design sections 3, 4, 6).
Top-k per bin stays out.

M7 so far:

- Chunk 1 done. `output_size` on `functional.max_pool`: per-sample adaptive bins
  (`_adaptive_bins`), per-tile per-bin max one dim at a time with earliest-raster ties
  (`_merge_bins`), elementwise merge across tiles, recompute reused with
  `B*C_out*prod(output_size)` windows. `reference_max_pool(output_size=)` uses explicit bins and
  is checked against `F.adaptive_max_pool{1,2,3}d`. Tests: hypothesis equivalence 1D/2D/3D now
  draws global / top-k / grid (thorough profile passes), grid of ones equals global, tile-size
  invariance, shapes, grids finer than the outputs, per-sample bins, cross-tile ties, bad args.
- Chunk 2 done. `MaxPool(output_size=)`, `verify` checks grids, `MaxPool.stream()` raises for a
  grid. Tests: module and verify with grids; compile (2 graphs over 7 lengths), autocast (CPU
  bf16; GPU fp16/bf16, eager and inductor) and GPU constant memory are parametrized over a grid.
- Chunk 3 done. `demos/image2d/train.py --pool grid` uses `MaxPool(output_size=2)` (a 2x2 grid
  per image, adaptive to its size): 100% accuracy by step 80, peak device memory 111 MiB eager,
  57 MiB with `--compile`. `design.md` sections 3, 4, 6 and 7 describe grids.

M7 approved by the maintainer; D51 Accepted.

## M5 (streaming inference): done and approved by the maintainer

D49 Accepted, including blocking chunk copies (no non-blocking stream copies planned).

M5 plan: (1) refactor: running top-k merge as a helper, reduction `combine` split into `merge` +
`finish`; (2) `Stream` with `MaxPool.stream()` / `Reduce.stream()` and tests; (3) docs.

M5 so far:

- All three chunks done. `src/cmpool/streaming.py`: `Stream` (D49) with
  `update(chunk)`, `result(return_indices=)` (non-consuming, callable mid-stream) and `length`.
  It fills a one-tile device buffer and folds each full tile into the running top-k or reduction
  partial, so the body sees one shape. Design section 7 describes it.
  Tests (`tests/test_streaming.py`): hypothesis equivalence with the pool's forward over random
  bodies (incl. stride > receptive field), all ops incl. top-3, tile sizes and chunkings (empty
  chunks included; thorough profile passes); mid-stream results; pad_value; ties; reused chunk
  buffer; errors; compile (1 graph over 4 stream lengths); pinned host chunks with a GPU body;
  constant memory (GPU, 200k vs 1.6M positions, ratio < 1.1).
- Review follow-up (chunk 4): fixed two bugs. A stream started under `torch.inference_mode`
  failed when updated outside it (the tile buffer is now never an inference tensor), and a
  compiled caller traced into `update` with graph breaks (`update`/`result` are now behind
  `torch.compiler.disable`, and `compile_options=None` compiles the body under a compiled caller,
  as in the pools). New tests: inference mode in any call, compiled caller (stream skipped, body
  compiled with None), inductor on GPU, autocast (CPU bf16; GPU fp16/bf16, eager and inductor;
  max and attention), memmap chunks. The 1D demo now classifies 20 MB files by streaming them
  from disk through one pinned buffer (logits equal the forward's; 41 MiB peak).


## M4 (dense reductions): done and approved by the maintainer

Plan: (1) `functional.reduce` with sum/mean/logsumexp; (2) `AttentionPool` with online-softmax
combine; (3) `Reduce` module, `verify`, memory/autocast/compile/DDP tests; (4) demo and docs.

M4 so far:

- Chunks 1-3 done (one commit). `functional.reduce` and `cmpool.Reduce` (D47, Proposed): each
  tile runs (move, body, mask, partials) under non-reentrant checkpoint with
  `preserve_rng_state=False` (D48, Proposed); partials combine with plain autograd. Ops: sum, mean,
  logsumexp, `cmpool.AttentionPool(C)` (zero-init learned query; tile partials are (max, sumexp,
  weighted sum) with a detached max). `src/cmpool/reductions.py` holds the ops; setup and tiling
  in `functional.py` are now shared with `max_pool` (`_prepare`, `_tile_plan`, `_run_tile`).
  `reference_reduce` in `_reference.py`; `verify` accepts a `Reduce`.
  Tests (`tests/test_reductions.py`): hypothesis equivalence 1D/2D/3D (values, grads for x,
  params, query; lengths; tile sizes; thorough profile passes), pad_value, finite grads for
  tiles without valid positions, backward runs each tile once more, compile under checkpoint (1
  graph over 5 input sizes), autocast CPU/GPU eager/compiled, host input with GPU body, constant
  memory (GPU: 10.4 -> 10.5 MiB from 200k to 1.6M elements; naive 67 -> 539 MiB). Module, verify
  and 2-process DDP tests (attention reduce) in their files.
- `scripts/check.sh` now caps CPU threads at 16 (`OMP_NUM_THREADS`); torch used all 64 cores.
- Chunk 4 done. `demos/seq1d/train.py --pool attention` uses `Reduce` with `AttentionPool`:
  100% accuracy by step 75 on inputs up to 2 MB, peak device memory 241 MiB eager, 184 MiB with
  `--compile` (max pool: 187 MiB). `design.md` sections 5, 6 and 10 describe the API,
  precision, attention definition and the compile caveat.

M4 approved by the maintainer. D47 and D48 stay Proposed (not individually discussed).

## M3 (top-k + N-d): done and approved by the maintainer

Plan: (1) top-k in `max_pool`, `MaxPool`, `verify`; (2) N-d: 3D coverage (tiling with halos
already works in N-d since M1; add 3D equivalence tests and check analysis on 3D layers); (3) 2D
demo in `demos/image2d/` (synthetic gigapixel-style task).

M3 so far:

- Chunk 1 (top-k) done. `k=None | int` on `max_pool` and `MaxPool` (D46, Proposed: `k=None` is
  global max without a k axis; an int adds one). Running top-k merge with explicit tie-breaking,
  recompute over `B*C_out*k` windows, early error for samples with fewer than `k` positions,
  `verify` compares top-k. Tests: hypothesis equivalence now draws `k` (1D and 2D), tile
  invariance, 2D cross-tile ties, shapes, bad `k`, module and verify.
- Chunk 2 (3D) done. No library changes were needed: tiling with halos and indices were N-d from
  M1, and the analysis already knew the 3D conv/pool layers. Added a hypothesis 3D equivalence
  test (values, indices, grads, lengths, `k`, tile sizes) and 3D to the analysis property test.
- Chunk 3 (2D demo) done. `demos/image2d/train.py`: uint8 RGB images up to 8192x8192 (ragged
  height and width via `(B, 2)` lengths) in pinned host memory; 4-layer strided conv body
  (inferred geometry R=60, S=16), `MaxPool(k=4)`, linear head over the top-4 values; bf16
  autocast. Synthetic task: positives hold a 64x64 striped patch. 100% accuracy by step 40; peak
  device memory 121 MiB eager, 153 MiB with `--compile`. About 2.9 s/step, of which ~2.3 s is
  generating the synthetic batch on the CPU.

M3 approved by the maintainer. D46 stays Proposed (see open questions).

## M2 (validation): done and approved by the maintainer

M2 done and approved by the maintainer. Plan: (1) static analysis, (2) probes, `strict=False`,
`pool.check()`, (3) docs and error-message polish. All done.

M2 so far:

- `src/cmpool/analysis.py`: fx-based static analysis (D44). `analyze(body)` infers the geometry
  and records the mode-sensitive modules, or raises a `ValueError` naming the module path (and
  the user's source line for functions), the reason and a fix. Allowlist: conv/max/avg pools
  (modules and functional, padding 0), pointwise ops and activations, Linear/LayerNorm/RMSNorm/
  softmax/reductions over feature axes, Embedding, permute/transpose/squeeze/flatten/unflatten,
  chunk/split/cat/stack along features, constant crops (D24), branch merges with equal
  geometry. Rejects norms over space, global pools, attention, RNNs, padding/resampling,
  positional constants, size-dependent code, reshape/view, functional dropout/batch norm,
  randomness, and anything unknown.
- `@cmpool.local(receptive_field=, stride=)` declares an opaque module (exact class only).
- `geometry` is now optional in `max_pool` and `MaxPool`; if given it must match the inference.
  `MaxPool` analyzes at construction. The per-forward train/eval check uses the recorded modules.
- The demo uses inferred geometry.
- Probes (`cmpool.validation.probe`, D45): shape, determinism, batch independence, receptive
  field (single-position perturbation), tiling (sub-window vs full crop). `strict=False` on
  `max_pool` and `MaxPool` allows ops static analysis can't follow (with a warning, explicit
  geometry required) and probes the body on first use; `MaxPool.check(x)` runs them on demand.
  Tests: each probe catches a falsely declared body; strict=False end to end.

Accepted by the maintainer (D44, D45): fx-only analysis, per-body cache, `strict` also on the
functional, `check(x)` takes an input, proven bodies are not probed automatically, unproven bodies
need explicit geometry.
- Tests: hypothesis property test (random 1D/2D conv/pool/crop stacks: inferred geometry equals
  the composition and predicts real output sizes), accept/reject tables, caching, `@local`.
- Polish (chunk 3): error messages reviewed by triggering each kind. No decision IDs in user-facing
  text; `view`/`reshape` that pass the input's size are now "cannot follow" (so `strict=False`
  accepts them, as D45 says) instead of a hard size-dependence error; the `strict=False` warning
  states the problem without repeating "pass strict=False"; batch-independence advice no longer
  suggests per-sample norms (GroupNorm is rejected). `body-validation.md` now matches the code
  (full allow/reject tables, real message examples, probe details; the tiling probe covers shift
  equivariance, so there is no separate shift probe).

M1 (1D global max pool) done and approved by the maintainer.

M0 (scaffolding) done and approved by the maintainer.

M0 delivered:

- Repo, `pyproject.toml` (torch >= 2.14, Python >= 3.10, BSD-3), `scripts/check.sh` (ruff, ty,
  pytest), hypothesis profiles (`HYPOTHESIS_PROFILE=thorough`).
- `src/cmpool/_geometry.py`: `Geometry` (conv/crop/chain, num_outputs, input_range/window/extent,
  outputs_per_tile), `Tile`, `TilePlan`. Property-tested against a brute-force dependency
  simulation.
- `src/cmpool/_reference.py`: naive per-sample reference (`reference_max_pool`, `normalize_lengths`)
  with sanity tests against plain torch.
- Process docs: `agent/style.md`, `agent/workflow.md`, decisions D32-D38.
- torch.compile experiment: `agent/experiments/m0-compile.md`. Decided: graph break at the pool,
  body compiled internally, `compile_options` (D42); autocast is a core requirement (D41); keep
  ruff format (D40).

M1 delivered:

- `cmpool.functional.max_pool` and `cmpool.MaxPool` (global max, k=1): explicit geometry, lengths,
  `pad_value`, `tile_size`, `device`, `return_indices`, off-device input (CPU, pinned, memmap),
  fixed-shape recompute (`B*C_out` windows), train/eval check (module walk for BatchNorm/Dropout
  until static analysis in M2), shape checks that reject a wrong geometry. N-d throughout; ties
  compare positions explicitly (tiles are not visited in global raster order in N-d).
- `compile_options` (D42): the pool runs behind `torch.compiler.disable`; the body runs through
  a per-body compiled copy of `_call(body, x)` (D43), so nothing is stored on the module (clean
  state_dict and deepcopy) and each body has its own recompile budget.
  Tests: dict options match eager with exactly 2 graphs over 7 lengths; 4 architectures under
  `recompile_limit=3` never hit it; False never compiles; None
  compiles only under a compiled caller (slow test: CPU inductor); inductor on GPU matches eager;
  `reduce-overhead` still launches CUDA graphs around the pool (checked with the profiler,
  closing the M0 carry-over).
- Autocast (D41): tests check that every body call in both passes runs in the autocast dtype
  (CPU bf16; GPU fp16/bf16, eager and compiled), values match the reference under the same
  autocast, and parameter grads stay fp32.
- Constant memory (GPU test): training-step peak with pinned host input is flat from 200k to
  1.6M elements (1.76 MiB both; naive full materialization: 67 -> 538 MiB).
- DDP: 2-process gloo test, gradients of a DDP-wrapped model with `MaxPool` (and lengths) match
  a single process on the full batch.
- `cmpool.verify(pool, x, lengths=, atol=, rtol=)` -> `VerifyReport(ok, max_value_err,
  index_mismatches, max_grad_err)` in `validation.py` (static analysis and probes join it in M2).
  Defaults atol=1e-5, rtol=1e-4; docstring says to loosen for TF32/AMP.
- 1D demo `demos/seq1d/train.py`: byte classifier (embedding + gated conv k=512 s=512 inside
  the body, uint8 pinned host input, bf16 autocast). Synthetic task: positives hold a 2 KiB
  low-byte region. Reaches 100% accuracy on inputs up to 2 MB in < 300 steps; peak device memory
  187 MiB; eager and `--compile` both work. (A planted 32-byte motif was not learnable by this
  linear-per-window architecture, hence the region task.)
- Tests: hypothesis equivalence vs the reference in 1D and 2D (values, indices, grads for params
  and `x`), tiling invariance, ties (incl. 2D raster order across tiles), padding, memmap, host
  input with GPU body.

Reviewed by the maintainer: the API calls below were accepted. Review follow-up (D43): full tiles
always (no smaller tile for short inputs), one compiled `_call` copy per body so each body has
its own dynamo recompile budget, batch sizes fixed under compile (ragged last batch uncompiled).

Small API calls made (accepted):

- `k`, `output_size`, `strict` are left out of the signatures until their milestones (M3/M7/M2),
  so nothing accepts an option it cannot honor. `geometry` is required until M2.
- `pad_value` is a `MaxPool` constructor argument (design.md listed it only on the functional).

Next: M3 (top-k + N-d).

## Open questions for the maintainer

- D46: `k=None` default instead of the draft's `k=1`. Maintainer is unsure; kept for now, may
  switch later. Stable sort for top-k ties agreed; opt-in native `topk` flag only if M8
  profiling shows the sort matters.

## Known issues

- None open.
