# What the tests miss (2026-12-24)

`mutate.py` puts one fault at a time into cmpool (a condition always true or false, a guard removed,
an operand dropped, `<` for `<=`, a number off by one, a call removed) and runs every test that
reaches the line. The earlier run (`../test-analysis.md`) left out `_analysis.py`, where many of the
silent bugs since were.

## Result

All 2,953 faults that the tool can make were tried: 2,694 on lines that the CPU tests reach, 183 that
only the GPU tests reach, and 76 that only processes started by the distributed tests can reach.
GPU tests also ran on the faults that the CPU tests missed, where they reach the line.

- **No bug in cmpool was found.** Every new test passed on the code as it was.
- The CPU tests missed 448 faults (17%). Those that could hide wrong results have tests now, checked
  against the faulty copies. About 300 are left. They were read one by one, not tried: speed, caches,
  second checks, worse error messages, `repr`, the constants of the dropout hash.
- Left open, as no test could be made to fail reliably: faults in `_attributes` that need Python to
  reuse the address of a freed object (B23).

What a bug could have done unnoticed, before:

| Where | What |
|---|---|
| `verify` | not compare values, gradients (all, or all but the last) or indices |
| `strict=True` | accept an unproven body if `geometry` is given |
| The analysis | accept many operations along the batch or a spatial axis (softmax, `split`, norms, ...) |
| Padded pools | `F.max_pool1d(ceil_mode=True)` and other functional forms: wrong at a sample's end |
| `@cmpool.local`, `strict=False` | padded pools inside |
| `traced=True` | some kinds of hooks silently not run; in-place changes of views from modules |
| Backward | a replaced parameter, or changed attention weights |
| Pinned input | memory reused before its copy to the GPU was done; errors of the copy ignored |
| `process_group` | ranks with different autocast or attention modules |

## What it says about the tests

They checked well that allowed things work, and poorly that everything else is rejected.
`tests/test_rejections.py` now generates that side from the analysis' tables, as D100 did for the
other: every operation that takes an axis is tried along the batch and spatial axes.

Line coverage says little: `_analysis.py` had 98%.

A fault can only be put into code that exists, so this does not find missing checks. B9, B10 and B12 of
`../fuzzing/findings.md` were of that kind. That needs the list of what cmpool promises.

## Running it

Record coverage per test (the files run side by side), then run the faults. Repeat it for a module
after larger changes there (`--only _analysis.py`), rather than for everything.

    ls -S tests/test_*.py | OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= xargs -P 8 -I{} sh -c \
      'COVERAGE_FILE=DIR/.coverage.$(basename {} .py) .venv/bin/python -m pytest -q {} \
       --cov=cmpool --cov-branch --cov-context=test --cov-report='
    .venv/bin/python -m coverage combine --keep --data-file=DIR/all DIR/.coverage.*
    taskset -c 0-7 .venv/bin/python agent/experiments/mutation/mutate.py DIR/all OUT \
      --per-file 5000 --workers 8

On 8 cores, 2,324 faults took 100 minutes, the 505 with GPU tests 12, and the 76 distributed ones 5 (4
workers). Keep `taskset`: the distributed tests start more processes than there are workers.
