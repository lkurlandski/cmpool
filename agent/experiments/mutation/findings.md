# What the CPU tests miss (2026-12-24)

`mutate.py` puts one fault at a time into cmpool (a condition always true or false, a guard removed,
an operand dropped, `<` for `<=`, a number off by one, a call removed) and runs every CPU test that
reaches the line. The earlier run (`../test-analysis.md`) left out `_analysis.py`, where many of the
silent bugs since were.

## Result

400 random faults of the 2,694 on lines the CPU tests reach (seed 1; 120 in `_analysis.py`, up to 30 in
each other file). Without a fault, all tests pass in the same setup.

| | Faults |
|---|---|
| Caught (one by an endless loop) | 327 |
| Caught only by tests that start processes, which coverage does not see (the tool now adds them) | 7 |
| Missed | 66 |

Of the 66, ten were confirmed as gaps: a test that passes on the real code and fails with the fault.
**None is a bug in cmpool today.** But a bug there would have gone unnoticed, nine times silently:

| Fault | Nobody would have noticed |
|---|---|
| 142, 124 | `verify` not comparing gradients, or not those of the input |
| 391 | `strict=True` accepting an unproven body if `geometry` is given |
| 155 | a parameter replaced before backward by one with the same version (D105) |
| 339 | `split` and `chunk` along the batch, their default dim |
| 256, 270 | wrong geometry for `F.pad` on fewer dims than the body has (270: a raw error) |
| 42 | an in-place layer while another view is used later |
| 121 | in-place dropout with p=1 dropping nothing |
| 57 | an int index on a spatial dim (raw error instead of a rejection) |

All ten have tests now, checked against the faulty copies. The other 56 were only read, not tried:
they looked like no change in results (`strict=` in zips, caches, speed, the dropout hash), or a worse
error or `repr`. One is a real but unlikely gap: 153, `_attributes` not keeping list items alive (B23).

## Reading it

- Line coverage of `_analysis.py` is 98%, and it says little: all of these lines were covered.
- Rough estimate from the sample: about 70 more such gaps among all 2,694 faults, most of them in
  `_analysis.py`. Small numbers, so take it as "dozens".
- Not measured: code only a GPU reaches (183 of 391 faults in `_tiling.py`), code only the started
  processes reach, module-level tables (`test_operations.py` covers those), and missing features or
  checks: a fault can only be put into code that exists. B9, B10 and B12 were of that kind.

## Running it

Record coverage per test (the files run side by side, 50 s), then:

    ls -S tests/test_*.py | OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= xargs -P 12 -I{} sh -c \
      'COVERAGE_FILE=DIR/.coverage.$(basename {} .py) .venv/bin/python -m pytest -q {} \
       --cov=cmpool --cov-branch --cov-context=test --cov-report='
    .venv/bin/python -m coverage combine --keep --data-file=DIR/all DIR/.coverage.*
    .venv/bin/python agent/experiments/mutation/mutate.py DIR/all OUT --per-file 30

400 faults took about 6 minutes on 14 threads, apart from one endless loop. Since then every missed
fault also runs the distributed tests, about 35 s more each. `--only _tiling.py` takes one file.
