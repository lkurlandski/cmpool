# Which Python and torch versions work (2026-12-26)

**Outcome: the minimum stays 2.14 (D109).** With a small fix for uint16-uint64 input and without the
test that hangs, all 30 combinations of torch 2.11-2.16 and Python 3.10-3.15 passed on the CPU
(`results-with-fix.tsv`; the fix is in the commit "Support torch 2.11 and later").
But on torch 2.11, 5 of 92 GPU tests fail: bfloat16 autocast with `torch.compile` runs in float16
after float16 was used in the same process. Plain torch 2.11 and 2.12 do so, too, at times. Compiled
bfloat16 on the CPU also raises with cmpool on 2.11 and 2.12 (cause not found). On 2.13 it works, but
the GPU tests have not been run there, nor on 2.12.

cmpool 0.5.0, CPU suite with the slow tests (2,658 tests), CPU builds of torch. Raw numbers in
`results.tsv`; `grid.sh PY TORCH CORES N` runs one combination from a copy of the repository in
`/scratch/$USER/cmpool-grid/src`.

| torch | Python | 0.5.0 as released | With the fix |
|---|---|---|---|
| 2.16, 2.15 | 3.11-3.15 | all pass | |
| 2.14 | 3.10-3.14 | all pass | |
| 2.13 | 3.10-3.14 | all pass, but for one torch bug | all pass (*) |
| 2.12, 2.11 | 3.10-3.14 | 3-4 fail | all pass (*) |
| 2.10 - 2.8 | 3.12 | 7-18 fail | |
| 2.7 - 2.4 | 3.12 | about 1,170 fail (a missing private torch function) | |

(*) `test_modules.py` hung on 3.11 / 2.12, 3.10 / 2.13 and 3.11 / 2.13, so these three have no total.

- On 2.10 and older, weights used under `no_grad` in
  autocast get no gradient afterwards (torch's autocast cache, also without cmpool). "windows" does
  exactly this, so the body would silently not train if a trainable layer follows the pool.
- 2.11 and 2.12: ragged uint16, uint32 and uint64 input raises NotImplementedError. The fix
  solves it. The other failure is torch's: no backward for `logaddexp` with a bool tensor (up to 2.13).
- 2.11 to 2.13: processes with a `gloo` (CPU) process group and DistributedDataParallel sometimes
  hang when they end. Torch's: on 2.13, 53 of 480 runs without cmpool hung, 29 of 480 with it. On
  2.14 and 2.15, none of 480 did (without cmpool). 2.11 itself was not tried.
- Not run: GPU tests on 2.11-2.13 and 3.14-3.15 (GPUs busy). They pass on 2.14 / 3.10, 2.15 / 3.13
  and 2.16 / 3.13.
- Found on the way, in every torch up to 2.16: `torch-batchnorm-bug.py`, a wrong gradient of
  BatchNorm in eval mode for one memory layout and a batch of one. cmpool's gradient was right. The
  random body test can fail because of it.
