# On torch 2.11 and 2.12, compiled code for one autocast dtype is reused for another (no cmpool).
# Run with an empty TORCHINDUCTOR_CACHE_DIR, first with float16, then with bfloat16. The backward
# pass is needed: without it, nothing is reused.
import sys

import torch

dtype = getattr(torch, sys.argv[1])
conv = torch.nn.Conv1d(2, 4, 5)
with torch.autocast("cpu", dtype):
    y = torch.compile(conv)(torch.randn(2, 2, 300))
y.float().sum().backward()
print(torch.__version__, "asked for", dtype, "got", y.dtype)
