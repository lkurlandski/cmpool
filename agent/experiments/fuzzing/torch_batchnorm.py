"""
A bug in torch 2.15, without cmpool: BatchNorm2d/3d in eval mode on the CPU gives wrong gradients
for its weight if its input counts as channels last only because an axis of size 1 has an unusual
stride. An ordinary channels-last input is fine.
"""

import torch
from torch import nn

torch.manual_seed(0)
layer = nn.BatchNorm2d(4, dtype=torch.float64).eval()
x = torch.randn(1, 4, 3, 3, dtype=torch.float64)
w = torch.randn_like(x)
odd = x.permute(2, 0, 3, 1).contiguous().permute(1, 3, 0, 2)
last = x.contiguous(memory_format=torch.channels_last)
for name, inputs in (("first", x), ("last", last), ("odd", odd)):
    assert torch.equal(inputs, x)
    grad = torch.autograd.grad((layer(inputs) * w).sum(), layer.weight)[0]
    print(f"channels {name}, strides {inputs.stride()}:", grad)
