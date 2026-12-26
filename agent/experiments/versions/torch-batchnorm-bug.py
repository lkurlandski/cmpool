import torch
from torch import nn

print(torch.__version__)
exact = (1 + 1e-5) ** -0.5
for affine in (True, False):
    for shape in [(1, 4, 2, 1), (1, 4, 2, 3), (2, 4, 2, 1), (1, 4, 1, 2)]:
        for contiguous in (False, True):
            m = nn.BatchNorm2d(4, affine=affine).double().eval()
            x = (
                torch.arange(1.0, 1 + torch.Size(shape).numel(), dtype=torch.float64)
                .reshape(shape)
                .requires_grad_()
            )
            y = m(x).transpose(0, 2)[:, :2].permute(2, 1, 0, 3)
            y = y.contiguous() if contiguous else y
            weight = torch.ones_like(y)
            (g,) = (
                torch.autograd.grad(m(x)[:, :2].sum(), x)
                if contiguous
                else torch.autograd.grad(y.sum(), x)
            )
            want = torch.zeros_like(x)
            want[:, :2] = exact
            if not torch.allclose(g, want):
                print(
                    "  WRONG plain torch gradient",
                    "affine",
                    affine,
                    shape,
                    "via transpose" if not contiguous else "direct",
                    "| channel sums",
                    g.sum((0, 2, 3)).tolist(),
                )
print("  done")
