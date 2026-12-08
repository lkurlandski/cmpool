"""
2D demo: malignant vs benign findings from the full-field mammogram.

Each sample is a whole CBIS-DDSM mammogram (digitized film, about 3,000 x 5,000 pixels, 16-bit
gray) labelled malignant if any of its biopsied findings is; the official train/test split.
The body is an ImageNet-pretrained ResNet-18 through `layer4` (receptive field 435, stride 32),
with its first conv summed to one input channel and BatchNorm frozen; its padded convs need
`traced=True`. Its outputs are attention-pooled over the whole image (or max-pooled with
`--pool max`, whose recompute is costly for this body: see docs/experiments/demos.md).

Data: demos/mammogram2d/prepare.sh. Run (from the repository root):
    uv run --group demos python -m demos.mammogram2d.train --gpu 0 [--method naive]
        [--downscale 2] [--out results/mammogram2d.jsonl]
"""

from __future__ import annotations

import functools

import torchvision
from torch import nn

from demos import common

CHANNELS = 512
TILE_SIZE = 1024


def resnet18() -> nn.Sequential:
    """
    ImageNet-pretrained ResNet-18 up to `layer4` as stages: input standardization, stem,
    layer1-4. BatchNorm is frozen by `common.Classifier`.
    """
    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    gray_mean, gray_std = 0.449, 0.226  # ImageNet's per-channel statistics, averaged
    return nn.Sequential(
        common.Standardize(low=0, high=65535, mean=gray_mean, std=gray_std),
        nn.Sequential(common.grayscale(net.conv1), net.bn1, net.relu, net.maxpool),
        net.layer1,
        net.layer2,
        net.layer3,
        net.layer4,
    )


def main() -> None:
    parser = common.make_parser(
        __doc__.split("\n\n")[0], data="/scratch/$USER/cmpool-demos/mammogram2d"
    )
    parser.add_argument("--downscale", type=int, default=1, help="shrink images (baselines)")
    parser.set_defaults(pool="attention", batch_size=4, lr=1e-4, epochs=5, tile_size=TILE_SIZE)
    args = parser.parse_args()
    device = common.setup(args)

    transform = functools.partial(common.downscale, factor=args.downscale)
    train_set = common.ArrayDataset(args.data, "train", limit=args.limit, transform=transform)
    test_set = common.ArrayDataset(args.data, "test", limit=args.limit, transform=transform)
    model = common.Classifier(
        resnet18(),
        channels=CHANNELS,
        targets=len(train_set.targets),
        method=args.method,
        pool=args.pool,
        traced=True,
        tile_size=args.tile_size,
    )
    common.run(model, train_set, test_set, args, device, demo="mammogram2d")


if __name__ == "__main__":
    main()
