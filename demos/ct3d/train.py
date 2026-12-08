"""
3D demo: suspicion of malignancy from the whole chest CT scan.

Each sample is a whole LIDC-IDRI CT volume (512 x 512 pixels x 100-500 slices, Hounsfield
units), labelled malignant if it has a nodule whose median malignancy rating (by at least 3
radiologists) is above 3, benign if it has no such nodule and none rated exactly 3 (see
convert.py); the split is by patient. The body is the Kinetics-pretrained 3D ResNet-18
(torchvision `r3d_18`, Tran et al. 2018) through `layer2` (receptive field 25 x 51 x 51, stride
2 x 4 x 4), with its first conv summed to one input channel, BatchNorm frozen, and slices in
place of video frames; its padded convs need `traced=True`. Its outputs are attention- or
max-pooled over the whole volume.

Data: demos/ct3d/prepare.sh. Run (from the repository root):
    uv run --group demos python -m demos.ct3d.train --gpu 0 [--method naive] [--pool max]
        [--downscale 2] [--out results/ct3d.jsonl]   (--help for all)
"""

from __future__ import annotations

import torchvision
from torch import nn

from demos import common

CHANNELS = 128
TILE_SIZE = 128


def r3d_18() -> nn.Sequential:
    """
    Kinetics-pretrained r3d_18 up to `layer2` as stages: input standardization (a lung window,
    -1000 to 400 HU), stem, layer1, layer2. BatchNorm is frozen by `common.Classifier`.
    """
    net = torchvision.models.video.r3d_18(weights=torchvision.models.video.R3D_18_Weights.DEFAULT)
    gray_mean, gray_std = 0.401, 0.222  # Kinetics' per-channel statistics, averaged
    return nn.Sequential(
        common.Standardize(low=-1000, high=400, mean=gray_mean, std=gray_std),
        nn.Sequential(common.grayscale(net.stem[0]), net.stem[1], net.stem[2]),
        net.layer1,
        net.layer2,
    )


SPEC = common.Spec(
    name="ct3d",
    description=__doc__.split("\n\n")[0].strip(),
    make_body=r3d_18,
    channels=CHANNELS,
    traced=True,
    tile_size=TILE_SIZE,
    pool="attention",
    batch_size=2,
    lr=1e-4,
)

if __name__ == "__main__":
    common.main(SPEC)
