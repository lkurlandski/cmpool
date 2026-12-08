"""
Converts the 2D demo's mammograms (called by prepare.sh): DATA_DIR/zip/<series uid>.zip ->
DATA_DIR/images/<id>.npy (uint16, (H, W), as stored in the DICOM) and DATA_DIR/index.csv in the
demos' common layout (demos/common.py), with one target, `malignant`.

Labels come from the four case-description CSVs: one row per abnormality, linked to its image
by the first part of `image file path`, which is the series' PatientID (e.g.
Mass-Training_P_00001_LEFT_CC). An image is malignant if any of its abnormalities has
pathology MALIGNANT (BENIGN and BENIGN_WITHOUT_CALLBACK are benign). The split is CBIS-DDSM's
own (Training or Test in the name).

An image with both a mass and a calcification is distributed twice (a Mass-* and a Calc-*
series); the two are merged into one sample `P_<patient>_<side>_<view>` with the labels of both.
An image that would land in both splits is kept in the test split only.

Usage: python -m demos.mammogram2d.convert DATA_DIR
"""

from __future__ import annotations

import csv
import io
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pydicom


def image_id(series_name: str) -> tuple[str, str]:
    """
    'Mass-Training_P_00001_LEFT_CC' -> ('P_00001_LEFT_CC', 'train').
    """
    kind, _, rest = series_name.partition("_")
    return rest, "test" if kind.endswith("Test") else "train"


def convert_one(job: tuple[Path, Path]) -> tuple[int, int]:
    archive, target = job
    if not target.exists():
        with zipfile.ZipFile(archive) as z:
            [name] = [n for n in z.namelist() if n.endswith(".dcm")]
            pixels = pydicom.dcmread(io.BytesIO(z.read(name))).pixel_array
        assert pixels.dtype == np.uint16 and pixels.ndim == 2, (archive, pixels.dtype, pixels.shape)
        np.save(target.with_suffix(".part.npy"), pixels)
        target.with_suffix(".part.npy").rename(target)
    shape = np.load(target, mmap_mode="r").shape
    return shape[0], shape[1]


def main(data: Path) -> None:
    malignant: dict[str, bool] = {}
    split: dict[str, str] = {}
    for path in sorted(data.glob("*_case_description_*_set.csv")):
        with path.open() as f:
            for row in csv.DictReader(f):
                name = row["image file path"].split("/")[0]
                key, row_split = image_id(name)
                malignant[key] = malignant.get(key, False) or row["pathology"] == "MALIGNANT"
                split[key] = "test" if split.get(key) == "test" else row_split

    series: dict[str, str] = {}  # image id -> the series converted for it
    with (data / "series.tsv").open() as f:
        for line in f:
            uid, name = line.split()
            key, _ = image_id(name)
            if key in malignant:
                series.setdefault(key, uid)
    keys = sorted(series)
    print(f"convert: {len(keys)} images from {len(malignant)} labelled image ids")

    (data / "images").mkdir(exist_ok=True)
    jobs = [(data / "zip" / f"{series[k]}.zip", data / "images" / f"{k}.npy") for k in keys]
    with Pool(8) as pool:
        shapes = pool.map(convert_one, jobs, chunksize=8)

    with (data / "index.csv.part").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "split", "file", "malignant"])
        for key in keys:
            writer.writerow([key, split[key], f"images/{key}.npy", int(malignant[key])])
    (data / "index.csv.part").rename(data / "index.csv")
    pixels = np.array([h * w for h, w in shapes])
    print(
        f"convert: {pixels.mean() / 1e6:.1f} Mpx per image on average, max {pixels.max() / 1e6:.1f}"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
