"""
Converts the 3D demo's CT scans (called by prepare.sh): DATA_DIR/zip/<series uid>.zip ->
DATA_DIR/volumes/<series uid>.npy (int16 Hounsfield units, (slices, rows, columns), slices in
ascending z), DATA_DIR/index.csv in the demos' common layout (demos/common.py) with one target,
`malignant`, and DATA_DIR/scans.csv (shape, spacing and nodule counts per scan, for relabelling
without the DICOM).

Labels (LIDC-XML-only.zip): each scan was read by up to four radiologists, each marking every
nodule of 3 mm or more and rating its malignancy from 1 (highly unlikely) to 5 (highly
suspicious). As is common in LIDC malignancy studies, the marks are grouped into physical
nodules, only nodules marked by at least 3 radiologists are kept, and a nodule is malignant if
the median of its ratings is above 3, benign below 3, and indeterminate at exactly 3 (e.g.
arXiv:2003.06801, arXiv:1803.07192). A scan is malignant if it has a malignant nodule, benign if
it has none and no indeterminate one (scans without kept nodules included), and left out
otherwise.

Grouping (in place of pylidc's): a mark's center is the mean of its contour points (in mm,
using the scan's pixel spacing) and its radius half its larger in-plane extent; two marks of
different radiologists are the same nodule if their centers are closer than the larger radius
(at least 3 mm); groups are the connected components.

The split is by patient (demos/common.py split_of), so the few patients with two scans stay on
one side. Slice spacing (0.6-5 mm) and pixel spacing vary between scans and are kept as they
are (no resampling).

Usage: python -m demos.ct3d.convert DATA_DIR
"""

from __future__ import annotations

import csv
import io
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path
from typing import NamedTuple
from xml.etree import ElementTree

import numpy as np
import pydicom

from demos.common import split_of

NS = {"lidc": "http://www.nih.gov"}
MIN_READERS = 3
MIN_DISTANCE_MM = 3.0


class Mark(NamedTuple):
    """One radiologist's mark of a nodule >= 3 mm: center (pixels, pixels, mm), radius, rating."""

    reader: int
    x: float
    y: float
    z: float
    radius: float  # pixels
    malignancy: int


def read_marks(archive: Path) -> dict[str, list[Mark]]:
    """
    Series uid -> the rated nodule marks of all its radiologists.

    A few series have their reads in several XML files (repeated copies, and one corrected
    resubmission); one file is used per series: the correction, else the first by name.
    """
    chosen: dict[str, tuple[str, ElementTree.Element]] = {}
    with zipfile.ZipFile(archive) as z:
        for name in sorted(z.namelist(), key=lambda n: ("correction" not in n, n)):
            if not name.endswith(".xml"):
                continue
            root = ElementTree.fromstring(z.read(name))
            uid = root.findtext("lidc:ResponseHeader/lidc:SeriesInstanceUid", namespaces=NS)
            if root.tag == "{http://www.nih.gov}LidcReadMessage" and uid is not None:
                chosen.setdefault(uid.strip(), (name, root))  # else radiograph reads
    marks: dict[str, list[Mark]] = {}
    for uid, (_, root) in chosen.items():
        series = marks[uid] = []
        sessions = root.iterfind("lidc:readingSession", namespaces=NS)
        for reader, session in enumerate(sessions):
            for nodule in session.iterfind("lidc:unblindedReadNodule", namespaces=NS):
                rating = nodule.findtext(".//lidc:malignancy", namespaces=NS)
                if not rating:
                    continue  # nodules < 3 mm are not rated
                points, zs = [], []
                for roi in nodule.iterfind("lidc:roi", namespaces=NS):
                    zs.append(float(roi.findtext("lidc:imageZposition", namespaces=NS) or 0))
                    for edge in roi.iterfind("lidc:edgeMap", namespaces=NS):
                        x = float(edge.findtext("lidc:xCoord", namespaces=NS) or 0)
                        y = float(edge.findtext("lidc:yCoord", namespaces=NS) or 0)
                        points.append((x, y))
                xy = np.array(points)
                extent = (xy.max(0) - xy.min(0)).max()
                series.append(
                    Mark(reader, *xy.mean(0), float(np.mean(zs)), extent / 2, int(rating))
                )
    return marks


def group(marks: list[Mark], pixel_spacing: float) -> list[list[Mark]]:
    """
    Marks grouped into nodules (connected components of `same nodule`, see the module doc).
    """
    parent = list(range(len(marks)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(marks):
        for j, b in enumerate(marks[:i]):
            if a.reader == b.reader:
                continue
            distance = np.hypot(np.hypot(a.x - b.x, a.y - b.y) * pixel_spacing, a.z - b.z)  # mm
            if distance < max(a.radius * pixel_spacing, b.radius * pixel_spacing, MIN_DISTANCE_MM):
                parent[root(i)] = root(j)
    groups: dict[int, list[Mark]] = {}
    for i, mark in enumerate(marks):
        groups.setdefault(root(i), []).append(mark)
    return list(groups.values())


def label(marks: list[Mark], pixel_spacing: float) -> tuple[int | None, dict[str, int]]:
    """
    The scan's label (1, 0, or None to leave it out) and its nodule counts.
    """
    counts = {"malignant": 0, "benign": 0, "indeterminate": 0, "few_readers": 0}
    for nodule in group(marks, pixel_spacing):
        if len({m.reader for m in nodule}) < MIN_READERS:
            counts["few_readers"] += 1
            continue
        median = float(np.median([m.malignancy for m in nodule]))
        kind = "malignant" if median > 3 else "benign" if median < 3 else "indeterminate"
        counts[kind] += 1
    if counts["malignant"]:
        return 1, counts
    return (None if counts["indeterminate"] else 0), counts


def convert_one(job: tuple[Path, Path]) -> tuple[tuple[int, ...], float, float]:
    """
    Converts one scan (unless done) and returns its shape, pixel spacing and slice spacing (mm).
    """
    archive, target = job
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if n.endswith(".dcm")]
        if target.exists():
            slices = [
                pydicom.dcmread(io.BytesIO(z.read(n)), stop_before_pixels=True) for n in names
            ]
        else:
            slices = [pydicom.dcmread(io.BytesIO(z.read(n))) for n in names]
    by_z = {float(s.ImagePositionPatient[2]): s for s in slices}  # drops duplicate slices
    zs = sorted(by_z)
    if not target.exists():
        volume = np.stack([
            by_z[z].pixel_array * float(by_z[z].RescaleSlope) + float(by_z[z].RescaleIntercept)
            for z in zs
        ])  # fmt: skip
        volume = np.clip(np.round(volume), -32768, 32767).astype(np.int16)
        np.save(target.with_suffix(".part.npy"), volume)
        target.with_suffix(".part.npy").rename(target)
    shape = tuple(np.load(target, mmap_mode="r").shape)
    pixel_spacing = float(slices[0].PixelSpacing[0])
    slice_spacing = float(np.median(np.diff(zs))) if len(zs) > 1 else 0.0
    return shape, pixel_spacing, slice_spacing


def main(data: Path) -> None:
    marks = read_marks(data / "LIDC-XML-only.zip")
    patients = dict(line.split() for line in (data / "series.tsv").read_text().splitlines())
    uids = sorted(uid for uid in patients if uid in marks)
    print(f"convert: {len(uids)} of {len(patients)} CT series have a radiologists' read")

    (data / "volumes").mkdir(exist_ok=True)
    jobs = [(data / "zip" / f"{uid}.zip", data / "volumes" / f"{uid}.npy") for uid in uids]
    with Pool(8) as pool:
        converted = pool.map(convert_one, jobs, chunksize=4)

    labels = {}
    with (data / "scans.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "patient", "shape", "pixel_spacing", "slice_spacing", "label",
                         "malignant", "benign", "indeterminate", "few_readers"])  # fmt: skip
        for uid, (shape, pixel_spacing, slice_spacing) in zip(uids, converted, strict=True):
            labels[uid], counts = label(marks[uid], pixel_spacing)
            shown = "" if labels[uid] is None else labels[uid]
            writer.writerow([uid, patients[uid], "x".join(map(str, shape)), pixel_spacing,
                             slice_spacing, shown, *counts.values()])  # fmt: skip

    kept = [uid for uid in uids if labels[uid] is not None]
    with (data / "index.csv.part").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "split", "file", "malignant"])
        for uid in kept:
            writer.writerow([uid, split_of(patients[uid]), f"volumes/{uid}.npy", labels[uid]])
    (data / "index.csv.part").rename(data / "index.csv")
    positive = sum(labels[uid] for uid in kept)
    voxels = np.array([np.prod(shape) for shape, _, _ in converted])
    print(
        f"convert: {len(kept)} scans labelled ({positive} malignant), "
        f"{len(uids) - len(kept)} left out (indeterminate); "
        f"{voxels.mean() / 1e6:.0f} M voxels per scan on average, max {voxels.max() / 1e6:.0f}"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
