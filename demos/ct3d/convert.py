"""
Converts the 3D demo's CT scans (called by prepare.sh): DATA_DIR/zip/<series uid>.zip ->
DATA_DIR/volumes/<series uid>.npy (int16 Hounsfield units, (slices, rows, columns), slices in
ascending z) and DATA_DIR/index.csv in the demos' common layout (demos/common.py), with one
target, `malignant`.

Labels come from LIDC-XML-only.zip: each scan was read by four radiologists, who rated every
nodule of 3 mm or more for malignancy from 1 (highly unlikely) to 5 (highly suspicious). A scan
is labelled malignant if some radiologist rated some nodule 4 or 5. Scans without an XML read
are left out. The split is by patient (demos/common.py split_of), so the few patients with two
scans stay on one side. Slice spacing (0.6-5 mm) and pixel spacing vary between scans and are
kept as they are (no resampling).

Usage: python -m demos.ct3d.convert DATA_DIR
"""

from __future__ import annotations

import csv
import io
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pydicom

from demos.common import split_of

NS = {"lidc": "http://www.nih.gov"}


def malignancy_ratings(archive: Path) -> dict[str, list[int]]:
    """
    Series uid -> every malignancy rating any radiologist gave a nodule in it.
    """
    ratings: dict[str, list[int]] = {}
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not name.endswith(".xml"):
                continue
            root = ElementTree.fromstring(z.read(name))
            uid = root.findtext("lidc:ResponseHeader/lidc:SeriesInstanceUid", namespaces=NS)
            if root.tag != "{http://www.nih.gov}LidcReadMessage" or uid is None:
                continue  # radiograph reads (IdriReadMessage)
            found = root.iterfind(".//lidc:unblindedReadNodule//lidc:malignancy", namespaces=NS)
            ratings.setdefault(uid.strip(), []).extend(int(m.text or 0) for m in found)
    return ratings


def convert_one(job: tuple[Path, Path]) -> tuple[int, ...]:
    archive, target = job
    if not target.exists():
        slices = []
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if name.endswith(".dcm"):
                    slices.append(pydicom.dcmread(io.BytesIO(z.read(name))))
        by_z = {float(s.ImagePositionPatient[2]): s for s in slices}  # drops duplicate slices
        volume = np.stack([
            by_z[z].pixel_array * float(by_z[z].RescaleSlope) + float(by_z[z].RescaleIntercept)
            for z in sorted(by_z)
        ])  # fmt: skip
        volume = np.clip(np.round(volume), -32768, 32767).astype(np.int16)
        np.save(target.with_suffix(".part.npy"), volume)
        target.with_suffix(".part.npy").rename(target)
    return tuple(np.load(target, mmap_mode="r").shape)


def main(data: Path) -> None:
    ratings = malignancy_ratings(data / "LIDC-XML-only.zip")
    patients = dict(line.split() for line in (data / "series.tsv").read_text().splitlines())
    uids = sorted(uid for uid in patients if uid in ratings)
    print(f"convert: {len(uids)} of {len(patients)} CT series have a radiologists' read")

    (data / "volumes").mkdir(exist_ok=True)
    jobs = [(data / "zip" / f"{uid}.zip", data / "volumes" / f"{uid}.npy") for uid in uids]
    with Pool(8) as pool:
        shapes = pool.map(convert_one, jobs, chunksize=4)

    with (data / "index.csv.part").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "split", "file", "malignant"])
        for uid in uids:
            malignant = int(max(ratings[uid], default=0) >= 4)
            writer.writerow([uid, split_of(patients[uid]), f"volumes/{uid}.npy", malignant])
    (data / "index.csv.part").rename(data / "index.csv")
    voxels = np.array([np.prod(s) for s in shapes])
    print(
        f"convert: {voxels.mean() / 1e6:.0f} M voxels per scan on average, "
        f"max {voxels.max() / 1e6:.0f}"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
