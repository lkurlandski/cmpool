"""
Selects and converts the 1D demo's genomes (called by prepare.sh).

`select DATA_DIR`: reads labels/*.tsv and metadata/*.tsv, keeps genomes of good quality,
4-6.5 Mb and at most 2000 contigs with at least one label, and writes selected.txt (one
genome id per line) and targets.csv (one column per drug: 1 resistant, 0 susceptible, empty
untested; genomes with conflicting results for a drug get empty).

`convert DATA_DIR`: reads fasta/<id>.fna, joins the contigs with GAP unknown bases between
them, codes the bases as uint8 (0 unknown, 1 A, 2 C, 3 G, 4 T), and writes genomes/<id>.npy
and index.csv in the demos' common layout (demos/common.py).
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from demos.common import split_of

DRUGS = ["ampicillin", "ciprofloxacin", "cefotaxime", "gentamicin", "trimethoprim/sulfamethoxazole"]
TARGETS = ["ampicillin", "ciprofloxacin", "cefotaxime", "gentamicin", "trimethoprim_sulfa"]
GAP = 100
MIN_LENGTH = 4_000_000
MAX_LENGTH = 6_500_000
MAX_CONTIGS = 2000


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return [{k: v.strip('"') for k, v in row.items()} for row in rows]


def select(data: Path) -> None:
    results: dict[str, dict[str, set[bool]]] = defaultdict(lambda: defaultdict(set))
    for path in sorted((data / "labels").glob("*.tsv")):
        for row in read_tsv(path):
            phenotype = row["resistant_phenotype"]
            if phenotype in ("Resistant", "Susceptible"):
                results[row["genome_id"]][row["antibiotic"]].add(phenotype == "Resistant")

    good = set()
    for path in sorted((data / "metadata").glob("genomes.*.tsv")):
        for row in read_tsv(path):
            if (
                row["genome_quality"] == "Good"
                and MIN_LENGTH <= int(row["genome_length"] or 0) <= MAX_LENGTH
                and int(row["contigs"] or MAX_CONTIGS + 1) <= MAX_CONTIGS
            ):
                good.add(row["genome_id"])

    selected = []
    with (data / "targets.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", *TARGETS])
        for genome in sorted(results.keys() & good):
            labels = [results[genome].get(drug, set()) for drug in DRUGS]
            row = [str(int(next(iter(s)))) if len(s) == 1 else "" for s in labels]
            if any(row):
                writer.writerow([genome, *row])
                selected.append(genome)
    (data / "selected.txt").write_text("".join(f"{g}\n" for g in selected))
    print(f"select: {len(selected)} of {len(results)} labelled genomes selected")


def encode_fasta(path: Path) -> np.ndarray:
    """
    Contigs of a FASTA file joined by GAP unknown bases, as uint8 codes (0 N, 1 A, 2 C, 3 G, 4 T).
    """
    table = np.zeros(256, dtype=np.uint8)
    for code, bases in enumerate(["Aa", "Cc", "Gg", "Tt"], start=1):
        for base in bases:
            table[ord(base)] = code
    gap = b"N" * GAP
    records = path.read_bytes().split(b">")[1:]
    sequence = gap.join(record.partition(b"\n")[2].replace(b"\n", b"") for record in records)
    return table[np.frombuffer(sequence, dtype=np.uint8)]


def convert(data: Path) -> None:
    (data / "genomes").mkdir(exist_ok=True)
    with (data / "targets.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (data / "index.csv.part").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "split", "file", *TARGETS])
        for i, row in enumerate(rows):
            genome = row["id"]
            file = f"genomes/{genome}.npy"
            if not (data / file).exists():
                np.save(data / file, encode_fasta(data / "fasta" / f"{genome}.fna"))
            writer.writerow([genome, split_of(genome), file, *(row[t] for t in TARGETS)])
            if (i + 1) % 1000 == 0:
                print(f"convert: {i + 1} of {len(rows)} genomes")
    (data / "index.csv.part").rename(data / "index.csv")


if __name__ == "__main__":
    command, data = sys.argv[1], Path(sys.argv[2])
    {"select": select, "convert": convert}[command](data)
