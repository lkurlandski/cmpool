#!/usr/bin/env bash
# Data for the 3D demo: LIDC-IDRI chest CT scans with radiologists' nodule malignancy ratings.
#
# Usage: demos/ct3d/prepare.sh [DATA_DIR]   (default $CMPOOL_DEMOS_DIR/ct3d)
#
# Steps (each skipped if its output exists, so the script can be rerun after a failure):
#   1. the radiologists' annotations (LIDC-XML-only.zip) from TCIA's site
#   2. the list of CT series (1,018 scans of 1,010 patients; radiographs and SEG/SR are skipped)
#   3. the series as zipped DICOM (demos/tcia.sh)
#   4. conversion to one int16 .npy volume (Hounsfield units) per scan plus index.csv, about
#      120 GB (convert.py)
#   5. deletion of the zipped DICOM
#
# LIDC-IDRI: Armato et al., Med. Phys. 38(2), 915-931 (2011); TCIA,
# doi:10.7937/K9/TCIA.2015.LO9QL9SX; CC BY 3.0.
set -euo pipefail
cd "$(dirname "$0")/../.."

out=${1:-${CMPOOL_DEMOS_DIR:?set CMPOOL_DEMOS_DIR or pass DATA_DIR}/ct3d}
api=https://services.cancerimagingarchive.net/nbia-api/services/v1
site=https://www.cancerimagingarchive.net/wp-content/uploads
mkdir -p "$out"

if [[ -s $out/index.csv ]]; then
  echo "prepare.sh: $out/index.csv exists; nothing to do"
  exit 0
fi

[[ -s $out/LIDC-XML-only.zip ]] \
  || curl --fail --silent --show-error --retry 5 -o "$out/LIDC-XML-only.zip" \
    "$site/LIDC-XML-only.zip"

if [[ ! -s $out/series.tsv ]]; then
  curl --fail --silent --show-error --retry 5 "$api/getSeries?Collection=LIDC-IDRI" \
    | jq -r '.[] | select(.Modality == "CT") | [.SeriesInstanceUID, .PatientID] | @tsv' \
    > "$out/series.tsv.part"
  mv "$out/series.tsv.part" "$out/series.tsv"
fi
cut -f1 "$out/series.tsv" > "$out/uids.txt"

demos/tcia.sh "$out/uids.txt" "$out/zip" 4

uv run --group demos python -m demos.ct3d.convert "$out"
rm -r "$out/zip"
echo "prepare.sh: done; $(wc -l < "$out/index.csv") lines in $out/index.csv"
