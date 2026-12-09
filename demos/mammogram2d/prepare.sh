#!/usr/bin/env bash
# Data for the 2D demo: CBIS-DDSM full-field mammograms with biopsy-proven pathology.
#
# Usage: demos/mammogram2d/prepare.sh [DATA_DIR]   (default $CMPOOL_DEMOS_DIR/mammogram2d)
#
# Steps (each skipped if its output exists, so the script can be rerun after a failure):
#   1. the four case-description CSVs (labels, official train/test split) from TCIA's site
#   2. the list of "full mammogram images" series (3,103; ROI masks and crops are not needed)
#   3. the series as zipped DICOM, about 35 GB (demos/tcia.sh)
#   4. conversion to one uint16 .npy per image plus index.csv, about 95 GB (convert.py)
#   5. deletion of the zipped DICOM
#
# CBIS-DDSM: Lee et al., Sci. Data 4, 170177 (2017); TCIA, doi:10.7937/K9/TCIA.2016.7O02S9CY;
# CC BY 3.0.
set -euo pipefail
cd "$(dirname "$0")/../.."

out=${1:-${CMPOOL_DEMOS_DIR:?set CMPOOL_DEMOS_DIR or pass DATA_DIR}/mammogram2d}
api=https://services.cancerimagingarchive.net/nbia-api/services/v1
site=https://www.cancerimagingarchive.net/wp-content/uploads
mkdir -p "$out"

if [[ -s $out/index.csv ]]; then
  echo "prepare.sh: $out/index.csv exists; nothing to do"
  exit 0
fi

for split in train test; do
  for kind in mass calc; do
    f=${kind}_case_description_${split}_set.csv
    [[ -s $out/$f ]] || curl --fail --silent --show-error --retry 5 -o "$out/$f" "$site/$f"
  done
done

if [[ ! -s $out/series.tsv ]]; then
  curl --fail --silent --show-error --retry 5 "$api/getSeries?Collection=CBIS-DDSM" \
    | jq -r '.[] | select(.SeriesDescription == "full mammogram images")
             | [.SeriesInstanceUID, .PatientID] | @tsv' > "$out/series.tsv.part"
  mv "$out/series.tsv.part" "$out/series.tsv"
fi
cut -f1 "$out/series.tsv" > "$out/uids.txt"

demos/tcia.sh "$out/uids.txt" "$out/zip" 4

uv run --group demos python -m demos.mammogram2d.convert "$out"
rm -r "$out/zip"
echo "prepare.sh: done; $(wc -l < "$out/index.csv") lines in $out/index.csv"
