#!/usr/bin/env bash
# Download image series from The Cancer Imaging Archive (TCIA), shared by the 2D and 3D demos.
#
# Usage: demos/tcia.sh UID_LIST OUT_DIR [JOBS]
#   UID_LIST  file with one SeriesInstanceUID per line
#   OUT_DIR   each series is saved as OUT_DIR/<uid>.zip (its DICOM files and TCIA's LICENSE)
#   JOBS      parallel downloads (default 4)
#
# Public collections need no account. Resumable: series already saved are skipped, and a series
# is saved only after its zip tests whole and holds DICOM files. Exits nonzero if any series
# failed; run it again to retry those.
set -euo pipefail

uids=$1
out=$2
jobs=${3:-4}
mkdir -p "$out"

fetch() {
  local uid=$1 out=$2
  [[ -s $out/$uid.zip ]] && return 0
  curl --fail --silent --show-error --retry 5 --retry-all-errors --retry-delay 10 --max-time 3600 \
    -o "$out/$uid.zip.part" \
    "https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage?SeriesInstanceUID=$uid"
  unzip -tqq "$out/$uid.zip.part"
  if ! unzip -Z1 "$out/$uid.zip.part" | grep -q '\.dcm$'; then  # TCIA can return an empty series
    echo "tcia.sh: no DICOM in series $uid" >&2
    rm "$out/$uid.zip.part"
    return 1
  fi
  mv "$out/$uid.zip.part" "$out/$uid.zip"
}
export -f fetch

status=0
xargs -a "$uids" -P "$jobs" -I{} bash -c 'fetch "$1" "$2"' _ {} "$out" || status=$?
echo "tcia.sh: $(find "$out" -name '*.zip' | wc -l) of $(wc -l < "$uids") series in $out"
exit "$status"
