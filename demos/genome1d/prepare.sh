#!/usr/bin/env bash
# Data for the 1D demo: E. coli genome assemblies with laboratory antimicrobial resistance
# phenotypes from BV-BRC (formerly PATRIC).
#
# Usage: demos/genome1d/prepare.sh [DATA_DIR]   (default $CMPOOL_DEMOS_DIR/genome1d)
#
# Steps (each skipped if its output exists, so the script can be rerun after a failure):
#   1. resistant/susceptible labels for five drugs, one API query per drug (the API pages at
#      most 100k rows deep)
#   2. quality metadata (length, contigs, quality flag) of the labelled genomes
#   3. selection of genomes (convert.py select): good quality, 4-6.5 Mb, at most 2000 contigs
#   4. the selected assemblies as FASTA (contigs), 8 in parallel
#   5. conversion to one uint8 .npy of nucleotide codes per genome plus index.csv (convert.py)
#   6. deletion of the FASTA files
#
# The data API at www.bv-brc.org is used because ftp.bvbrc.org is unreachable from some
# networks. BV-BRC: Olson et al., Nucleic Acids Res. 51(D1), D678-D689 (2023).
set -euo pipefail
cd "$(dirname "$0")/../.."

out=${1:-${CMPOOL_DEMOS_DIR:?set CMPOOL_DEMOS_DIR or pass DATA_DIR}/genome1d}
api=https://www.bv-brc.org/api
drugs=(ampicillin ciprofloxacin cefotaxime gentamicin trimethoprim/sulfamethoxazole)
mkdir -p "$out/labels" "$out/metadata" "$out/fasta"

if [[ -s $out/index.csv ]]; then
  echo "prepare.sh: $out/index.csv exists; nothing to do"
  exit 0
fi

get() {  # get URL ACCEPT OUT: download to OUT atomically
  curl --fail --silent --show-error --retry 5 --retry-all-errors --retry-delay 10 --max-time 600 \
    -H "Accept: $2" -o "$3.part" "$1"
  mv "$3.part" "$3"
}

for drug in "${drugs[@]}"; do
  f=$out/labels/${drug//\//_}.tsv
  query="eq(taxon_id,562)&eq(evidence,Laboratory%20Method)&eq(antibiotic,${drug//\//%2F})"
  query+="&select(genome_id,antibiotic,resistant_phenotype)&limit(25000)"
  [[ -s $f ]] || get "$api/genome_amr/?$query" text/tsv "$f"
  if (( $(wc -l < "$f") > 25000 )); then
    echo "prepare.sh: $f may be truncated at 25000 rows; page the query" >&2
    exit 1
  fi
done

tail -q -n +2 "$out"/labels/*.tsv | cut -f1 | tr -d '"' | sort -u > "$out/labelled.txt"
split -l 200 -d -a 4 "$out/labelled.txt" "$out/metadata/ids."
for ids in "$out"/metadata/ids.*; do
  f=$out/metadata/genomes.${ids##*.}.tsv
  query="in(genome_id,($(paste -sd, "$ids")))"
  query+="&select(genome_id,genome_length,contigs,genome_quality)&limit(1000)"
  [[ -s $f ]] || get "$api/genome/?$query" text/tsv "$f"
done

uv run --group demos python -m demos.genome1d.convert select "$out"

fetch() {  # fetch GENOME_ID OUT_DIR
  local f=$2/$1.fna
  [[ -s $f ]] && return 0
  curl --fail --silent --show-error --retry 5 --retry-all-errors --retry-delay 10 --max-time 600 \
    -H "Accept: application/dna+fasta" -o "$f.part" \
    "https://www.bv-brc.org/api/genome_sequence/?eq(genome_id,$1)&limit(25000)"
  [[ $(head -c 1 "$f.part") == ">" ]]
  mv "$f.part" "$f"
}
export -f fetch
xargs -a "$out/selected.txt" -P 8 -I{} bash -c 'fetch "$1" "$2"' _ {} "$out/fasta"

uv run --group demos python -m demos.genome1d.convert convert "$out"
rm -r "$out/fasta"
echo "prepare.sh: done; $(wc -l < "$out/index.csv") lines in $out/index.csv"
