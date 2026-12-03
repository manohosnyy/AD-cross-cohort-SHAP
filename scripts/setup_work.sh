#!/bin/bash
# Build the input folder <base_folder>/work used by run_all.sh.
#   1. copies the bundled inputs from ../data (platform maps, NCBI gene info, GEO sample tables,
#      DE meta-analysis results, AMP-AD table)
#   2. downloads the 8 GEO series matrices (~350 MB) and two gene-set libraries from Enrichr
#   3. checks every download against data/checksums.md5 (the files used for the published results)
#   4. builds gene-level matrices, metadata and cell-type scores per cohort (build_inputs.py)
# Usage: bash setup_work.sh <base_folder>
# Set SKIP_CHECKSUM=1 to continue when GEO has re-issued a file (results may then differ).
set -euo pipefail
BASE=${1:?usage: bash setup_work.sh <base_folder>}
PY=${PY:-python}
S=$(cd "$(dirname "$0")" && pwd)
D=$S/../data
W=$BASE/work
COHORTS="GSE132903 GSE109887 GSE118553 GSE15222 GSE48350 GSE122063 GSE36980 GSE29378"

mkdir -p "$W/old" "$W/catalog/platform_maps" "$W/gmt"
cp "$D"/catalog/Homo_sapiens.gene_info.gz "$W/catalog/"
cp "$D"/catalog/platform_maps/*.csv "$W/catalog/platform_maps/"
cp "$D"/de_meta_analysis_M1.csv "$W/published_meta.csv"
cp "$S"/../reproduction/external_data/ampad_agora_DE_summary.csv "$W/"
cp "$D"/sample_tables/GSE132903_sample_metadata.csv "$W/old/"
for c in $COHORTS; do
  [ "$c" = GSE132903 ] && continue
  mkdir -p "$W/cohorts/$c"
  cp "$D/sample_tables/${c}_samples_raw.csv" "$W/cohorts/$c/"
done

fetch() {  # url dest
  if [ -s "$2" ]; then echo "have $2"; return; fi
  echo "downloading $1"
  curl -fL --retry 5 --retry-delay 10 -o "$2.part" "$1" && mv "$2.part" "$2"
}
for c in $COHORTS; do
  bucket=$(echo "$c" | sed -E 's/[0-9]{1,3}$/nnn/')
  url="https://ftp.ncbi.nlm.nih.gov/geo/series/$bucket/$c/matrix/${c}_series_matrix.txt.gz"
  if [ "$c" = GSE132903 ]; then dest="$W/old/${c}_series_matrix.txt.gz"; else dest="$W/cohorts/$c/${c}_series_matrix.txt.gz"; fi
  fetch "$url" "$dest"
done
for lib in MSigDB_Hallmark_2020 Reactome_2022; do
  fetch "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=$lib" "$W/gmt/$lib.gmt"
done

echo "checking downloads against data/checksums.md5"
fail=0
while read -r sum rel; do
  got=$($PY -c "import hashlib,sys; print(hashlib.md5(open(sys.argv[1],'rb').read()).hexdigest())" "$W/$rel")
  if [ "$got" = "$sum" ]; then echo "  ok   $rel"; else echo "  DIFF $rel"; fail=1; fi
done < "$D/checksums.md5"
if [ $fail = 1 ] && [ "${SKIP_CHECKSUM:-0}" != 1 ]; then
  echo "A downloaded file differs from the one used for the published results (set SKIP_CHECKSUM=1 to go on)." >&2
  exit 1
fi

(cd "$BASE" && AD_WORK="$W" $PY -I "$S/build_inputs.py" $COHORTS)
echo "DONE: inputs in $W"
