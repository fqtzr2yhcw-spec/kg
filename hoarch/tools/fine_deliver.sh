#!/bin/sh
# Copy one released subject to project files: zips, H2C projects, listings, front/rear contact sheets, All_Files zip.
# Run from hoarch:  sh tools/fine_deliver.sh <subject> <Title_For_Files>
S=$1; T=$2; D=/mnt/project-files/fine_batches_2026-12/$S
KEYS=$(.venv/bin/python -c "from hoarch.packs import PACKS; print(' '.join(k for k, p in PACKS.items() if p.get('subject') == '$S'))")
mkdir -p $D
n=0
for k in $KEYS; do
  Z=$(.venv/bin/python -c "from hoarch.loadnames import ZIPNAMES; print(ZIPNAMES['$k'])")
  [ -f out/${Z}_Print_Files_v1.0.zip ] || { echo "MISSING $k"; continue; }
  cp out/${Z}_Print_Files_v1.0.zip out/${Z}_H2C_v1.0.3mf $D/ && n=$((n+1))
done
cp out/listings/HO_${T}_Fine_Detail_Pricing_and_Listings.md $D/
.venv/bin/python tools/fine_sheet.py $D/${T}_Renders_Front.jpg hero $KEYS
.venv/bin/python tools/fine_sheet.py $D/${T}_Renders_Rear.jpg rear $KEYS
cd $D && rm -f ../${T}_Fine_Detail_All_Files_v1.0.zip && zip -qr ../${T}_Fine_Detail_All_Files_v1.0.zip . && echo "$S delivered $n items"
