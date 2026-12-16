#!/bin/sh
# Release one subject of the fine-detail series: renders, then the print files and H2C projects, then the
# listings sheet. Run from the hoarch folder:  sh tools/fine_release.sh <subject> [samples] [force]
# A key whose print-files zip already exists is skipped unless the third argument is "force".
S=$1
N=${2:-24}
KEYS=$(.venv/bin/python -c "from hoarch.packs import PACKS; print(' '.join(k for k, p in PACKS.items() if p.get('subject') == '$S'))") || exit 1
for k in $KEYS; do
  Z=$(.venv/bin/python -c "from hoarch.loadnames import ZIPNAMES; print(ZIPNAMES['$k'])")
  if [ "$3" != "force" ] && [ -f "out/${Z}_Print_Files_v1.0.zip" ]; then echo "skip $k"; continue; fi
  .venv/bin/python -c "from hoarch import packs as P; P.render('$k', samples=$N)" && echo "rendered $k" || echo "RENDER FAILED $k"
  .venv/bin/python -m hoarch.packs $k export | tail -1 || echo "EXPORT FAILED $k"
done
.venv/bin/python tools/fine_listings.py $S
