#!/bin/bash
# Downloads Chapter 10 ("Engine Maintenance & Operation") of the FAA Aviation
# Maintenance Technician Handbook - Powerplant (FAA-H-8083-32B, 2023), a U.S.
# Government work, and extracts its turbine-engine pages (10-44 to 10-65)
# into data/manual/. The extracted text is already committed; run this only
# to rebuild it.
# Source: https://www.faa.gov/regulationspolicies/handbooksmanuals/aviation/faa-h-8083-32b-aviation-maintenance-technician
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
PDF=data/raw/faa_amtp_ch10.pdf
SHA=55964e589d96f657812938d932280d0502d9055c387ea07707cbc9777d3cfec8
if [ ! -f "$PDF" ]; then
  curl -fsSL --retry 3 --max-time 600 -A "Mozilla/5.0" -o "$PDF" \
    https://www.faa.gov/sites/faa.gov/files/12_amtp_ch10_0.pdf
fi
# sha256sum on Linux, shasum on macOS
if command -v sha256sum >/dev/null; then SUM="sha256sum"; else SUM="shasum -a 256"; fi
echo "$SHA  $PDF" | $SUM -c -
python -m pdm.manual --extract "$PDF"
