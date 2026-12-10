#!/bin/bash
# Downloads NASA's C-MAPSS turbofan data set into data/raw and unpacks it.
# Source: https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
# Citation: A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation
# Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08, 2008.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
ZIP=data/raw/CMAPSSData.zip
SHA=74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f
if [ ! -f "$ZIP" ]; then
  curl -fsSL --retry 3 --connect-timeout 30 -o "$ZIP" https://data.nasa.gov/docs/legacy/CMAPSSData.zip
fi
# sha256sum on Linux, shasum on macOS
if command -v sha256sum >/dev/null; then SUM="sha256sum"; else SUM="shasum -a 256"; fi
echo "$SHA  $ZIP" | $SUM -c -
unzip -q -o "$ZIP" -d data/raw
echo "Done: $(ls data/raw/*.txt | wc -l | tr -d ' ') text files in data/raw"
